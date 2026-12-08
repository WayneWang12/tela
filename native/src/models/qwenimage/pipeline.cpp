#include "models/qwenimage/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/options.h"
#include "models/common/cast.h"
#include "models/common/fit.h"
#include "models/common/noise.h"
#include "models/common/tokenizer.h"
#include "models/common/sampler.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/dit.h"
#include "models/qwenimage/kernels/latent.h"
#include "models/qwenimage/layout.h"
#include "models/qwenimage/options.h"
#include "models/qwenimage/prompt_format.h"
#include "models/qwenimage/schedule.h"
#include "models/qwenimage/vae.h"
#include "models/qwenimage/weights.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::qwenimage {

using namespace h3::qwenimage;

// `h3::vae` is the shared image fitting, `h3::qwenimage::vae` this family's autoencoder; inside the
// family an unqualified `vae` means the latter.
namespace vae = h3::qwenimage::vae;

namespace {

// The latent grid is sixteen pixels wide and the transformer pairs latents on each axis, so every
// side a render accepts is a multiple of this.
constexpr int k_multiple = vae::k_spatial_ratio * 2;
constexpr std::uint32_t k_noise_stream = 0;
// What a render needs beyond the weights themselves: joint activations, two key/value caches, and
// the autoencoder's decode scratch at a megapixel.
constexpr std::size_t k_render_headroom_bytes = 8ull << 30;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tela qwen-image: " + what); }

double now_ms() {
  using clock = std::chrono::steady_clock;
  return double(std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch()).count()) /
         1000.0;
}

int snap_down(int value) { return std::max(k_multiple, value / k_multiple * k_multiple); }

struct Device {
  Heap heap;
  Config cfg{};
  Weights weights{};
  vae::Config vae_cfg{};
  vae::Weights vae_weights{};
};

// One condition image, resized once for both the text encoder and the autoencoder.
struct Condition {
  std::vector<std::uint8_t> rgb;
  prompt_format::Ref size{};
  Extent extent{};
};

struct Pipe final : engine::Pipeline {
  Options opts;
  std::unique_ptr<Device> dev;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> encoder;
  std::filesystem::path dit_path, vae_path, text_path, tokenizer_path;
  // The transformer and the text encoder together are over 22 GB in bf16, which does not fit a
  // 24 GB card alongside a render's own working set. When they do not both fit, the encoder is
  // opened per render and released as soon as the prompt is encoded.
  bool keeps_encoder = true;

  engine::ModelSpec spec() const override {
    return {.family = "qwen-image",
            .total_blocks = dev ? dev->cfg.blocks : 0,
            .spatial_multiple = k_multiple,
            .latent_channels = dev ? dev->cfg.latent_channels : 64};
  }

  // The transformer is loaded bf16 and nothing here quantizes it.
  engine::RenderMeta meta() const override { return {.family = "qwen-image", .model = "tela", .quant = "bf16"}; }

  void configure(const engine::Options& base, const gpu::Profile&, cudaStream_t stream, h3_progress_fn,
                 void*) override {
    opts = resolve(base);
    const auto roots = parse::model_search_roots(opts.models);
    dit_path = opts.checkpoint.empty()
                   ? parse::resolve_model(k_dit_bf16_file, "diffusion_models", roots, "qwen-image transformer")
                   : parse::resolve_model(opts.checkpoint, "diffusion_models", roots, "qwen-image transformer");
    vae_path = parse::resolve_model(opts.vae, "vae", roots, "qwen-image autoencoder");
    text_path = parse::resolve_model(opts.text_encoder, "text_encoders", roots, "qwen-image text encoder");
    // The same search H3 runs: the bundled `qwen2-tokenizer` unless the command line named one.
    tokenizer_path =
        text_encoder::find_tokenizer_dir(opts.tokenizer, opts.models, opts.has_explicit_models);

    dev = std::make_unique<Device>();
    PinnedUploader uploader("qwenimage");
    {
      const Safetensors st(dit_path);
      dev->cfg = Config::load(st);
      const lora::Stack stack = lora::open(opts.loras, linears(dev->cfg));
      dev->weights = qwenimage::load(st, dev->cfg, stack, dev->heap, uploader, stream);
    }
    {
      const Safetensors st(vae_path);
      dev->vae_cfg = vae::Config::load(st);
      dev->vae_weights = vae::load(st, dev->vae_cfg, dev->heap, stream);
    }
    uploader.drain();
    CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: load time, once the weights are up

    std::size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const std::size_t encoder_bytes = std::filesystem::file_size(text_path);
    keeps_encoder = free_vram > encoder_bytes + k_render_headroom_bytes;
    if (!keeps_encoder)
      log("model", "qwen-image: " + std::to_string(free_vram >> 20) + " MiB free after the transformer, so the " +
                       std::to_string(encoder_bytes >> 20) + " MiB text encoder loads per render");

    // Checked against the checkpoint's own metadata, so a mismatched encoder is caught without
    // loading nine gigabytes of it first.
    {
      const Safetensors st(text_path);
      const text_encoder::Config te = text_encoder::Config::load(st);
      if (te.hidden != dev->cfg.context_dim)
        fail("the text encoder is " + std::to_string(te.hidden) + " wide but the transformer reads " +
             std::to_string(dev->cfg.context_dim));
      if (!te.has_vision())
        fail("reference-image editing needs a text encoder with its vision tower, and this one has none");
    }
    if (keeps_encoder) open_encoder();
  }

  void open_encoder() {
    if (encoder != nullptr) return;
    const text_encoder::OpenOptions te_opts{.allow_pin = true, .load_vision = true};
    encoder = text_encoder::open(text_path, tokenizer_path, te_opts);
  }

  void free_vram(cudaStream_t) override {
    encoder.reset();
    dev.reset();
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) override;
};

// What the caller handed us as reference pictures, in the order the prompt will name them.
std::vector<Condition> collect(const h3_inputs& in, int output_side) {
  std::vector<h3_picture> given;
  if (in.sheet_count > 0 && in.sheets != nullptr)
    given.assign(in.sheets, in.sheets + in.sheet_count);
  else if (in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0)
    given.push_back({in.sheet, in.sheet_width, in.sheet_height, 0.0});

  std::vector<Condition> out;
  out.reserve(given.size());
  for (const h3_picture& pic : given) {
    if (pic.rgb == nullptr || pic.width <= 0 || pic.height <= 0) fail("a reference picture has no pixels");
    Condition c{};
    const prompt_format::Size at = prompt_format::fit(output_side, pic.width, pic.height);
    c.size = {at.width, at.height};
    c.rgb = h3::vae::fit_sheet(pic.rgb, pic.width, pic.height, at.width, at.height);
    c.extent = {1, at.height / vae::k_spatial_ratio, at.width / vae::k_spatial_ratio};
    out.push_back(std::move(c));
  }
  return out;
}

// The text encoder's hidden states for one prompt, with the system turn already dropped.
struct Encoded {
  std::vector<__nv_bfloat16> states;
  std::vector<std::uint8_t> img_mask;
  int rows = 0;
};

Encoded encode_prompt(text_encoder::Encoder& encoder, std::string_view prompt,
                      std::span<const Condition> conditions, int target_slots, cudaStream_t stream) {
  const text_encoder::Config& te = text_encoder::config(encoder);
  std::vector<prompt_format::Ref> sizes;
  std::vector<text_encoder::Picture> pictures;
  sizes.reserve(conditions.size());
  pictures.reserve(conditions.size());
  for (const Condition& c : conditions) {
    sizes.push_back(c.size);
    pictures.push_back({c.rgb.data(), c.size.height, c.size.width, {}});
  }

  const prompt_format::Built built =
      prompt_format::build(text_encoder::tokenizer(encoder), te, prompt, sizes);
  // The transformer was trained on the last decoder layer's output, before the encoder's own final
  // norm, so that norm stays off.
  const std::vector<__nv_bfloat16> all = text_encoder::encode(
      encoder,
      {.ids = built.tokens.ids,
       .positions = built.tokens.positions,
       .pictures = pictures,
       .grids = built.tokens.grids,
       .vision_spans = built.spans,
       .apply_final_norm = false},
      stream);

  const int rows = built.kept_rows();
  const std::size_t dropped = std::size_t(built.drop_rows) * std::size_t(te.hidden);
  if (all.size() != (std::size_t(rows) * std::size_t(te.hidden) + dropped))
    fail("the text encoder returned " + std::to_string(all.size()) + " values for " +
         std::to_string(built.tokens.ids.size()) + " rows of " + std::to_string(te.hidden));

  Encoded out{};
  out.rows = rows;
  out.states.assign(all.begin() + std::ptrdiff_t(dropped), all.end());
  out.img_mask = built.img_mask;
  // The target image's own slots sit after the prompt, one per 2x2 group of its latents.
  out.img_mask.insert(out.img_mask.end(), std::size_t(target_slots), 1);
  return out;
}

engine::RenderResult Pipe::render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) {
  if (dev == nullptr) fail("render before configure");
  open_encoder();
  // A still-image family: anything the request carries for a video or soundtrack would be silently
  // dropped, so it is refused instead.
  if (in.guide != nullptr || in.guide_count > 0) fail("a guide video has no place in a still render");
  if (in.audio != nullptr) fail("this family renders no audio");
  if (in.frames > 1) fail("--frames " + std::to_string(in.frames) + " is more than a still image");
  if (in.request != nullptr) fail("--request is not supported yet");
  const Config& cfg = dev->cfg;
  const vae::Config& vcfg = dev->vae_cfg;

  const double megapixels = opts.megapixels > 0.0 ? opts.megapixels : k_default_megapixels;
  const int side = snap_down(int(std::lround(std::sqrt(megapixels * 1e6))));
  const int steps = opts.steps > 0 ? opts.steps : k_default_steps;
  H3_CHECK(opts.knots.empty() || int(opts.knots.size()) == steps + 1,
           "qwen-image: --knots gives " + std::to_string(opts.knots.size()) + " sigmas for " +
               std::to_string(steps) + " steps");
  const float cfg_scale = in.cfg_scale > 0.f ? in.cfg_scale : opts.cfg_scale;
  // Guidance needs both a scale above one and a negative prompt to guide against, which is the
  // reference's own condition; the second pass is skipped otherwise.
  const std::string negative = in.prompt_neg != nullptr ? in.prompt_neg : opts.prompt_neg;
  const bool do_cfg = cfg_scale > 1.f && !negative.empty();

  const std::vector<Condition> conditions = collect(in, side);

  int out_w = 0, out_h = 0;
  if (in.width > 0 && in.height > 0) {
    out_w = snap_down(in.width);
    out_h = snap_down(in.height);
  } else if (!conditions.empty()) {
    out_w = conditions.back().size.width;
    out_h = conditions.back().size.height;
  } else {
    out_w = out_h = side;
  }

  const Extent target{1, out_h / vae::k_spatial_ratio, out_w / vae::k_spatial_ratio};
  const int target_rows = target.tokens();
  if (target_rows % k_tokens_per_slot != 0)
    fail("a " + std::to_string(out_w) + "x" + std::to_string(out_h) +
         " output does not split into 2x2 latent groups");

  const double encode_start = now_ms();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_ENCODE_START;
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  Encoded cond = encode_prompt(*encoder, in.prompt != nullptr ? in.prompt : "", conditions,
                                     target_rows / k_tokens_per_slot, stream);
  Encoded uncond{};
  if (do_cfg)
    uncond = encode_prompt(*encoder, negative, conditions, target_rows / k_tokens_per_slot, stream);

  // The transformer needs the room the encoder's weights are sitting in.
  if (!keeps_encoder) encoder.reset();

  std::vector<Extent> extents;
  extents.reserve(conditions.size() + 1);
  for (const Condition& c : conditions) extents.push_back(c.extent);
  extents.push_back(target);

  const Layout layout = Layout::plan(cond.img_mask, extents);
  // Planned before the states are moved into their pass.
  Layout neg_layout = do_cfg ? Layout::plan(uncond.img_mask, extents) : Layout{};

  // Scratch and state live in their own heap, released with the render.
  Heap work;
  int condition_rows = 0;
  for (const Condition& c : conditions) condition_rows += c.extent.tokens();
  const int latent_rows = condition_rows + target_rows;

  auto* latents_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(latent_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  // Encode each condition image where it belongs in the latent sequence: the transformer reads them
  // in the order the prompt named them, before the target. One scratch block, sized for the largest
  // of them, serves them all.
  {
    std::size_t vae_scratch = 0, rgb_bytes = 0, plane_floats = 0;
    for (const Condition& c : conditions) {
      vae_scratch = std::max(vae_scratch, vae::encode_scratch_bytes(vcfg, c.size.height, c.size.width));
      rgb_bytes = std::max(rgb_bytes, std::size_t(c.size.height) * std::size_t(c.size.width) * 3);
      plane_floats = std::max(plane_floats, std::size_t(c.extent.tokens()) * std::size_t(vcfg.z_dim));
    }
    void* scratch = conditions.empty() ? nullptr : work.alloc(vae_scratch, 256);
    auto* rgb_dev = conditions.empty() ? nullptr : static_cast<std::uint8_t*>(work.alloc(rgb_bytes, 256));
    auto* planar = conditions.empty() ? nullptr : static_cast<float*>(work.alloc(plane_floats * sizeof(float), 256));

    std::size_t at = 0;
    for (const Condition& c : conditions) {
      const int pixels = c.extent.tokens();
      CUDA_CHECK(cudaMemcpyAsync(rgb_dev, c.rgb.data(), c.rgb.size(), cudaMemcpyHostToDevice, stream));
      vae::encode(vcfg, dev->vae_weights, rgb_dev, c.size.height, c.size.width, scratch, vae_scratch, planar,
                  stream);
      latent::to_rows(planar, vcfg.z_dim, pixels, latents_dev + at * std::size_t(cfg.patch_elems()), stream);
      at += std::size_t(pixels);
    }
    H3_CHECK(int(at) == condition_rows, "qwenimage render: the condition images do not fill their latent rows");
  }

  const double encode_ms = now_ms() - encode_start;
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_ENCODE_DONE;
    ev.stage_ms = encode_ms;
    ev.encode_ms = encode_ms;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  const auto upload = [&](const void* host, std::size_t bytes) {
    void* at = work.alloc(bytes, 256);
    CUDA_CHECK(cudaMemcpyAsync(at, host, bytes, cudaMemcpyHostToDevice, stream));
    return at;
  };

  // The sampler's own state: the target latent in float, and the velocity each pass writes. The
  // noise stays alive until the render ends, since its copy up is asynchronous.
  const std::size_t target_floats = std::size_t(target_rows) * std::size_t(cfg.patch_elems());
  const std::vector<float> seeded = noise::normal(target_floats, in.seed, k_noise_stream);
  auto* state = static_cast<float*>(upload(seeded.data(), target_floats * sizeof(float)));
  auto* velocity = static_cast<float*>(work.alloc(target_floats * sizeof(float), 256));

  // One pass of the transformer: the positive prompt, and under guidance the negative one. The two
  // prompts tokenize to different lengths, so each plans its own joint sequence and carries its own
  // rope table, modulation ranges, and key/value cache.
  struct Pass {
    Encoded text{};
    Layout plan{};
    const __nv_bfloat16* states = nullptr;
    const std::int32_t* source = nullptr;
    const float2* rope = nullptr;
    const norm::Range* ranges = nullptr;
    Cache cache{};
    float* velocity = nullptr;
  };

  std::vector<Pass> passes;
  passes.reserve(do_cfg ? 2 : 1);
  passes.push_back({std::move(cond), layout, nullptr, nullptr, nullptr, nullptr, {}, velocity});
  if (do_cfg)
    passes.push_back({std::move(uncond), std::move(neg_layout), nullptr, nullptr, nullptr, nullptr, {},
                      static_cast<float*>(work.alloc(target_floats * sizeof(float), 256))});

  int widest_rows = 0;
  // The tables stay alive for the render: their copies up are asynchronous.
  std::vector<std::vector<float2>> rope_host(passes.size());
  for (std::size_t i = 0; i < passes.size(); ++i) {
    Pass& pass = passes[i];
    rope_host[i] = rope_table(cfg, pass.plan, extents);
    pass.rope = static_cast<const float2*>(upload(rope_host[i].data(), rope_host[i].size() * sizeof(float2)));
    pass.source = static_cast<const std::int32_t*>(
        upload(pass.plan.source.data(), pass.plan.source.size() * sizeof(std::int32_t)));
    pass.ranges = static_cast<const norm::Range*>(
        upload(pass.plan.mod_ranges.data(), pass.plan.mod_ranges.size() * sizeof(norm::Range)));
    pass.states = static_cast<const __nv_bfloat16*>(
        upload(pass.text.states.data(), pass.text.states.size() * sizeof(__nv_bfloat16)));
    pass.cache.rows = pass.plan.rows;
    pass.cache.prefix_rows = pass.plan.prefix_rows;
    pass.cache.kv = static_cast<__nv_bfloat16*>(
        work.alloc(kv::bytes(cfg.blocks, cfg.heads, cfg.head_dim, pass.plan.rows), 256));
    widest_rows = std::max(widest_rows, pass.plan.rows);
  }

  // Everything below is shared between the passes, so it is sized for the longer of them.
  auto* joint_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(widest_rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  auto* out_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(widest_rows) * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  std::size_t pack_bytes = 0, prefill_bytes = 0, decode_bytes = 0;
  for (const Pass& pass : passes) {
    pack_bytes = std::max(pack_bytes, pack_scratch_bytes(cfg, dev->weights, pass.text.rows, latent_rows));
    prefill_bytes = std::max(prefill_bytes, scratch_bytes(cfg, dev->weights, pass.plan, false));
    decode_bytes = std::max(decode_bytes, scratch_bytes(cfg, dev->weights, pass.plan, true));
  }
  void* pack_mem = work.alloc(pack_bytes, 256);
  void* step_mem = work.alloc(std::max(prefill_bytes, decode_bytes), 256);

  // A distilled checkpoint ships its own ladder; nothing in the weights distinguishes it from the
  // base model's, so `--knots` is how a render says which one it is holding.
  const std::vector<float> sigmas =
      opts.knots.empty() ? plan_sigmas(steps, target_rows) : opts.knots;
  // Every step's timestep embedding goes up in one copy, so the loop neither allocates nor waits on
  // a host buffer it is about to drop.
  std::vector<__nv_bfloat16> time_host;
  const std::size_t time_elems = time_embedding(sigmas.front()).size();
  time_host.reserve(time_elems * std::size_t(steps));
  for (int step = 0; step < steps; ++step) {
    const std::vector<__nv_bfloat16> one = time_embedding(sigmas[std::size_t(step)]);
    time_host.insert(time_host.end(), one.begin(), one.end());
  }
  const auto* time_all = static_cast<const __nv_bfloat16*>(
      upload(time_host.data(), time_host.size() * sizeof(__nv_bfloat16)));

  engine::RenderResult result{};
  result.step_ms.reserve(std::size_t(steps));
  const double sample_start = now_ms();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_SAMPLE_START;
    ev.steps = steps;
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
    ev.video_t = 1, ev.video_h = target.height, ev.video_w = target.width;
    ev.packed_rows = layout.rows;
    ev.total_blocks = cfg.blocks;
    ev.resident_blocks = cfg.blocks;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  __nv_bfloat16* target_latents = latents_dev + std::size_t(condition_rows) * std::size_t(cfg.patch_elems());

  // A step is timed on the device, the way the video sampler does it, so the loop never stalls the
  // host on the whole stream.
  const gpu::Event step_begin = gpu::Event::create(0), step_end = gpu::Event::create(0);

  for (int step = 0; step < steps; ++step) {
    // Text and condition-image keys and values do not move with the timestep, so the first step
    // prefills them and every later step only recomputes the target's own rows.
    const bool prefill = step == 0;
    const __nv_bfloat16* time_dev = time_all + std::size_t(step) * time_elems;
    step_begin.record(stream);
    cast::narrow(state, target_floats, target_latents, stream);

    for (Pass& pass : passes) {
      const int rows = prefill ? pass.plan.rows : target_rows;
      nn::Ctx pc = nn::Ctx::over(pack_mem, pack_bytes, stream);
      pack(pc, cfg, dev->weights, pass.plan, {pass.states, pass.text.rows, cfg.context_dim},
           prefill ? nn::Tensor<const __nv_bfloat16>{latents_dev, latent_rows, cfg.patch_elems()}
                   : nn::Tensor<const __nv_bfloat16>{target_latents, target_rows, cfg.patch_elems()},
           pass.source, !prefill, {joint_dev, rows, cfg.hidden});
      nn::Ctx c = nn::Ctx::over(step_mem, prefill ? prefill_bytes : decode_bytes, stream);
      forward(c, cfg, dev->weights, pass.plan, time_dev, {joint_dev, rows, cfg.hidden}, pass.rope,
              prefill ? pass.ranges : nullptr, pass.cache, !prefill, {out_dev, rows, cfg.patch_elems()});
      // Prefill returns the whole joint sequence and only the target's rows are a velocity.
      const __nv_bfloat16* velocity_rows =
          prefill ? out_dev + std::size_t(pass.plan.prefix_rows) * std::size_t(cfg.patch_elems()) : out_dev;
      cast::widen(velocity_rows, target_floats, pass.velocity, stream);
    }
    if (do_cfg)
      h3::model::steps::cfg_combine(velocity, passes[1].velocity, cfg_scale, target_floats, stream);
    // The flow-matching Euler step for a model that predicts the velocity: `x += dt * velocity`.
    // At the last step `dt == -sigma`, which lands exactly on the clean sample, so the schedule
    // needs no special case for it.
    const float dt = sigmas[std::size_t(step) + 1] - sigmas[std::size_t(step)];
    h3::model::steps::linear(state, velocity, nullptr, nullptr, nullptr, target_floats,
                             {.c_x = 1.f, .w0 = dt}, stream);
    step_end.record(stream);
    step_end.sync();
    float step_ms = 0.f;
    CUDA_CHECK(cudaEventElapsedTime(&step_ms, step_begin, step_end));
    result.step_ms.push_back(double(step_ms));
    if (fn != nullptr) {
      h3_progress_event ev{};
      ev.stage = H3_STAGE_BLOCK;
      ev.step = step, ev.steps = steps;
      ev.block = cfg.blocks, ev.blocks = cfg.blocks;
      ev.stage_ms = result.step_ms.back();
      ev.cuda_stream = stream;
      fn(ctx, &ev);
    }
  }
  result.sample_ms = now_ms() - sample_start;

  const double decode_start = now_ms();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_DECODE_START;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  auto* planar = static_cast<float*>(work.alloc(target_floats * sizeof(float), 256));
  latent::to_planar(state, vcfg.z_dim, target_rows, planar, stream);
  const std::size_t decode_scratch = vae::decode_scratch_bytes(vcfg, out_h, out_w);
  void* decode_mem = work.alloc(decode_scratch, 256);
  const std::size_t rgb_bytes = std::size_t(out_h) * std::size_t(out_w) * 3;
  auto* rgb_dev = static_cast<std::uint8_t*>(work.alloc(rgb_bytes, 256));
  vae::decode(vcfg, dev->vae_weights, planar, out_h, out_w, decode_mem, decode_scratch, rgb_dev, stream);

  result.frames.resize(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(result.frames.data(), rgb_dev, rgb_bytes, cudaMemcpyDeviceToHost, stream));
  result.latent.resize(target_floats);
  CUDA_CHECK(cudaMemcpyAsync(result.latent.data(), planar, target_floats * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: once per render, the result is leaving

  result.frame_count = 1;
  result.width = out_w;
  result.height = out_h;
  result.latent_c = vcfg.z_dim;
  result.latent_t = 1;
  result.latent_h = target.height;
  result.latent_w = target.width;
  result.encode_ms = encode_ms;
  result.decode_ms = now_ms() - decode_start;
  result.peak_bytes = work.used();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_DECODE_DONE;
    ev.stage_ms = result.decode_ms;
    ev.decode_ms = result.decode_ms;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }
  return result;
}

void validate(const engine::Options& base) {
  // Reading the family's own options here as well as at configure time is what lets the engine
  // tell, from the flags alone, whether a request was meant for this family.
  const Options opts = resolve(base);
  // An explicit ladder is the schedule, so there is nothing left to stretch and one step is fine.
  if (opts.knots.empty() && base.steps == 1)
    fail("--steps 1 has no schedule to stretch; use two or more, or name the ladder with --knots");
  if (base.steps < 0) fail("--steps must not be negative");
  if (base.megapixels < 0.0) fail("--size must not be negative");
}

}

const engine::Family& family() {
  static const engine::Family k_family{
      .name = "qwen-image",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!is_qwenimage_checkpoint(st)) return std::nullopt;
        const Config cfg = Config::load(st);
        return engine::ModelSpec{"qwen-image", cfg.blocks, k_multiple, cfg.latent_channels, 0.f, false,
                                 false};
      },
      .validate = &validate,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool) {
        return parse::resolve_model(k_dit_bf16_file, "diffusion_models", roots, "qwen-image transformer",
                                    false);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Pipe>(); },
      .quantize = nullptr,
  };
  return k_family;
}

}
