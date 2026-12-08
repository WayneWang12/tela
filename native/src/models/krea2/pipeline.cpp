#include "models/krea2/pipeline.h"

#include "core/check.h"
#include "core/cuda_raii.h"
#include "core/heap.h"
#include "core/log.h"
#include "core/parse.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "engine/inpaint.h"
#include "engine/options.h"
#include "models/common/cast.h"
#include "models/common/fit.h"
#include "models/common/noise.h"
#include "models/common/sampler.h"
#include "models/common/tokenizer.h"
#include "models/krea2/config.h"
#include "models/krea2/dit.h"
#include "models/krea2/kernels/blocks.h"
#include "models/krea2/layout.h"
#include "models/krea2/options.h"
#include "models/krea2/prompt_format.h"
#include "models/krea2/schedule.h"
#include "models/krea2/vae.h"
#include "models/krea2/weights.h"
#include "models/qwen3vl/qwen3vl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::models::krea2 {

using namespace h3::krea2;

// `h3::vae` is the shared image fitting, `h3::krea2::vae` this family's autoencoder; inside the
// family an unqualified `vae` means the latter.
namespace vae = h3::krea2::vae;

namespace {

// The autoencoder strides eight pixels per latent and the transformer pairs latents on each axis,
// so every side a render accepts is a multiple of this.
constexpr int k_multiple = vae::k_spatial_ratio * k_patch_size;
constexpr std::uint32_t k_noise_stream = 0;
// What a render needs beyond the weights: the joint activations, the sampler's state, and the
// autoencoder's decode scratch at a megapixel.
constexpr std::size_t k_render_headroom_bytes = 6ull << 30;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tela krea2: " + what); }

double now_ms() {
  using clock = std::chrono::steady_clock;
  return double(std::chrono::duration_cast<std::chrono::microseconds>(clock::now().time_since_epoch())
                    .count()) /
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

struct Pipe final : engine::Pipeline {
  Options opts;
  std::unique_ptr<Device> dev;
  std::unique_ptr<text_encoder::Encoder, text_encoder::Close> encoder;
  std::filesystem::path dit_path, vae_path, text_path, tokenizer_path;
  // The transformer and a 4B encoder together leave little room on a 24 GB card. When they do not
  // both fit, the encoder is opened per render and released as soon as the prompt is encoded.
  bool keeps_encoder = true;

  engine::ModelSpec spec() const override {
    return {.family = "krea2",
            .total_blocks = dev ? dev->cfg.blocks : 0,
            .spatial_multiple = k_multiple,
            .latent_channels = dev ? dev->cfg.latent_channels : 16};
  }

  // The transformer is loaded bf16 with any adapters folded in; nothing here quantizes it.
  engine::RenderMeta meta() const override {
    return {.family = "krea2", .model = "tela", .quant = "bf16"};
  }

  void configure(const engine::Options& base, const gpu::Profile&, cudaStream_t stream, h3_progress_fn,
                 void*) override {
    opts = resolve(base);
    const auto roots = parse::model_search_roots(opts.models);
    dit_path = parse::resolve_model(opts.checkpoint.empty() ? std::filesystem::path(k_dit_turbo_file)
                                                            : opts.checkpoint,
                                    "diffusion_models", roots, "krea2 transformer");
    vae_path = parse::resolve_model(opts.vae, "vae", roots, "krea2 autoencoder");
    text_path = parse::resolve_model(opts.text_encoder, "text_encoders", roots, "krea2 text encoder");
    tokenizer_path =
        text_encoder::find_tokenizer_dir(opts.tokenizer, opts.models, opts.has_explicit_models);

    dev = std::make_unique<Device>();
    PinnedUploader uploader("krea2");
    {
      const Safetensors st(dit_path);
      dev->cfg = Config::load(st);
      // Adapters fold into the weights as they go up: the attention projections are read by one
      // raw GEMM into a shared q/k/v plane, which has no branch to hang a side path off.
      const lora::Stack stack = lora::open(opts.loras, linears(dev->cfg));
      dev->weights = h3::krea2::load(st, dev->cfg, stack, dev->heap, uploader, stream);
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
      log("model", "krea2: " + std::to_string(free_vram >> 20) +
                       " MiB free after the transformer, so the " + std::to_string(encoder_bytes >> 20) +
                       " MiB text encoder loads per render");

    // Checked against the checkpoint's own metadata, so a mismatched encoder is caught without
    // loading it first. This family taps twelve of the encoder's layers rather than reading the
    // last one, so it needs an encoder at least as deep as the deepest tap.
    {
      const Safetensors st(text_path);
      const text_encoder::Config te = text_encoder::Config::load(st);
      if (te.hidden != dev->cfg.text_dim)
        fail("the text encoder is " + std::to_string(te.hidden) + " wide but the transformer reads " +
             std::to_string(dev->cfg.text_dim));
      const int deepest = prompt_format::k_tap_layers.back();
      if (te.layers <= deepest)
        fail("the transformer taps the encoder's layer " + std::to_string(deepest) + " and this encoder has " +
             std::to_string(te.layers));
      if (int(prompt_format::k_tap_layers.size()) != dev->cfg.text_layers)
        fail("the transformer fuses " + std::to_string(dev->cfg.text_layers) + " tapped layers and " +
             std::to_string(prompt_format::k_tap_layers.size()) + " are named");
    }
    if (keeps_encoder) open_encoder();
  }

  void open_encoder() {
    if (encoder != nullptr) return;
    // Text only: this family conditions on no reference picture, so the vision tower never runs.
    const text_encoder::OpenOptions te_opts{.allow_pin = true, .load_vision = false};
    encoder = text_encoder::open(text_path, tokenizer_path, te_opts);
  }

  void free_vram(cudaStream_t) override {
    encoder.reset();
    dev.reset();
  }

  engine::RenderResult render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn,
                             void* ctx) override;
};

// The tapped encoder states for one prompt, with the system turn already dropped.
struct Encoded {
  std::vector<__nv_bfloat16> states;  // [rows * taps, text_dim], layer-major within a token
  int rows = 0;
};

Encoded encode_prompt(text_encoder::Encoder& encoder, std::string_view prompt, cudaStream_t stream) {
  const text_encoder::Config& te = text_encoder::config(encoder);
  const prompt_format::Built built = prompt_format::build(text_encoder::tokenizer(encoder), prompt);
  // The transformer reads intermediate layers, so the encoder's own final norm never applies.
  const std::vector<__nv_bfloat16> all =
      text_encoder::encode_taps(encoder,
                                {.ids = built.tokens.ids,
                                 .positions = built.tokens.positions,
                                 .apply_final_norm = false},
                                prompt_format::k_tap_layers, stream);

  const std::size_t taps = prompt_format::k_tap_layers.size();
  const int rows = built.kept_rows();
  const std::size_t per_row = taps * std::size_t(te.hidden);
  if (all.size() != std::size_t(built.tokens.ids.size()) * per_row)
    fail("the text encoder returned " + std::to_string(all.size()) + " values for " +
         std::to_string(built.tokens.ids.size()) + " rows of " + std::to_string(per_row));

  Encoded out{};
  out.rows = rows;
  out.states.assign(all.begin() + std::ptrdiff_t(std::size_t(built.drop_rows) * per_row), all.end());
  return out;
}

engine::RenderResult Pipe::render(const h3_inputs& in, cudaStream_t stream, h3_progress_fn fn, void* ctx) {
  if (dev == nullptr) fail("render before configure");
  open_encoder();
  // A text-to-image family: anything the request carries for a video, a soundtrack or a reference
  // picture would be silently dropped, so it is refused instead.
  if (in.guide != nullptr || in.guide_count > 0) fail("a guide video has no place in a still render");
  if (in.audio != nullptr) fail("this family renders no audio");
  if (in.frames > 1) fail("--frames " + std::to_string(in.frames) + " is more than a still image");
  if (in.request != nullptr) fail("--request is not supported yet");
  if (in.sheet != nullptr || in.sheet_count > 0)
    fail("this family conditions on the prompt alone; --ref is for Qwen-Image");
  const Config& cfg = dev->cfg;
  const vae::Config& vcfg = dev->vae_cfg;

  const double megapixels = opts.megapixels > 0.0 ? opts.megapixels : k_default_megapixels;
  const int side = snap_down(int(std::lround(std::sqrt(megapixels * 1e6))));
  const int asked = opts.steps > 0 ? opts.steps : k_default_steps;
  H3_CHECK(opts.knots.empty() || int(opts.knots.size()) == asked + 1,
           "krea2: --knots gives " + std::to_string(opts.knots.size()) + " sigmas for " +
               std::to_string(asked) + " steps");

  engine::inpaint::CanvasMedia canvas{};
  if (!opts.canvas.empty()) {
    canvas = engine::inpaint::load_canvas(opts.canvas, /*max_frames=*/1);
    H3_CHECK(canvas.count >= 1 && canvas.width > 0 && canvas.height > 0,
             "krea2: --canvas " + opts.canvas.string() + " holds no frame");
  }
  int out_w = in.width > 0 ? snap_down(in.width) : side;
  int out_h = in.height > 0 ? snap_down(in.height) : side;
  // An edit keeps the size of what it is editing, so a canvas comes back at its own resolution
  // rather than at this family's default megapixel count. `--megapixels` still overrides that, at
  // the canvas's aspect, which is how a large canvas is brought down to something that fits.
  if (canvas.count > 0 && in.width <= 0 && in.height <= 0) {
    const double scale = opts.has_explicit_megapixels
                             ? std::sqrt(megapixels * 1e6 / (double(canvas.width) * double(canvas.height)))
                             : 1.0;
    out_w = snap_down(int(std::lround(double(canvas.width) * scale)));
    out_h = snap_down(int(std::lround(double(canvas.height) * scale)));
  }

  const double encode_start = now_ms();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_ENCODE_START;
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  const Encoded text = encode_prompt(*encoder, in.prompt != nullptr ? in.prompt : "", stream);
  // The transformer needs the room the encoder's weights are sitting in.
  if (!keeps_encoder) encoder.reset();

  const Grid grid{out_h / (vae::k_spatial_ratio * cfg.patch_size),
                  out_w / (vae::k_spatial_ratio * cfg.patch_size)};
  const Layout plan = Layout::plan(text.rows, grid);
  const int image_rows = grid.tokens();
  const std::size_t image_floats = std::size_t(image_rows) * std::size_t(cfg.patch_elems());

  // Scratch and state live in their own heap, released with the render.
  Heap work;
  const auto upload = [&](const void* host, std::size_t bytes) {
    void* at = work.alloc(bytes, 256);
    CUDA_CHECK(cudaMemcpyAsync(at, host, bytes, cudaMemcpyHostToDevice, stream));
    return at;
  };

  // The tables stay alive for the render: their copies up are asynchronous.
  const std::vector<float2> rope_host = rope_table(cfg, plan);
  const auto* rope_dev =
      static_cast<const float2*>(upload(rope_host.data(), rope_host.size() * sizeof(float2)));
  const auto* tapped_dev = static_cast<const __nv_bfloat16*>(
      upload(text.states.data(), text.states.size() * sizeof(__nv_bfloat16)));

  const double encode_ms = now_ms() - encode_start;
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_ENCODE_DONE;
    ev.stage_ms = encode_ms;
    ev.encode_ms = encode_ms;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  // The text tower runs once: nothing in it depends on the timestep, so every step reads the same
  // fused sequence.
  const std::size_t text_bytes = text_scratch_bytes(cfg, dev->weights, text.rows);
  void* text_mem = work.alloc(text_bytes, 256);
  auto* text_kept = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(text.rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  {
    nn::Ctx c = nn::Ctx::over(text_mem, text_bytes, stream);
    const nn::Tensor<__nv_bfloat16> fused =
        encode_text(c, cfg, dev->weights, {tapped_dev, text.rows * cfg.text_layers, cfg.text_dim},
                    text.rows);
    CUDA_CHECK(cudaMemcpyAsync(text_kept, fused.data,
                               std::size_t(text.rows) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
  }

  // The sampler's own state: the image latent in float, and the velocity each step writes. The
  // noise stays alive until the render ends, since its copy up is asynchronous.
  const std::vector<float> seeded = noise::normal(image_floats, in.seed, k_noise_stream);
  auto* state = static_cast<float*>(upload(seeded.data(), image_floats * sizeof(float)));
  auto* velocity = static_cast<float*>(work.alloc(image_floats * sizeof(float), 256));
  auto* latents = static_cast<__nv_bfloat16*>(
      work.alloc(image_floats * sizeof(__nv_bfloat16), 256));

  auto* joint_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(plan.rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  auto* out_dev = static_cast<__nv_bfloat16*>(work.alloc(image_floats * sizeof(__nv_bfloat16), 256));

  const std::size_t pack_bytes = std::max<std::size_t>(pack_scratch_bytes(cfg, dev->weights, plan), 256);
  void* pack_mem = work.alloc(pack_bytes, 256);
  const std::size_t step_bytes = scratch_bytes(cfg, dev->weights, plan);
  void* step_mem = work.alloc(step_bytes, 256);

  // A named ladder is the schedule; `--distilled` only picks which formula stands in for one. An
  // edit walks only the bottom of it, so the ladder decides the step count rather than the reverse.
  const std::vector<float> sigmas =
      plan_edit_sigmas(opts.knots, asked, image_rows, opts.distilled, opts.denoise);
  const int steps = int(sigmas.size()) - 1;

  // An edit starts from the canvas at the ladder's first noise level, not from noise. The canvas
  // is covered to the render's shape, encoded, and mixed with the seeded noise in the proportion
  // that level names -- so the same seed over the same canvas is the same starting point.
  if (canvas.count > 0) {
    const std::vector<std::uint8_t> fitted =
        h3::vae::fit_cover(canvas.frames.data(), canvas.width, canvas.height, out_w, out_h);
    const std::size_t rgb_bytes = std::size_t(out_h) * std::size_t(out_w) * 3;
    H3_CHECK(fitted.size() == rgb_bytes, "krea2: the covered canvas is the render's size");
    auto* canvas_dev = static_cast<std::uint8_t*>(upload(fitted.data(), rgb_bytes));
    auto* clean_planar = static_cast<float*>(work.alloc(image_floats * sizeof(float), 256));
    const std::size_t encode_scratch = vae::encode_scratch_bytes(vcfg, out_h, out_w);
    void* encode_mem = work.alloc(encode_scratch, 256);
    vae::encode(vcfg, dev->vae_weights, canvas_dev, out_h, out_w, encode_mem, encode_scratch,
                clean_planar, stream);

    auto* clean = static_cast<float*>(work.alloc(image_floats * sizeof(float), 256));
    patch::fold(clean_planar, vcfg.z_dim, cfg.patch_size, grid.height, grid.width, clean, stream);
    latent::renoise(state, clean, image_floats, sigmas.front(), stream);
  }

  // Every step's timestep embedding goes up in one copy, so the loop neither allocates nor waits on
  // a host buffer it is about to drop.
  std::vector<__nv_bfloat16> time_host;
  const std::size_t time_elems = time_embedding(cfg, sigmas.front()).size();
  time_host.reserve(time_elems * std::size_t(steps));
  for (int step = 0; step < steps; ++step) {
    const std::vector<__nv_bfloat16> one = time_embedding(cfg, sigmas[std::size_t(step)]);
    time_host.insert(time_host.end(), one.begin(), one.end());
  }
  const auto* time_all =
      static_cast<const __nv_bfloat16*>(upload(time_host.data(), time_host.size() * sizeof(__nv_bfloat16)));

  // Reference tokens are clean, so they modulate from a timestep of zero for every step. One copy
  // up serves the whole render; without references nothing reads it.
  const __nv_bfloat16* zero_dev = nullptr;
  if (plan.ref_rows() > 0) {
    const std::vector<__nv_bfloat16> at_zero = time_embedding(cfg, 0.f);
    zero_dev = static_cast<const __nv_bfloat16*>(
        upload(at_zero.data(), at_zero.size() * sizeof(__nv_bfloat16)));
  }

  engine::RenderResult result{};
  result.step_ms.reserve(std::size_t(steps));
  const double sample_start = now_ms();
  if (fn != nullptr) {
    h3_progress_event ev{};
    ev.stage = H3_STAGE_SAMPLE_START;
    ev.steps = steps;
    ev.width = out_w, ev.height = out_h, ev.frames = 1;
    ev.video_t = 1, ev.video_h = grid.height, ev.video_w = grid.width;
    ev.packed_rows = plan.rows();
    ev.total_blocks = cfg.blocks;
    ev.resident_blocks = cfg.blocks;
    ev.cuda_stream = stream;
    fn(ctx, &ev);
  }

  // A step is timed on the device, so the loop never stalls the host on the whole stream.
  const gpu::Event step_begin = gpu::Event::create(0), step_end = gpu::Event::create(0);

  for (int step = 0; step < steps; ++step) {
    const __nv_bfloat16* time_dev = time_all + std::size_t(step) * time_elems;
    step_begin.record(stream);
    cast::narrow(state, image_floats, latents, stream);

    nn::Ctx pc = nn::Ctx::over(pack_mem, pack_bytes, stream);
    pack(pc, cfg, dev->weights, plan, {text_kept, text.rows, cfg.hidden},
         {latents, image_rows, cfg.patch_elems()}, {joint_dev, plan.rows(), cfg.hidden});
    nn::Ctx c = nn::Ctx::over(step_mem, step_bytes, stream);
    forward(c, cfg, dev->weights, plan, time_dev, zero_dev, {joint_dev, plan.rows(), cfg.hidden}, rope_dev,
            {out_dev, image_rows, cfg.patch_elems()});
    cast::widen(out_dev, image_floats, velocity, stream);

    // The flow-matching Euler step for a model that predicts the velocity: `x += dt * velocity`.
    // At the last step `dt == -sigma`, which lands exactly on the clean sample, so the schedule
    // needs no special case for it.
    const float dt = sigmas[std::size_t(step) + 1] - sigmas[std::size_t(step)];
    h3::model::steps::linear(state, velocity, nullptr, nullptr, nullptr, image_floats,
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

  auto* planar = static_cast<float*>(work.alloc(image_floats * sizeof(float), 256));
  patch::unfold(state, vcfg.z_dim, cfg.patch_size, grid.height, grid.width, planar, stream);
  const std::size_t decode_scratch = vae::decode_scratch_bytes(vcfg, out_h, out_w);
  void* decode_mem = work.alloc(decode_scratch, 256);
  const std::size_t rgb_bytes = std::size_t(out_h) * std::size_t(out_w) * 3;
  auto* rgb_dev = static_cast<std::uint8_t*>(work.alloc(rgb_bytes, 256));
  vae::decode(vcfg, dev->vae_weights, planar, out_h, out_w, decode_mem, decode_scratch, rgb_dev, stream);

  result.frames.resize(rgb_bytes);
  CUDA_CHECK(cudaMemcpyAsync(result.frames.data(), rgb_dev, rgb_bytes, cudaMemcpyDeviceToHost, stream));
  result.latent.resize(image_floats);
  CUDA_CHECK(cudaMemcpyAsync(result.latent.data(), planar, image_floats * sizeof(float),
                             cudaMemcpyDeviceToHost, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: once per render, the result is leaving

  result.frame_count = 1;
  result.width = out_w;
  result.height = out_h;
  result.latent_c = vcfg.z_dim;
  result.latent_t = 1;
  result.latent_h = grid.height * cfg.patch_size;
  result.latent_w = grid.width * cfg.patch_size;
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
  // tell, from the flags alone, that a request was not meant for this family -- which is how it
  // reports the right error when no checkpoint resolved and several families could have claimed it.
  (void)resolve(base);
  for (const lora::File& lf : base.loras)
    if (lf.apply == lora::Apply::branch)
      fail("--lora " + lf.path.filename().string() +
           ":branch -- this family reads q, k and v through one raw GEMM into a shared plane, which "
           "has no branch to hang a side path off; drop ':branch' and the adapter folds in");
  if (base.steps < 0) fail("--steps must not be negative");
  if (base.megapixels < 0.0) fail("--size must not be negative");
}

}

const engine::Family& family() {
  static const engine::Family k_family{
      .name = "krea2",
      .probe = [](const Safetensors& st) -> std::optional<engine::ModelSpec> {
        if (!is_krea2_checkpoint(st)) return std::nullopt;
        const Config cfg = Config::load(st);
        return engine::ModelSpec{"krea2", cfg.blocks, k_multiple, cfg.latent_channels, 0.f, false, false};
      },
      .validate = &validate,
      .find_default_ckpt = [](std::span<const parse::ModelRoot> roots, bool) {
        return parse::resolve_model(k_dit_turbo_file, "diffusion_models", roots, "krea2 transformer",
                                    false);
      },
      .create = []() -> std::unique_ptr<engine::Pipeline> { return std::make_unique<Pipe>(); },
      .quantize = nullptr,
  };
  return k_family;
}

}
