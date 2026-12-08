#include "models/krea2/pipeline.h"

#include "models/common/kv_cache.h"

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
    if (keeps_encoder) open_encoder(false);
  }

  // The vision tower is a third of the encoder's weights and only a render with reference pictures
  // reads it, so it is loaded when one asks for it rather than on the chance that one will. An
  // encoder already open without it is reopened once and then kept, which is what a server wants.
  void open_encoder(bool with_vision) {
    if (encoder != nullptr && (!with_vision || encoder_has_vision)) return;
    encoder.reset();
    const text_encoder::OpenOptions te_opts{.allow_pin = true, .load_vision = with_vision};
    encoder = text_encoder::open(text_path, tokenizer_path, te_opts);
    encoder_has_vision = with_vision;
  }

  bool encoder_has_vision = false;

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

// One reference picture in the two sizes the two paths read it at. The text encoder's vision tower
// gets a thumbnail and the autoencoder gets a full-size copy, which is the division the edit LoRAs
// were trained with: coarse semantics through the encoder, detail and position through the latents.
struct Reference {
  std::vector<std::uint8_t> vision_rgb;
  int vision_width = 0, vision_height = 0;
  std::vector<std::uint8_t> latent_rgb;
  int latent_width = 0, latent_height = 0;

  Grid grid() const noexcept { return {latent_height / k_multiple, latent_width / k_multiple}; }
};

// The size the autoencoder reads a reference at. The cap is the one the LoRAs were trained under,
// and it is a cap: a reference smaller than it is encoded at its own size rather than blown up.
struct Size {
  int width = 0, height = 0;
};

Size fit_latent(int width, int height, double max_megapixels) {
  const double scale =
      std::min(1.0, std::sqrt(max_megapixels * 1e6 / (double(width) * double(height))));
  const auto snap = [](double value) {
    return std::max(k_multiple, int(std::nearbyint(value / k_multiple)) * k_multiple);
  };
  return {snap(double(width) * scale), snap(double(height) * scale)};
}

std::vector<Reference> collect_refs(const h3_inputs& in, double max_megapixels) {
  std::vector<h3_picture> given;
  if (in.sheet_count > 0 && in.sheets != nullptr)
    given.assign(in.sheets, in.sheets + in.sheet_count);
  else if (in.sheet != nullptr && in.sheet_width > 0 && in.sheet_height > 0)
    given.push_back({in.sheet, in.sheet_width, in.sheet_height, 0.0});

  std::vector<Reference> out;
  out.reserve(given.size());
  for (const h3_picture& pic : given) {
    if (pic.rgb == nullptr || pic.width <= 0 || pic.height <= 0) fail("a reference picture has no pixels");
    Reference r{};
    const prompt_format::Ref vl = prompt_format::fit_vision(pic.width, pic.height);
    r.vision_width = vl.width, r.vision_height = vl.height;
    r.vision_rgb = h3::vae::fit_sheet(pic.rgb, pic.width, pic.height, vl.width, vl.height);

    const Size at = fit_latent(pic.width, pic.height, max_megapixels);
    r.latent_width = at.width, r.latent_height = at.height;
    r.latent_rgb = h3::vae::fit_sheet(pic.rgb, pic.width, pic.height, at.width, at.height);
    out.push_back(std::move(r));
  }
  return out;
}

Encoded encode_prompt(text_encoder::Encoder& encoder, std::string_view prompt,
                      std::span<const Reference> refs, cudaStream_t stream) {
  const text_encoder::Config& te = text_encoder::config(encoder);
  std::vector<prompt_format::Ref> sizes;
  std::vector<text_encoder::Picture> pictures;
  sizes.reserve(refs.size());
  pictures.reserve(refs.size());
  for (const Reference& r : refs) {
    sizes.push_back({r.vision_width, r.vision_height});
    pictures.push_back({r.vision_rgb.data(), r.vision_height, r.vision_width, {}});
  }

  const prompt_format::Built built =
      prompt_format::build(text_encoder::tokenizer(encoder), te, prompt, sizes);
  // The transformer reads intermediate layers, so the encoder's own final norm never applies.
  const std::vector<__nv_bfloat16> all =
      text_encoder::encode_taps(encoder,
                                {.ids = built.tokens.ids,
                                 .positions = built.tokens.positions,
                                 .pictures = pictures,
                                 .grids = built.tokens.grids,
                                 .vision_spans = built.spans,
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
  // A text-to-image family: anything the request carries for a video, a soundtrack or a reference
  // picture would be silently dropped, so it is refused instead.
  if (in.guide != nullptr || in.guide_count > 0) fail("a guide video has no place in a still render");
  if (in.audio != nullptr) fail("this family renders no audio");
  if (in.frames > 1) fail("--frames " + std::to_string(in.frames) + " is more than a still image");
  if (in.request != nullptr) fail("--request is not supported yet");
  // Reference pictures are what the edit LoRAs read: which LoRA is loaded decides whether a
  // reference means a pose, a style or an identity, so one channel serves all of them.
  const std::vector<Reference> refs = collect_refs(in, opts.ref_megapixels);
  open_encoder(!refs.empty());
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

  const Encoded text = encode_prompt(*encoder, in.prompt != nullptr ? in.prompt : "", refs, stream);
  // The transformer needs the room the encoder's weights are sitting in.
  if (!keeps_encoder) encoder.reset();

  const Grid grid{out_h / (vae::k_spatial_ratio * cfg.patch_size),
                  out_w / (vae::k_spatial_ratio * cfg.patch_size)};
  std::vector<Grid> ref_grids;
  ref_grids.reserve(refs.size());
  for (const Reference& r : refs) ref_grids.push_back(r.grid());
  // The last reference is the subject and any earlier one the scene, the same way the weights read.
  for (std::size_t i = 0; i < ref_grids.size(); ++i)
    ref_grids[i].place = (i + 1 == ref_grids.size()) ? opts.ref_place : opts.ref_place_a;
  const Layout plan = Layout::plan(text.rows, grid, ref_grids);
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
  const std::size_t joint_image_rows = std::size_t(image_rows) + std::size_t(plan.ref_rows());
  auto* latents = static_cast<__nv_bfloat16*>(
      work.alloc(joint_image_rows * std::size_t(cfg.patch_elems()) * sizeof(__nv_bfloat16), 256));

  auto* joint_dev = static_cast<__nv_bfloat16*>(
      work.alloc(std::size_t(plan.rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));
  auto* out_dev = static_cast<__nv_bfloat16*>(work.alloc(image_floats * sizeof(__nv_bfloat16), 256));

  // Cached references never enter the sequence, so a step packs and attends over the target alone.
  const bool cached_refs = opts.ref_kv_cache && plan.ref_rows() > 0;
  const int step_rows = cached_refs ? plan.split() : plan.rows();
  const int step_image_rows = cached_refs ? image_rows : int(joint_image_rows);

  const std::size_t pack_bytes = std::max<std::size_t>(pack_scratch_bytes(cfg, dev->weights, plan), 256);
  void* pack_mem = work.alloc(pack_bytes, 256);
  const std::size_t step_bytes = scratch_bytes(cfg, dev->weights, plan, cached_refs);
  void* step_mem = work.alloc(step_bytes, 256);

  // A named ladder is the schedule; `--distilled` only picks which formula stands in for one. An
  // edit walks only the bottom of it, so the ladder decides the step count rather than the reverse.
  const std::vector<float> sigmas =
      plan_edit_sigmas(opts.knots, asked, image_rows, opts.distilled, opts.denoise);
  const int steps = int(sigmas.size()) - 1;

  // An edit starts from the canvas at the ladder's first noise level, not from noise. The canvas
  // is covered to the render's shape, encoded, and mixed with the seeded noise in the proportion
  // that level names -- so the same seed over the same canvas is the same starting point.
  // An inpaint holds the kept region to the canvas at every step, so both the canvas's latents and
  // the render's own noise have to outlive the block that makes them.
  float* clean = nullptr;
  float* noise_dev = nullptr;
  latent::Masked masked{};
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

    clean = static_cast<float*>(work.alloc(image_floats * sizeof(float), 256));
    patch::fold(clean_planar, vcfg.z_dim, cfg.patch_size, grid.height, grid.width, clean, stream);
    latent::renoise(state, clean, image_floats, sigmas.front(), stream);
  }

  // A repaint reaches the sampler on the autoencoder's grid, which is twice as fine as the token
  // grid, and averaged rather than peaked: here a half-covered cell really is half of each image,
  // and peaking it would square off a feathered edge the user drew on purpose.
  if (!opts.mask.empty()) {
    const std::vector<float> pixels = engine::inpaint::load_mask(opts.mask, 1, out_h, out_w);
    const int cell = vcfg.spatial_scale();
    const engine::inpaint::MaskGrid grid_spec{.latent_channels = 1,
                                              .spatial_stride = cell,
                                              .spatial_multiple = cfg.patch_size * cell,
                                              .reduce = engine::inpaint::Reduce::mean};
    const std::vector<float> cells = engine::inpaint::reduce_mask_to_latent(pixels, 1, out_h, out_w, grid_spec);
    masked.mask = static_cast<const float*>(upload(cells.data(), cells.size() * sizeof(float)));
    masked.grid_w = grid.width;
    masked.patch = cfg.patch_size;
    masked.channels = vcfg.z_dim;
    noise_dev = static_cast<float*>(upload(seeded.data(), image_floats * sizeof(float)));
  }

  // The references are encoded once, into the rows after the target's. They never change across
  // steps, and `narrow` writes only the target's rows, so they stay where they are put. One set of
  // scratch sized for the largest of them serves them all.
  if (!refs.empty()) {
    std::size_t widest = 0, deepest = 0;
    for (const Reference& r : refs) {
      widest = std::max(widest, vae::encode_scratch_bytes(vcfg, r.latent_height, r.latent_width));
      deepest = std::max(deepest, r.latent_rgb.size());
      const Grid g = r.grid();
      (void)g;
    }
    void* encode_mem = work.alloc(widest, 256);
    auto* rgb = static_cast<std::uint8_t*>(work.alloc(deepest, 256));
    auto* planar = static_cast<float*>(
        work.alloc(std::size_t(plan.ref_rows()) * std::size_t(cfg.patch_elems()) * sizeof(float), 256));

    auto* at = latents + std::size_t(image_rows) * std::size_t(cfg.patch_elems());
    for (const Reference& r : refs) {
      const Grid g = r.grid();
      CUDA_CHECK(cudaMemcpyAsync(rgb, r.latent_rgb.data(), r.latent_rgb.size(), cudaMemcpyHostToDevice,
                                 stream));
      vae::encode(vcfg, dev->vae_weights, rgb, r.latent_height, r.latent_width, encode_mem, widest,
                  planar, stream);
      patch::fold(planar, vcfg.z_dim, cfg.patch_size, g.height, g.width, at, stream);
      at += std::size_t(g.tokens()) * std::size_t(cfg.patch_elems());
    }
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

  // What the references' keys count for. One float per key the attention walks, in the order it
  // walks them -- cached references sit ahead of the sequence, carried ones at its end -- and only
  // the image's own rows read it, because a weight every row saw equally renormalizes straight back
  // out. The last reference is the subject and any earlier one the scene, which is the convention
  // the adapters were trained under.
  krea2::Boost boost{};
  const std::vector<float> boost_host = plan.boost_weights(opts.ref_boost, opts.ref_boost_a, cached_refs);
  if (!boost_host.empty()) {
    boost.key_bias =
        static_cast<const float*>(upload(boost_host.data(), boost_host.size() * sizeof(float)));
    boost.row0 = plan.text_rows;
    boost.row1 = plan.split();
  }

  // Encoding the references once: they are clean and attend only to each other, so what every step
  // needs from them is the same keys and values, and recomputing those per step would only cost
  // time. `rope_dev` holds the whole layout's rotation and the references' slice of it starts at
  // the split.
  kv::Cache ref_cache{};
  if (cached_refs) {
    ref_cache.kv = static_cast<__nv_bfloat16*>(work.alloc(ref_cache_bytes(cfg, plan), 256));
    const std::size_t ref_scratch =
        std::max<std::size_t>(ref_cache_scratch_bytes(cfg, dev->weights, plan), 256);
    void* ref_mem = work.alloc(ref_scratch, 256);
    auto* ref_joint = static_cast<__nv_bfloat16*>(
        work.alloc(std::size_t(plan.ref_rows()) * std::size_t(cfg.hidden) * sizeof(__nv_bfloat16), 256));

    nn::Ctx rc = nn::Ctx::over(ref_mem, ref_scratch, stream);
    const nn::Tensor<const __nv_bfloat16> ref_latents{
        latents + std::size_t(image_rows) * std::size_t(cfg.patch_elems()), plan.ref_rows(),
        cfg.patch_elems()};
    project_latents(rc, cfg, dev->weights, ref_latents, {ref_joint, plan.ref_rows(), cfg.hidden});
    fill_ref_cache(rc, cfg, dev->weights, plan, zero_dev, {ref_joint, plan.ref_rows(), cfg.hidden},
                   rope_dev + std::size_t(plan.split()) * std::size_t(cfg.head_dim / 2), ref_cache);
  }

  // Cached references took their timestep of zero when they were encoded, so what is left in the
  // step's sequence is uniform and there is nothing there to condition at zero.
  const __nv_bfloat16* step_zero = cached_refs ? nullptr : zero_dev;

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
    if (masked.mask != nullptr)
      latent::renoise_masked(state, clean, noise_dev, masked, image_floats, sigmas[std::size_t(step)],
                             stream);
    cast::narrow(state, image_floats, latents, stream);

    nn::Ctx pc = nn::Ctx::over(pack_mem, pack_bytes, stream);
    pack(pc, cfg, dev->weights, plan, {text_kept, text.rows, cfg.hidden},
         {latents, step_image_rows, cfg.patch_elems()}, {joint_dev, step_rows, cfg.hidden});
    nn::Ctx c = nn::Ctx::over(step_mem, step_bytes, stream);
    forward(c, cfg, dev->weights, plan, time_dev, step_zero, {joint_dev, step_rows, cfg.hidden}, rope_dev,
            ref_cache, boost, {out_dev, image_rows, cfg.patch_elems()});
    cast::widen(out_dev, image_floats, velocity, stream);
    if (masked.mask != nullptr)
      latent::hold_outside(velocity, state, clean, masked, image_floats, sigmas[std::size_t(step)],
                           stream);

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
