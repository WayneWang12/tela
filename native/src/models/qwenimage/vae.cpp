#include "models/qwenimage/vae.h"

#include "core/check.h"
#include "kernels/linear/blas.h"
#include "models/qwenimage/kernels/vae_kernels.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace h3::qwenimage::vae {
namespace {

constexpr conv::Format k_format = conv::Format::fp16;
constexpr conv::Path k_path = conv::Path::base;
constexpr std::size_t k_align = 256;
// Queries per pass through the mid block's attention. Tiling keeps the score matrix bounded no
// matter how large the image is.
constexpr int k_attn_tile = 512;

// This autoencoder zero-pads: its convolutions are `F.pad` with the default constant mode, not the
// reflection H3's video stack wants.
constexpr conv::Pad k_pad_same{0, 1, 1, 1, 1, conv::Edge::zero};
constexpr conv::Pad k_pad_none{0, 0, 0, 0, 0, conv::Edge::zero};
// `ZeroPad2d((0, 1, 0, 1))` ahead of a stride-2 convolution: one row and column on the far side.
constexpr conv::Pad k_pad_down{0, 0, 1, 0, 1, conv::Edge::zero};

std::size_t round_up(std::size_t bytes, std::size_t to) { return (bytes + to - 1) / to * to; }

// One activation: NHWC with the single frame folded away. `stride` is the channels a pixel occupies,
// which exceeds `channels` when a convolution wanted them padded to eight.
struct Act {
  __half* data = nullptr;
  int height = 0, width = 0, channels = 0, stride = 0;

  int pixels() const noexcept { return height * width; }
  conv::Shape shape() const noexcept { return {1, 1, height, width, stride}; }
};

struct Pool {
  __half* plane[5] = {};  // ping, pong, norm scratch, stage shortcut, shortcut projection
  void* prep = nullptr;
  __half* qkv = nullptr;
  float* scores = nullptr;
  __half* scores_half = nullptr;
};

void run_conv(const Conv& c, const Act& in, conv::Pad pad, int stride_hw, const __half* residual,
              const Act& out, void* prep, cudaStream_t stream) {
  H3_CHECK(in.stride == c.w.c, "qwenimage vae: a convolution wants " + std::to_string(c.w.c) +
                                   " input channels, the activation carries " + std::to_string(in.stride));
  // Staging only earns its pass when there is padding to write or channels to widen, which rules
  // out every 1x1 in the stack.
  const bool staged = pad.top > 0 || pad.bottom > 0 || pad.left > 0 || pad.right > 0 || c.w.c != in.stride;
  const conv::Input prepared =
      staged ? conv::prepare(k_path, k_format, in.data, in.shape(), nullptr, nullptr, nullptr, 1, pad, c.w.c,
                             prep, stream)
             : conv::Input{in.data, nullptr, in.shape()};
  conv::convolve(k_path, k_format, prepared, c.w, 1, stride_hw, residual, out.data, stream);
}

// norm -> silu -> 3x3 -> norm -> silu -> 3x3, with the shortcut taken from the block's own input and
// folded in as the second convolution's residual.
void run_resnet(const Resnet& r, const Act& in, const Act& out, __half* norm_buf, __half* proj_buf,
                void* prep, cudaStream_t stream) {
  kernels::rms_scale(in.data, in.pixels(), in.channels, in.stride, r.norm1, true, in.stride, norm_buf,
                     stream);
  run_conv(r.conv1, {norm_buf, in.height, in.width, in.channels, in.stride}, k_pad_same, 1, nullptr, out,
           prep, stream);

  kernels::rms_scale(out.data, out.pixels(), out.channels, out.stride, r.norm2, true, out.stride, norm_buf,
                     stream);
  const Act second{norm_buf, out.height, out.width, out.channels, out.stride};
  if (r.has_shortcut) {
    const Act projected{proj_buf, out.height, out.width, out.channels, out.stride};
    run_conv(r.shortcut, in, k_pad_none, 1, nullptr, projected, prep, stream);
    run_conv(r.conv2, second, k_pad_same, 1, projected.data, out, prep, stream);
  } else {
    run_conv(r.conv2, second, k_pad_same, 1, in.data, out, prep, stream);
  }
}

// Single-head attention across the mid block's pixels, which is what the reference's
// `scaled_dot_product_attention` over a flattened `h * w` comes to. `normed` and `context` have to
// be distinct from `out`: the output projection is a 1x1 convolution, so it reads every input
// channel of a pixel and cannot run in place.
void run_attention(const Attention& a, const Act& in, const Act& out, __half* normed, __half* context,
                   const Pool& pool, cudaStream_t stream) {
  const int n = in.pixels(), c = in.channels;
  kernels::rms_scale(in.data, n, c, in.stride, a.norm, false, in.stride, normed, stream);

  const int wide = 3 * c;
  const Act qkv{pool.qkv, in.height, in.width, wide, wide};
  run_conv(a.to_qkv, {normed, in.height, in.width, c, in.stride}, k_pad_none, 1, nullptr, qkv, pool.prep,
           stream);

  const __half* q = pool.qkv;
  const __half* k = pool.qkv + c;
  const __half* v = pool.qkv + 2 * c;

  for (int base = 0; base < n; base += k_attn_tile) {
    const int rows = std::min(k_attn_tile, n - base);
    linear::dense_gemm({.w = k,
                        .x = q + std::size_t(base) * std::size_t(wide),
                        .y = pool.scores,
                        .m = rows,
                        .n = n,
                        .k = c,
                        .ab_type = CUDA_R_16F,
                        .cd_type = CUDA_R_32F,
                        .compute = CUBLAS_COMPUTE_32F,
                        .ldx = wide,
                        .ldy = n,
                        .alpha = 1.f / std::sqrt(float(c)),
                        .ldw = wide},
                       stream);
    kernels::softmax(pool.scores, rows, n, stream);
    kernels::narrow(pool.scores, std::size_t(rows) * std::size_t(n), pool.scores_half, stream);
    linear::dense_gemm({.w = v,
                        .x = pool.scores_half,
                        .y = context + std::size_t(base) * std::size_t(in.stride),
                        .m = rows,
                        .n = c,
                        .k = n,
                        .ab_type = CUDA_R_16F,
                        .cd_type = CUDA_R_16F,
                        .compute = CUBLAS_COMPUTE_32F,
                        .ldx = n,
                        .ldy = in.stride,
                        .ldw = wide,
                        .trans_w = false},
                       stream);
  }
  // `proj` folds the identity back in as its own residual.
  run_conv(a.proj, {context, in.height, in.width, c, in.stride}, k_pad_none, 1, in.data, out, pool.prep,
           stream);
}

// Walks one half of the autoencoder, ping-ponging the live activation between two planes so neither
// a resnet's output nor the stage shortcut it still owes can be clobbered.
struct Flow {
  Pool pool;
  cudaStream_t stream = nullptr;
  int cur = 0, alt = 1;
  Tap tap = nullptr;
  void* user = nullptr;

  Act at(int plane, int h, int w, int channels) const {
    return {pool.plane[plane], h, w, channels, padded_channels(channels)};
  }
  Act live(int h, int w, int channels) const { return at(cur, h, w, channels); }
  Act next(int h, int w, int channels) const { return at(alt, h, w, channels); }
  void flip() { std::swap(cur, alt); }

  void note(const std::string& name, int h, int w, int channels) const {
    if (tap != nullptr)
      tap(user, name.c_str(), pool.plane[cur], h, w, channels, padded_channels(channels));
  }

  void resnet(const Resnet& r, int h, int w, int in_dim, int out_dim) {
    run_resnet(r, live(h, w, in_dim), next(h, w, out_dim), pool.plane[2], pool.plane[4], pool.prep, stream);
    flip();
  }

  void mid(const Half& half, int h, int w, int channels) {
    resnet(half.mid_first, h, w, channels, channels);
    run_attention(half.mid_attn, live(h, w, channels), next(h, w, channels), pool.plane[4], pool.plane[2],
                  pool, stream);
    flip();
    resnet(half.mid_second, h, w, channels, channels);
  }

  // norm -> silu -> 3x3, the head both halves end with.
  void head(const __half* gamma, const Conv& c, int h, int w, int in_dim, int out_dim) {
    kernels::rms_scale(pool.plane[cur], h * w, in_dim, padded_channels(in_dim), gamma, true,
                       padded_channels(in_dim), pool.plane[2], stream);
    run_conv(c, {pool.plane[2], h, w, in_dim, padded_channels(in_dim)}, k_pad_same, 1, nullptr,
             next(h, w, out_dim), pool.prep, stream);
    flip();
  }
};

// ---------------------------------------------------------------------------------------------
// Loading

struct Staging {
  const Safetensors& st;
  Heap& heap;
  void* device = nullptr;      // raw weights on their way through `prepare_weight`
  std::size_t device_bytes = 0;
  std::vector<float> raw;
  std::vector<__half> packed;
  cudaStream_t stream = nullptr;

  // One hop to the heap. Every weight goes up the same way, and the load is cold enough that a
  // sync per tensor costs nothing against reading the file.
  void* to_device(const void* host, std::size_t bytes) {
    void* dst = heap.alloc(bytes, k_align);
    CUDA_CHECK(cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: load time, before the host buffer is reused
    return dst;
  }

  // `rank` is how many axes the checkpoint gives a norm's gamma: the resnet and head norms carry
  // four, the attention's its image-shaped three.
  const __half* gamma(const std::string& name, int channels, int rank = 4) {
    std::vector<std::int64_t> shape(std::size_t(rank), 1);
    shape[0] = channels;
    expect_float(st, name, shape);
    raw.assign(std::size_t(channels), 0.f);
    read_into(st, name, raw.data(), raw.size());
    packed.assign(raw.size(), __half{});
    for (std::size_t i = 0; i < raw.size(); ++i) packed[i] = __float2half_rn(raw[i]);
    return static_cast<const __half*>(to_device(packed.data(), packed.size() * sizeof(__half)));
  }

  // `flat` is true for the spatial resample, whose weight the checkpoint keeps as a plain 2D
  // convolution rather than the 5D the folded causal ones use.
  Conv conv_at(const std::string& name, int out_dim, int in_dim, int taps, bool flat = false) {
    const int k_pad = padded_channels(out_dim), c_pad = padded_channels(in_dim);
    if (flat) expect_float(st, name + ".weight", {out_dim, in_dim, taps, taps});
    else expect_float(st, name + ".weight", {out_dim, in_dim, 1, taps, taps});
    expect_float(st, name + ".bias", {out_dim});

    const std::size_t taps_sq = std::size_t(taps) * std::size_t(taps);
    raw.assign(std::size_t(out_dim) * std::size_t(in_dim) * taps_sq, 0.f);
    read_into(st, name + ".weight", raw.data(), raw.size());

    // Pad both channel axes with zeros so the conv tiles' multiple-of-eight rule holds.
    packed.assign(std::size_t(k_pad) * std::size_t(c_pad) * taps_sq + std::size_t(k_pad), __half{});
    for (int o = 0; o < out_dim; ++o)
      for (int i = 0; i < in_dim; ++i)
        for (std::size_t t = 0; t < taps_sq; ++t)
          packed[(std::size_t(o) * std::size_t(c_pad) + std::size_t(i)) * taps_sq + t] = __float2half_rn(
              raw[(std::size_t(o) * std::size_t(in_dim) + std::size_t(i)) * taps_sq + t]);

    const std::size_t bias_off = std::size_t(k_pad) * std::size_t(c_pad) * taps_sq;
    raw.assign(std::size_t(out_dim), 0.f);
    read_into(st, name + ".bias", raw.data(), raw.size());
    for (int o = 0; o < out_dim; ++o) packed[bias_off + std::size_t(o)] = __float2half_rn(raw[std::size_t(o)]);

    const std::size_t bytes = packed.size() * sizeof(__half);
    reserve_device(bytes);
    CUDA_CHECK(cudaMemcpyAsync(device, packed.data(), bytes, cudaMemcpyHostToDevice, stream));

    void* slot = heap.alloc(conv::weight_bytes(k_format, k_pad, 1, taps, taps, c_pad), k_align);
    const conv::Weight w = conv::weight_at(k_format, slot, k_pad, 1, taps, taps, c_pad);
    conv::prepare_weight(k_format, static_cast<const __half*>(device),
                         static_cast<const __half*>(device) + bias_off, k_pad, c_pad, 1, taps, taps, 0, w,
                         stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));  // perf-lint-ok: load time, before the staging buffer is reused
    return {w, c_pad, k_pad, taps};
  }

  void reserve_device(std::size_t bytes) {
    if (bytes <= device_bytes) return;
    if (device != nullptr) CUDA_CHECK(cudaFree(device));  // perf-lint-ok: load time, once per size growth
    CUDA_CHECK(cudaMalloc(&device, bytes));               // perf-lint-ok: load time, not a render path
    device_bytes = bytes;
  }

  ~Staging() {
    // perf-lint-ok: load time, releasing the raw-weight staging the prepared weights no longer need
    if (device != nullptr) (void)cudaFree(device);
  }
};

Resnet load_resnet(Staging& s, const std::string& prefix, int in_dim, int out_dim) {
  Resnet r{};
  r.norm1 = s.gamma(prefix + ".residual.0.gamma", in_dim);
  r.conv1 = s.conv_at(prefix + ".residual.2", out_dim, in_dim, 3);
  r.norm2 = s.gamma(prefix + ".residual.3.gamma", out_dim);
  r.conv2 = s.conv_at(prefix + ".residual.6", out_dim, out_dim, 3);
  if (in_dim != out_dim) {
    r.shortcut = s.conv_at(prefix + ".shortcut", out_dim, in_dim, 1);
    r.has_shortcut = true;
  }
  return r;
}

Half load_half(Staging& s, const Config& cfg, bool encoder) {
  const char* side = encoder ? "encoder" : "decoder";
  const char* stages = encoder ? "downsamples" : "upsamples";
  const int resnets = encoder ? cfg.res_blocks : cfg.res_blocks + 1;
  const auto dim = [&](int stage) { return encoder ? cfg.encoder_dim(stage) : cfg.decoder_dim(stage); };

  Half h{};
  const int first = dim(0);
  h.conv_in = s.conv_at(std::string(side) + ".conv1", first, encoder ? cfg.image_channels : cfg.z_dim, 3);

  const int wide = encoder ? cfg.encoder_dim(cfg.stages()) : dim(0);
  const std::string middle = std::string(side) + ".middle";
  h.mid_first = load_resnet(s, middle + ".0", wide, wide);
  h.mid_attn.norm = s.gamma(middle + ".1.norm.gamma", wide, 3);
  h.mid_attn.to_qkv = s.conv_at(middle + ".1.to_qkv", 3 * wide, wide, 1, true);
  h.mid_attn.proj = s.conv_at(middle + ".1.proj", wide, wide, 1, true);
  h.mid_second = load_resnet(s, middle + ".2", wide, wide);

  h.stages.resize(std::size_t(cfg.stages()));
  for (int i = 0; i < cfg.stages(); ++i) {
    Stage& stage = h.stages[std::size_t(i)];
    stage.in_dim = dim(i);
    stage.out_dim = dim(i + 1);
    const std::string prefix = std::string(side) + "." + stages + "." + std::to_string(i) + "." + stages;
    for (int r = 0; r < resnets; ++r)
      stage.resnets.push_back(
          load_resnet(s, prefix + "." + std::to_string(r), r == 0 ? stage.in_dim : stage.out_dim,
                      stage.out_dim));
    if (i + 1 < cfg.stages()) {
      stage.resample = s.conv_at(prefix + "." + std::to_string(resnets) + ".resample.1", stage.out_dim,
                                 stage.out_dim, 3, true);
      stage.has_resample = true;
      // Read the temporal factor off this side's own checkpoint rather than mirroring the other's.
      stage.temporal = s.st.has(prefix + "." + std::to_string(resnets) + ".time_conv.weight");
    }
  }

  const int tail = encoder ? cfg.encoder_dim(cfg.stages()) : dim(cfg.stages());
  h.norm_out = s.gamma(std::string(side) + ".head.0.gamma", tail);
  h.conv_out = s.conv_at(std::string(side) + ".head.2", encoder ? 2 * cfg.z_dim : cfg.image_channels, tail, 3);
  return h;
}

// Widest activation either direction has to hold, in halves, for an image of this size.
std::size_t widest_plane(const Config& cfg, int height, int width, bool decode) {
  std::size_t widest = 0;
  const auto note = [&](int h, int w, int channels) {
    widest = std::max(widest, std::size_t(h) * std::size_t(w) * std::size_t(padded_channels(channels)));
  };
  if (!decode) {
    int h = height, w = width;
    note(h, w, cfg.base_dim);
    for (int s = 0; s < cfg.stages(); ++s) {
      note(h, w, cfg.encoder_dim(s));
      note(h, w, cfg.encoder_dim(s + 1));
      if (s + 1 < cfg.stages()) {
        h /= 2;
        w /= 2;
        note(h, w, cfg.encoder_dim(s + 1));
      }
    }
    note(h, w, 3 * cfg.encoder_dim(cfg.stages()));
    note(h, w, 2 * cfg.z_dim);
    return widest;
  }
  int h = height / k_spatial_ratio, w = width / k_spatial_ratio;
  note(h, w, cfg.decoder_dim(0));
  note(h, w, 3 * cfg.decoder_dim(0));
  for (int s = 0; s < cfg.stages(); ++s) {
    note(h, w, cfg.decoder_dim(s));
    note(h, w, cfg.decoder_dim(s + 1));
    if (s + 1 < cfg.stages()) {
      h *= 2;
      w *= 2;
      note(h, w, cfg.decoder_dim(s + 1));
    }
  }
  note(h, w, cfg.image_channels);
  return widest;
}

struct Budget {
  std::size_t plane = 0;   // halves per activation plane
  std::size_t prep = 0;    // bytes
  std::size_t qkv = 0;     // halves
  std::size_t scores = 0;  // score rows * columns
  std::size_t total() const {
    return 5 * round_up(plane * sizeof(__half), k_align) + prep +
           round_up(qkv * sizeof(__half), k_align) + round_up(scores * sizeof(float), k_align) +
           round_up(scores * sizeof(__half), k_align);
  }
};

Budget budget_for(const Config& cfg, int height, int width, bool decode) {
  Budget b{};
  b.plane = widest_plane(cfg, height, width, decode);
  const int mid_h = height / k_spatial_ratio, mid_w = width / k_spatial_ratio;
  const int mid_dim = decode ? cfg.decoder_dim(0) : cfg.encoder_dim(cfg.stages());
  const int mid_pixels = mid_h * mid_w;
  b.qkv = std::size_t(mid_pixels) * std::size_t(3 * mid_dim);
  b.scores = std::size_t(std::min(k_attn_tile, mid_pixels)) * std::size_t(mid_pixels);
  // Padding is what makes `prepare` necessary, and a same-padded plane is its widest call.
  const int widest_dim = decode ? cfg.decoder_dim(cfg.stages() - 1) : cfg.base_dim;
  const conv::Shape shape{1, 1, height, width, padded_channels(widest_dim)};
  b.prep = round_up(conv::prepared_bytes(k_format, shape, k_pad_same, padded_channels(widest_dim)), k_align);
  return b;
}

Pool carve(const Budget& b, void* scratch, std::size_t bytes) {
  auto* base = static_cast<std::byte*>(scratch);
  std::size_t off = 0;
  const auto take = [&](std::size_t need) {
    void* at = base + off;
    off += round_up(need, k_align);
    H3_CHECK(off <= bytes, "qwenimage vae: scratch is " + std::to_string(bytes) + " bytes, the plan needs " +
                               std::to_string(off));
    return at;
  };
  Pool pool{};
  for (auto*& plane : pool.plane) plane = static_cast<__half*>(take(b.plane * sizeof(__half)));
  pool.prep = take(b.prep);
  pool.qkv = static_cast<__half*>(take(b.qkv * sizeof(__half)));
  pool.scores = static_cast<float*>(take(b.scores * sizeof(float)));
  pool.scores_half = static_cast<__half*>(take(b.scores * sizeof(__half)));
  return pool;
}

}

std::size_t vram_bytes(const Config& cfg) {
  std::size_t total = 0;
  const auto conv_at = [&](int out_dim, int in_dim, int taps) {
    total += round_up(conv::weight_bytes(k_format, padded_channels(out_dim), 1, taps, taps,
                                         padded_channels(in_dim)),
                      k_align);
  };
  const auto norm_at = [&](int dim) { total += round_up(std::size_t(dim) * sizeof(__half), k_align); };
  const auto resnet_at = [&](int in_dim, int out_dim) {
    norm_at(in_dim);
    conv_at(out_dim, in_dim, 3);
    norm_at(out_dim);
    conv_at(out_dim, out_dim, 3);
    if (in_dim != out_dim) conv_at(out_dim, in_dim, 1);
  };
  const auto mid_at = [&](int dim) {
    resnet_at(dim, dim);
    norm_at(dim);
    conv_at(3 * dim, dim, 1);
    conv_at(dim, dim, 1);
    resnet_at(dim, dim);
  };

  conv_at(cfg.base_dim, cfg.image_channels, 3);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.encoder_dim(s), out_dim = cfg.encoder_dim(s + 1);
    for (int r = 0; r < cfg.res_blocks; ++r) resnet_at(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) conv_at(out_dim, out_dim, 3);
  }
  const int enc_tail = cfg.encoder_dim(cfg.stages());
  mid_at(enc_tail);
  norm_at(enc_tail);
  conv_at(2 * cfg.z_dim, enc_tail, 3);
  conv_at(2 * cfg.z_dim, 2 * cfg.z_dim, 1);
  conv_at(cfg.z_dim, cfg.z_dim, 1);

  const int dec_head = cfg.decoder_dim(0);
  conv_at(dec_head, cfg.z_dim, 3);
  mid_at(dec_head);
  for (int s = 0; s < cfg.stages(); ++s) {
    const int in_dim = cfg.decoder_dim(s), out_dim = cfg.decoder_dim(s + 1);
    for (int r = 0; r <= cfg.res_blocks; ++r) resnet_at(r == 0 ? in_dim : out_dim, out_dim);
    if (s + 1 < cfg.stages()) conv_at(out_dim, out_dim, 3);
  }
  const int dec_tail = cfg.decoder_dim(cfg.stages());
  norm_at(dec_tail);
  conv_at(cfg.image_channels, dec_tail, 3);
  return total;
}

Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream) {
  Staging s{st, heap, nullptr, 0, {}, {}, stream};
  Weights w{};
  w.encoder = load_half(s, cfg, true);
  w.quant = s.conv_at("conv1", 2 * cfg.z_dim, 2 * cfg.z_dim, 1);
  w.post_quant = s.conv_at("conv2", cfg.z_dim, cfg.z_dim, 1);
  w.decoder = load_half(s, cfg, false);

  // Three short vectors the latent conversions read on every call, so they go up once.
  const std::size_t count = std::size_t(cfg.z_dim);
  std::vector<float> stats(3 * count);
  for (std::size_t i = 0; i < count; ++i) {
    stats[i] = latents_mean()[i];
    stats[count + i] = latents_std()[i];
    stats[2 * count + i] = 1.f / latents_std()[i];
  }
  auto* on_device = static_cast<float*>(s.to_device(stats.data(), stats.size() * sizeof(float)));
  w.mean = on_device;
  w.std_dev = on_device + count;
  w.inv_std = on_device + 2 * count;
  return w;
}

std::size_t encode_scratch_bytes(const Config& cfg, int height, int width) {
  return budget_for(cfg, height, width, false).total();
}

std::size_t decode_scratch_bytes(const Config& cfg, int height, int width) {
  return budget_for(cfg, height, width, true).total();
}

void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream, Tap tap,
            void* user) {
  H3_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "qwenimage vae encode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = budget_for(cfg, height, width, false);
  Flow f{carve(b, scratch, scratch_bytes), stream, 0, 1, tap, user};

  // The image lands in the plane the stage shortcut takes over once `conv_in` has consumed it.
  const Act image = f.at(3, height, width, cfg.image_channels);
  kernels::pack_image(rgb, height * width, cfg.image_channels, image.stride, image.data, stream);
  run_conv(w.encoder.conv_in, image, k_pad_same, 1, nullptr, f.live(height, width, cfg.base_dim), f.pool.prep,
           stream);
  f.note("enc.conv_in", height, width, cfg.base_dim);

  int h = height, wide = width;
  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = w.encoder.stages[std::size_t(index)];
    const int out_h = stage.has_resample ? h / 2 : h;
    const int out_w = stage.has_resample ? wide / 2 : wide;

    // Wan's parameter-free shortcut, pooled straight to the stage's output shape, which frees the
    // stage input's own plane right away instead of holding it to the end.
    const Act shortcut = f.at(3, out_h, out_w, stage.out_dim);
    kernels::avg_down(f.pool.plane[f.cur], h, wide, stage.in_dim, padded_channels(stage.in_dim),
                      stage.out_dim, shortcut.stride, stage.has_resample ? 2 : 1, stage.temporal ? 2 : 1,
                      shortcut.data, stream);

    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      run_conv(stage.resample, f.live(h, wide, stage.out_dim), k_pad_down, 2, nullptr,
               f.next(out_h, out_w, stage.out_dim), f.pool.prep, stream);
      f.flip();
    }
    kernels::add(shortcut.data, out_h * out_w, stage.out_dim, shortcut.stride,
                 padded_channels(stage.out_dim), f.pool.plane[f.cur], stream);
    h = out_h;
    wide = out_w;
    f.note("enc.down." + std::to_string(index), h, wide, stage.out_dim);
  }

  const int tail = cfg.encoder_dim(cfg.stages());
  f.mid(w.encoder, h, wide, tail);
  f.note("enc.mid", h, wide, tail);

  const int moments = 2 * cfg.z_dim;
  f.head(w.encoder.norm_out, w.encoder.conv_out, h, wide, tail, moments);
  f.note("enc.out", h, wide, moments);

  run_conv(w.quant, f.live(h, wide, moments), k_pad_none, 1, nullptr, f.next(h, wide, moments), f.pool.prep,
           stream);
  f.flip();
  f.note("enc.quant", h, wide, moments);

  // Conditioning takes the distribution's mode, which is the first half of the moments.
  kernels::latent_out(f.pool.plane[f.cur], h * wide, cfg.z_dim, padded_channels(moments), w.mean, w.inv_std,
                      latent, stream);
}

void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width, void* scratch,
            std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream, Tap tap, void* user) {
  H3_CHECK(height > 0 && width > 0 && height % k_spatial_ratio == 0 && width % k_spatial_ratio == 0,
           "qwenimage vae decode: " + std::to_string(width) + "x" + std::to_string(height) +
               " is not a positive multiple of " + std::to_string(k_spatial_ratio));
  const Budget b = budget_for(cfg, height, width, true);
  Flow f{carve(b, scratch, scratch_bytes), stream, 0, 1, tap, user};

  int h = height / k_spatial_ratio, wide = width / k_spatial_ratio;
  const Act z = f.live(h, wide, cfg.z_dim);
  kernels::latent_in(latent, h * wide, cfg.z_dim, w.mean, w.std_dev, z.stride, z.data, stream);
  run_conv(w.post_quant, z, k_pad_none, 1, nullptr, f.next(h, wide, cfg.z_dim), f.pool.prep, stream);
  f.flip();
  f.note("dec.post_quant", h, wide, cfg.z_dim);

  const int head = cfg.decoder_dim(0);
  run_conv(w.decoder.conv_in, f.live(h, wide, cfg.z_dim), k_pad_same, 1, nullptr, f.next(h, wide, head),
           f.pool.prep, stream);
  f.flip();
  f.note("dec.conv_in", h, wide, head);

  f.mid(w.decoder, h, wide, head);
  f.note("dec.mid", h, wide, head);

  for (int index = 0; index < cfg.stages(); ++index) {
    const Stage& stage = w.decoder.stages[std::size_t(index)];
    const int out_h = stage.has_resample ? h * 2 : h;
    const int out_w = stage.has_resample ? wide * 2 : wide;

    // Only an upsampling stage carries the duplicated shortcut; the last one has none.
    Act shortcut{};
    if (stage.has_resample) {
      shortcut = f.at(3, out_h, out_w, stage.out_dim);
      kernels::dup_up(f.pool.plane[f.cur], h, wide, stage.in_dim, padded_channels(stage.in_dim),
                      stage.out_dim, shortcut.stride, 2, stage.temporal ? 2 : 1, shortcut.data, stream);
    }

    for (std::size_t r = 0; r < stage.resnets.size(); ++r)
      f.resnet(stage.resnets[r], h, wide, r == 0 ? stage.in_dim : stage.out_dim, stage.out_dim);

    if (stage.has_resample) {
      kernels::upsample2x(f.pool.plane[f.cur], h, wide, stage.out_dim, padded_channels(stage.out_dim),
                          padded_channels(stage.out_dim), f.pool.plane[2], stream);
      run_conv(stage.resample,
               {f.pool.plane[2], out_h, out_w, stage.out_dim, padded_channels(stage.out_dim)}, k_pad_same, 1,
               nullptr, f.next(out_h, out_w, stage.out_dim), f.pool.prep, stream);
      f.flip();
      kernels::add(shortcut.data, out_h * out_w, stage.out_dim, shortcut.stride,
                   padded_channels(stage.out_dim), f.pool.plane[f.cur], stream);
    }
    h = out_h;
    wide = out_w;
    f.note("dec.up." + std::to_string(index), h, wide, stage.out_dim);
  }

  const int last = cfg.decoder_dim(cfg.stages());
  f.head(w.decoder.norm_out, w.decoder.conv_out, h, wide, last, cfg.image_channels);
  f.note("dec.out", h, wide, cfg.image_channels);
  kernels::unpack_image(f.pool.plane[f.cur], h * wide, padded_channels(cfg.image_channels), rgb, stream);
}

}
