#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "kernels/conv/conv.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <string>
#include <vector>

namespace h3::wanvae {

// Wan's causal 3D autoencoder, as a still image sees it. Two generations of it are in use here --
// Wan 2.1's, which Qwen-Image and Krea 2 decode with, and Wan 2.2's, which Qwen-Image 2.1 uses --
// and they differ only in how the stages are shaped and named. The blocks below are the same in
// both, so they live here and each generation assembles them its own way.
//
// A still folds the temporal axis away. Every convolution in the stack is causal: it zero-pads two
// frames ahead of the input and reads three, so with one frame and no feature cache only the last
// temporal tap of the kernel ever multiplies anything. That is what `temporal_taps` is for -- the
// loader keeps that tap and drops the rest. It is also why the temporal upsamplers never run: the
// reference skips them outright on the first frame of a chunk.

// cuBLASLt's conv tiles want channels in multiples of eight; only the image's own three or four
// fall short, exactly as they do in the full model.
inline constexpr int k_channel_align = 8;

constexpr int padded_channels(int c) noexcept {
  return (c + k_channel_align - 1) / k_channel_align * k_channel_align;
}

inline constexpr conv::Format k_format = conv::Format::fp16;
inline constexpr conv::Path k_path = conv::Path::base;
inline constexpr std::size_t k_align = 256;

// Queries per pass through the mid block's attention. Tiling keeps the score matrix bounded no
// matter how large the image is.
inline constexpr int k_attn_tile = 512;

// This autoencoder zero-pads: its convolutions are `F.pad` with the default constant mode, not the
// reflection H3's video stack wants.
inline constexpr conv::Pad k_pad_same{0, 1, 1, 1, 1, conv::Edge::zero};
inline constexpr conv::Pad k_pad_none{0, 0, 0, 0, 0, conv::Edge::zero};
// `ZeroPad2d((0, 1, 0, 1))` ahead of a stride-2 convolution: one row and column on the far side.
inline constexpr conv::Pad k_pad_down{0, 0, 1, 0, 1, conv::Edge::zero};

constexpr std::size_t round_up(std::size_t bytes, std::size_t to) noexcept {
  return (bytes + to - 1) / to * to;
}

// One activation: NHWC with the single frame folded away. `stride` is the channels a pixel occupies,
// which exceeds `channels` when a convolution wanted them padded to eight.
struct Act {
  __half* data = nullptr;
  int height = 0, width = 0, channels = 0, stride = 0;

  int pixels() const noexcept { return height * width; }
  conv::Shape shape() const noexcept { return {1, 1, height, width, stride}; }
};

struct Conv {
  conv::Weight w{};
  int in_dim = 0, out_dim = 0, taps = 0;  // `taps` is the spatial kernel: 1 or 3
};

struct Resnet {
  const __half* norm1 = nullptr;
  const __half* norm2 = nullptr;
  Conv conv1{}, conv2{}, shortcut{};
  bool has_shortcut = false;
};

struct Attention {
  const __half* norm = nullptr;
  Conv to_qkv{}, proj{};
};

struct Pool {
  __half* plane[5] = {};  // ping, pong, norm scratch, stage shortcut, shortcut projection
  void* prep = nullptr;
  __half* qkv = nullptr;
  float* scores = nullptr;
  __half* scores_half = nullptr;
};

void run_conv(const Conv& c, const Act& in, conv::Pad pad, int stride_hw, const __half* residual,
              const Act& out, void* prep, cudaStream_t stream);

// norm -> silu -> 3x3 -> norm -> silu -> 3x3, with the shortcut taken from the block's own input and
// folded in as the second convolution's residual.
void run_resnet(const Resnet& r, const Act& in, const Act& out, __half* norm_buf, __half* proj_buf,
                void* prep, cudaStream_t stream);

// Single-head attention across the mid block's pixels, which is what the reference's
// `scaled_dot_product_attention` over a flattened `h * w` comes to. `normed` and `context` have to
// be distinct from `out`: the output projection is a 1x1 convolution, so it reads every input
// channel of a pixel and cannot run in place.
void run_attention(const Attention& a, const Act& in, const Act& out, __half* normed, __half* context,
                   const Pool& pool, cudaStream_t stream);

// Optional per-stage observation, which the parity tests use to localise a mismatch rather than
// bisect a stack by hand. Rendering passes nothing and pays nothing.
using Tap = void (*)(void* user, const char* name, const __half* data, int height, int width, int channels,
                     int stride);

// One hop from the checkpoint to the heap. Every weight goes up the same way, and the load is cold
// enough that a sync per tensor costs nothing against reading the file.
struct Staging {
  const Safetensors& st;
  Heap& heap;
  cudaStream_t stream = nullptr;
  // How many temporal taps the checkpoint stores per convolution: 1 once a generation has already
  // folded the axis away, 3 while it still carries the causal kernel.
  int temporal_taps = 1;

  void* device = nullptr;  // raw weights on their way through `prepare_weight`
  std::size_t device_bytes = 0;
  std::vector<float> raw;
  std::vector<__half> packed;

  Staging(const Safetensors& file, Heap& h, cudaStream_t s, int taps)
      : st(file), heap(h), stream(s), temporal_taps(taps) {}
  ~Staging();

  void* to_device(const void* host, std::size_t bytes);

  // `rank` is how many axes the checkpoint gives a norm's gamma: the resnet and head norms carry
  // four, the attention's its image-shaped three.
  const __half* gamma(const std::string& name, int channels, int rank = 4);

  // `flat` is true for the spatial resample, whose weight the checkpoint keeps as a plain 2D
  // convolution rather than the 5D the causal ones use.
  Conv conv_at(const std::string& name, int out_dim, int in_dim, int taps, bool flat = false);

  void reserve_device(std::size_t bytes);
};

Resnet load_resnet(Staging& s, const std::string& prefix, int in_dim, int out_dim);

// What one direction's scratch has to hold. A generation walks its own geometry and notes every
// activation it materialises and every convolution that has to stage a padded copy. Sizing the
// staging buffer from a guessed widest stage is how it ends up short: the widest padded copy is
// not the widest activation, and on this autoencoder the two land in different stages.
struct Budget {
  std::size_t plane = 0;   // halves per activation plane
  std::size_t prep = 0;    // bytes
  std::size_t qkv = 0;     // halves
  std::size_t scores = 0;  // score rows * columns

  void plane_at(int height, int width, int channels);
  // A convolution over this activation with this padding, which is what `prepare` has to write.
  void prepare_at(int height, int width, int channels, conv::Pad pad);
  // The mid block's attention, which also fixes the plane the three projections share.
  void attention_at(int height, int width, int channels);
  std::size_t total() const;
};

Pool carve(const Budget& b, void* scratch, std::size_t bytes, const char* who);

// What one convolution or norm costs on the heap, for sizing a budget before loading anything.
std::size_t conv_bytes(int out_dim, int in_dim, int taps);
std::size_t norm_bytes(int dim);
std::size_t resnet_bytes(int in_dim, int out_dim);
std::size_t mid_bytes(int dim);

}
