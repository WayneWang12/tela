#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "models/wanvae/blocks.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace h3::krea2::vae {

// Krea 2 runs the original Qwen-Image autoencoder, which is Wan 2.1's: 16 latent channels, eight
// pixels per latent, and an upsample that halves the channel count on the way out, where Wan 2.2's
// keeps it. The blocks themselves come from `models/wanvae`.
//
// Both directions skip the two `time_conv` layers the checkpoint carries. They downsample and
// upsample along time, and the reference's frame cache leaves them out of the first chunk -- which
// a still is. Loading them would be loading weights nothing runs.
inline constexpr int k_spatial_ratio = 8;

using wanvae::Act;
using wanvae::Attention;
using wanvae::Conv;
using wanvae::padded_channels;
using wanvae::Pool;
using wanvae::Resnet;
using wanvae::Tap;

struct Config {
  int image_channels = 0;     // 3
  int z_dim = 0;              // 16
  int base_dim = 0;           // 96
  int res_blocks = 0;         // 2; a decoder stage runs one more than that
  std::vector<int> dim_mult;  // [1, 2, 4, 4]

  int stages() const noexcept { return int(dim_mult.size()); }

  // How much smaller a latent is than the picture. Every stage but the first halves each axis, so
  // the usual four multipliers come to eight.
  int spatial_scale() const noexcept { return 1 << (stages() - 1); }

  // The encoder walks the multipliers forwards: a stage widens to its own and reads the one before
  // it, so only the stages that widen need a projected shortcut.
  int down_in(int index) const noexcept;
  int down_out(int index) const noexcept;

  // The reference's own `dims`: `base_dim * ([dim_mult.back()] + reversed(dim_mult))`, which is one
  // more value than there are stages.
  int dim(int index) const noexcept;
  // A decoder stage's first resnet reads what the previous stage's upsample left behind, and that
  // upsample halved the channels -- which is why the first resnet of every stage but the first
  // needs a projected shortcut.
  int up_in(int index) const noexcept;
  int up_out(int index) const noexcept;

  static Config load(const Safetensors& st);
};

bool is_vae_checkpoint(const Safetensors& st);

// Per-channel statistics the DiT's latent space is normalised by. They live in the model's config
// rather than the checkpoint, so they are constants here, keyed to `z_dim` 16.
std::span<const float> latents_mean();
std::span<const float> latents_std();

// One down or up stage. The encoder downsamples with a stride-2 convolution padded on the far side
// only; the decoder upsamples nearest-neighbour then convolves the channels in half. Neither
// carries a parameter-free shortcut -- those are Wan 2.2's addition.
struct Stage {
  std::vector<Resnet> resnets;
  Conv resample{};
  bool has_resample = false;
  int in_dim = 0, out_dim = 0;
};

struct Half {
  Conv conv_in{};
  std::vector<Stage> stages;
  Resnet mid_first{}, mid_second{};
  Attention mid_attn{};
  const __half* norm_out = nullptr;
  Conv conv_out{};
};

struct Weights {
  Half encoder, decoder;
  Conv quant{}, post_quant{};
  // The published latent statistics, uploaded once so neither direction has to stage them per call.
  const float* mean = nullptr;
  const float* std_dev = nullptr;
  const float* inv_std = nullptr;
};

std::size_t vram_bytes(const Config& cfg);
Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream);

// Scratch for one image of this size, which both directions size from the geometry they walk.
std::size_t encode_scratch_bytes(const Config& cfg, int height, int width);
std::size_t decode_scratch_bytes(const Config& cfg, int height, int width);

// `rgb` is `height * width * 3` bytes. `latent` receives `z_dim * (height/8) * (width/8)` floats,
// already shifted and scaled into the DiT's space. The encoder emits a mean and a log-variance;
// this takes the mean, which is what an edit starts from.
void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream,
            Tap tap = nullptr, void* user = nullptr);

// Inverse of `encode`: `latent` is in the DiT's space and `rgb` receives `height * width * 3` bytes.
void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width,
            void* scratch, std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream,
            Tap tap = nullptr, void* user = nullptr);

}
