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

// Krea 2 decodes with the original Qwen-Image autoencoder, which is Wan 2.1's: 16 latent channels,
// eight pixels per latent, and an upsample that halves the channel count on the way out, where Wan
// 2.2's keeps it. Only the decoder is here -- nothing in a text-to-image render encodes, and the
// blocks themselves come from `models/wanvae`.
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

  // The reference's own `dims`: `base_dim * ([dim_mult.back()] + reversed(dim_mult))`, which is one
  // more value than there are stages.
  int dim(int index) const noexcept;
  // A stage's first resnet reads what the previous stage's upsample left behind, and that upsample
  // halved the channels -- which is why the first resnet of every stage but the first needs a
  // projected shortcut.
  int stage_in(int index) const noexcept;
  int stage_out(int index) const noexcept;

  static Config load(const Safetensors& st);
};

bool is_vae_checkpoint(const Safetensors& st);

// Per-channel statistics the DiT's latent space is normalised by. They live in the model's config
// rather than the checkpoint, so they are constants here, keyed to `z_dim` 16.
std::span<const float> latents_mean();
std::span<const float> latents_std();

struct Stage {
  std::vector<Resnet> resnets;
  Conv resample{};
  bool has_resample = false;
  int in_dim = 0, out_dim = 0;
};

struct Weights {
  Conv post_quant{}, conv_in{};
  Resnet mid_first{}, mid_second{};
  Attention mid_attn{};
  std::vector<Stage> stages;
  const __half* norm_out = nullptr;
  Conv conv_out{};
  // The published latent statistics, uploaded once so a decode does not stage them per call.
  const float* mean = nullptr;
  const float* std_dev = nullptr;
};

std::size_t vram_bytes(const Config& cfg);
Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream);

// Scratch for one image of this size, sized from the widest stage.
std::size_t decode_scratch_bytes(const Config& cfg, int height, int width);

// `latent` is `z_dim * (height/8) * (width/8)` floats in the DiT's space; `rgb` receives
// `height * width * 3` bytes.
void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width,
            void* scratch, std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream,
            Tap tap = nullptr, void* user = nullptr);

}
