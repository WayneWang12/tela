#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "kernels/conv/conv.h"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace h3::qwenimage::vae {

// Qwen-Image 2.1 reuses Wan 2.2's causal 3D autoencoder, and a still image folds every causal
// convolution's single frame away: the reference's own image specialisation refuses a feature
// cache, which is what gates the temporal convolutions, so the `time_conv` weights in the
// checkpoint never run. What is left is the 2D stack this file implements.
inline constexpr int k_spatial_ratio = 16;

// cuBLASLt's conv tiles want channels in multiples of eight; only the image's own four (RGB plus
// alpha) fall short, exactly as they do in the full model.
inline constexpr int k_channel_align = 8;

constexpr int padded_channels(int c) noexcept {
  return (c + k_channel_align - 1) / k_channel_align * k_channel_align;
}

struct Config {
  int image_channels = 0;     // 4: RGB plus the alpha a photo pipeline pads opaque
  int z_dim = 0;              // 64 latent channels; the encoder emits twice that
  int base_dim = 0;           // 96
  int decoder_base_dim = 0;   // 144
  int res_blocks = 0;         // 2 for the encoder, one more per stage in the decoder
  std::vector<int> dim_mult;  // [1, 2, 4, 8, 8]
  std::vector<std::uint8_t> temporal_down;

  int stages() const noexcept { return int(dim_mult.size()); }
  int encoder_dim(int stage) const noexcept;  // channels entering stage `stage`
  int decoder_dim(int stage) const noexcept;

  static Config load(const Safetensors& st);
};

bool is_vae_checkpoint(const Safetensors& st);

// Per-channel statistics the DiT's latent space is normalised by. They live in the model card
// rather than the checkpoint, so they are constants here, keyed to `z_dim` 64.
std::span<const float> latents_mean();
std::span<const float> latents_std();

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

// One down or up stage. The encoder downsamples with a strided convolution and adds an
// average-pooled shortcut; the decoder upsamples nearest-neighbour then convolves and adds a
// duplicated shortcut. `temporal` records the factor the reference would apply along time, which
// for a still turns into a zero frame the shortcut averages in (encoder) or a frame the shortcut
// drops (decoder) -- not something a still can skip, since it changes the result.
struct Stage {
  std::vector<Resnet> resnets;
  Conv resample{};
  bool has_resample = false;
  int in_dim = 0, out_dim = 0;
  bool temporal = false;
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

// Optional per-stage observation, which the parity test uses to localise a mismatch rather than
// bisect a five-stage stack by hand. Rendering passes nothing and pays nothing.
using Tap = void (*)(void* user, const char* name, const __half* data, int height, int width, int channels,
                     int stride);

std::size_t vram_bytes(const Config& cfg);
Weights load(const Safetensors& st, const Config& cfg, Heap& heap, cudaStream_t stream);

// Scratch for one image of this size, which both directions size from the widest stage.
std::size_t encode_scratch_bytes(const Config& cfg, int height, int width);
std::size_t decode_scratch_bytes(const Config& cfg, int height, int width);

// `rgb` is `height * width * 3` bytes. `latent` receives `z_dim * (height/16) * (width/16)` floats,
// already shifted and scaled into the DiT's space.
void encode(const Config& cfg, const Weights& w, const std::uint8_t* rgb, int height, int width,
            void* scratch, std::size_t scratch_bytes, float* latent, cudaStream_t stream, Tap tap = nullptr,
            void* user = nullptr);

// Inverse of `encode`: `latent` is in the DiT's space and `rgb` receives `height * width * 3` bytes.
void decode(const Config& cfg, const Weights& w, const float* latent, int height, int width,
            void* scratch, std::size_t scratch_bytes, std::uint8_t* rgb, cudaStream_t stream,
            Tap tap = nullptr, void* user = nullptr);

}
