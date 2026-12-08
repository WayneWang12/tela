#pragma once

#include "core/safetensors.h"

#include <array>

namespace h3::krea2 {

// Not in the checkpoint, so they are constants here, taken from the reference model's own defaults.
// Six per block: scale, shift and gate, once before attention and once before the feed-forward.
inline constexpr int k_mod_parts = 6;
// Two for the final layer: scale and shift, no gate.
inline constexpr int k_final_mod_parts = 2;
inline constexpr std::array<int, 3> k_rope_axes = {32, 48, 48};
inline constexpr float k_rope_theta = 1000.f;
inline constexpr float k_eps = 1e-5f;
// The autoencoder's stride into the transformer's token grid. The DiT only ever sees the product
// (`first.weight` is `[hidden, latent_channels * patch_size^2]`), so the split has to come from
// somewhere; it is the reference pipeline's own `patch_size`.
inline constexpr int k_patch_size = 2;

struct Config {
  int blocks = 0;
  int hidden = 0;
  int heads = 0;
  int kv_heads = 0;
  int head_dim = 0;
  int ffn = 0;
  int latent_channels = 0;
  int patch_size = k_patch_size;
  // The width of the sinusoidal flow-time encoding, which is `tmlp.0`'s input.
  int timestep_dim = 0;

  // The text tower: a stack of `text_layers` hidden states tapped from the text encoder, fused into
  // one sequence before it ever reaches a transformer block.
  int text_dim = 0;
  int text_layers = 0;
  int text_heads = 0;
  int text_kv_heads = 0;
  int text_head_dim = 0;
  int text_ffn = 0;
  int layerwise_blocks = 0;
  int refiner_blocks = 0;

  std::array<int, 3> rope_axes = k_rope_axes;
  float rope_theta = k_rope_theta;
  float eps = k_eps;

  constexpr int q_dim() const noexcept { return heads * head_dim; }
  constexpr int kv_dim() const noexcept { return kv_heads * head_dim; }
  constexpr int patch_elems() const noexcept { return latent_channels * patch_size * patch_size; }

  // One shared projection feeds every block; each block then adds its own learned table on top.
  constexpr int mod_rows() const noexcept { return k_mod_parts * hidden; }

  constexpr int text_q_dim() const noexcept { return text_heads * text_head_dim; }
  constexpr int text_kv_dim() const noexcept { return text_kv_heads * text_head_dim; }

  static Config load(const Safetensors& st);
};

bool is_krea2_checkpoint(const Safetensors& st);

}
