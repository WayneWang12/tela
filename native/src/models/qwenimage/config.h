#pragma once

#include "core/safetensors.h"

#include <array>

namespace h3::qwenimage {

inline constexpr int k_head_dim = 128;
inline constexpr int k_timestep_dim = 256;
inline constexpr int k_mod_parts = 4;

struct Config {
  int blocks = 0;
  int hidden = 0;
  int heads = 0;
  int head_dim = k_head_dim;
  int ffn = 0;
  int latent_channels = 0;
  int context_dim = 0;
  int patch_size = 1;
  std::array<int, 3> rope_axes = {16, 56, 56};
  float rope_theta = 10000.f;
  bool causal_condition = true;
  float eps = 1e-6f;

  constexpr int q_dim() const noexcept { return heads * head_dim; }
  constexpr int patch_elems() const noexcept { return latent_channels * patch_size * patch_size; }

  // One shared projection feeds every block: 2 sites (attn, mlp) x 2 params (scale, gate).
  constexpr int mod_rows() const noexcept { return k_mod_parts * hidden; }

  static Config load(const Safetensors& st);
};

bool is_qwenimage_checkpoint(const Safetensors& st);

}
