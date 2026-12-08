#pragma once

#include "engine/options.h"

#include <filesystem>
#include <string_view>

namespace h3::models::qwenimage {

// Bare filenames resolve under `<model root>/<folder>/`; a path is taken as given.
inline constexpr std::string_view k_dit_bf16_file = "qwen_image_2.1_bf16.safetensors";
inline constexpr std::string_view k_dit_int8_file = "qwen_image_2.1_int8_convrot.safetensors";
// The official bf16 encoder. The ComfyUI INT8 build of it is a convrot-256 checkpoint, which tela
// does not read; quantize this one with `tela quantize --format int4` for a smaller resident set.
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_8b_bf16.safetensors";
inline constexpr std::string_view k_vae_file = "qwen_image_2.1_vae_bf16.safetensors";

// The reference pipeline's own defaults: `output_resolution=1024`, so a 1024x1024 area, forty
// steps, and `true_cfg_scale=1.0` -- guidance off until a negative prompt asks for it.
inline constexpr double k_default_megapixels = 1024.0 * 1024.0 / 1e6;
inline constexpr int k_default_steps = 40;
inline constexpr float k_default_cfg = 1.0f;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_bf16_file;
    sampler_name = "euler";
  }

  std::filesystem::path vae = k_vae_file;
};

Options resolve(const engine::Options& base);

}
