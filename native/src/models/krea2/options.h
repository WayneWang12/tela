#pragma once

#include "engine/options.h"
#include "models/krea2/layout.h"

#include <filesystem>
#include <string_view>
#include <vector>

namespace h3::models::krea2 {

// Bare filenames resolve under `<model root>/<folder>/`; a path is taken as given.
inline constexpr std::string_view k_dit_turbo_file = "krea2_turbo_bf16.safetensors";
// A 4B Qwen3-VL, tapped at twelve of its layers rather than read at the last one.
inline constexpr std::string_view k_text_bf16_file = "qwen3vl_4b_bf16.safetensors";
// Wan 2.1's autoencoder, which this family shares with the first Qwen-Image.
inline constexpr std::string_view k_vae_file = "qwen_image_vae.safetensors";

// The turbo checkpoint's own defaults: a megapixel, eight steps, and no guidance -- it is
// distilled, so the reference sets `guidance_scale` to zero and runs one pass per step.
inline constexpr double k_default_megapixels = 1.0;
// The area a reference picture is encoded at. The edit LoRAs were trained with references capped
// here, so this is what reproduces their results -- but a reference only lines up with the target
// spatially when their latent grids agree, so raising it is sometimes the point.
inline constexpr double k_default_ref_megapixels = 1.0;
inline constexpr int k_default_steps = 8;
inline constexpr float k_default_cfg = 1.0f;

struct Options : engine::Options {
  Options() {
    text_encoder = k_text_bf16_file;
    sampler_name = "euler";
  }

  std::filesystem::path vae = k_vae_file;
  // Krea 2 ships a base model and a distilled one, identical in architecture, and they warp the
  // sigma ramp differently: the distilled one fixes its shift where the base reads it off the token
  // count. Nothing in the checkpoint says which it is, so it is an option, defaulted to the turbo
  // weights tela resolves by default.
  bool distilled = true;
  // An explicit sigma ladder, when the checkpoint ships one, which overrides `distilled` entirely:
  // the numbers come out of the distillation, not out of a formula over the token count.
  std::vector<float> knots;
  // How large a reference picture is encoded. See `k_default_ref_megapixels` for why it moves.
  double ref_megapixels = k_default_ref_megapixels;
  // How the references reach the blocks. Off, they ride in the sequence and see the prompt and the
  // noisy image along with each other. On, they are encoded once into keys and values and see only
  // each other, which is what ai-toolkit's `kv_cache` option trains an adapter to expect -- and it
  // is also the faster path, since one pass replaces one per step. An adapter wants the mode it was
  // trained under; the reference implementation defaults this off, so this does too.
  bool ref_kv_cache = false;
  // What the references' keys count for against everything else the image attends to. One is what
  // they were trained to count for; the adapters this reproduces were trained against a node whose
  // own scale runs 2 to 3 for putting a subject into a scene and 4 for a strong likeness, with the
  // last reference taken as the subject and any earlier one as the scene. Above roughly ten the
  // image stops being a render of the prompt and becomes a copy of the reference.
  float ref_boost = 1.0f;
  float ref_boost_a = 1.0f;
  // Where the references sit on the rotation's height and width axes, under the same convention as
  // the weights: the last reference is the subject and any earlier one the scene. `aligned` is what
  // the adapters were trained on and is what keeps a skeleton or an empty scene where it is;
  // `beside` shares no position with the target, which leaves the model free to re-pose what it
  // reads off a character sheet.
  h3::krea2::Place ref_place = h3::krea2::Place::aligned;
  h3::krea2::Place ref_place_a = h3::krea2::Place::aligned;
};

Options resolve(const engine::Options& base);

}
