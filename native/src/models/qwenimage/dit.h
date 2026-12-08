#pragma once

#include "models/qwenimage/layout.h"
#include "models/qwenimage/weights.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <vector>

namespace h3::qwenimage {

// Keys and values for the cacheable prefix, one run per block, in the layout
// `flash::Args::write_kv` writes and `prefix_kv` reads:
// [k head][row][head_dim] then [v head][row][head_dim].
//
// Prefill writes every row and decode reads back only the leading `prefix_rows` of them, which is
// why the rows per head stay at the prefill width.
struct Cache {
  __nv_bfloat16* kv = nullptr;
  int rows = 0;        // rows per head actually stored
  int prefix_rows = 0; // the leading rows decode attends to

  static std::size_t bytes(const Config& cfg, int blocks, int rows);
  __nv_bfloat16* block(const Config& cfg, int index) const;
};

// Sinusoidal embedding of `[timestep, 0]`, `cos` in the first half of the channels and `sin` in the
// second. The t = 0 row is what text and condition-image tokens modulate from, which is what makes
// their keys and values reusable across steps.
std::vector<__nv_bfloat16> time_embedding(float timestep);

std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout, bool decode);

// Scratch for `pack`, which the pipeline runs once per step before `forward`.
std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, int text_rows, int latent_rows);

// Projects the text encoder's states and the latents into the model's hidden width and lays them out
// in joint-sequence order. `source` is a device copy of `Layout::source`.
// On a decode step only the target rows go in, and every one of them is an image row, so packing
// them is the patch projection and nothing else.
void pack(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
          nn::Tensor<const __nv_bfloat16> text, nn::Tensor<const __nv_bfloat16> latents,
          const std::int32_t* source, bool decode, nn::Tensor<__nv_bfloat16> joint);

// Prefill (`decode == false`) runs the whole joint sequence and leaves the prefix's keys and values
// in `cache`; decode runs only the target image's rows and reads that prefix back. `joint` and
// `out` cover the same rows either way.
//
// `rope` and `mod_ranges` are device copies of what `rope_table` and `Layout::plan` built. Both
// depend only on the layout, so a render uploads them once and reuses them for every step.
void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, nn::Tensor<const __nv_bfloat16> joint, const float2* rope,
             const norm::Range* mod_ranges, Cache& cache, bool decode, nn::Tensor<__nv_bfloat16> out);

}
