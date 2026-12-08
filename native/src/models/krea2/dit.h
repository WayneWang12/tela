#pragma once

#include "models/common/kv_cache.h"
#include "models/krea2/config.h"
#include "models/krea2/layout.h"
#include "models/krea2/weights.h"
#include "nn/ctx.h"
#include "nn/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace h3::krea2 {

// The flow-time embedding the reference builds on the host: cosines then sines of `1000 * t`.
std::vector<__nv_bfloat16> time_embedding(const Config& cfg, float timestep);

// Fuses the tapped text-encoder layers into one sequence and projects it to the transformer's
// width. `tapped` is `[text_rows * text_layers, text_dim]`, layer-major within each token, which is
// the order the encoder's taps come out in.
nn::Tensor<__nv_bfloat16> encode_text(nn::Ctx& c, const Config& cfg, const Weights& w,
                                      nn::Tensor<const __nv_bfloat16> tapped, int text_rows);

// Projects the packed latents and lays them after the already-encoded text. That joint sequence is
// what the blocks read, and nothing in them is causal, so the order is a layout choice the rotary
// table and the output slice both follow.
void pack(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
          nn::Tensor<const __nv_bfloat16> text, nn::Tensor<const __nv_bfloat16> latents,
          nn::Tensor<__nv_bfloat16> joint);

// The patch projection on its own, which is all a reference needs: it goes to the cache rather
// than into a sequence, so there is no text to lay it after.
void project_latents(nn::Ctx& c, const Config& cfg, const Weights& w,
                     nn::Tensor<const __nv_bfloat16> latents, nn::Tensor<__nv_bfloat16> out);

// Encodes the reference pictures into keys and values the sampling steps reuse, which is what an
// adapter trained with `kv_cache` expects: alone in the sequence, the references attend to each
// other and to nothing else, where carrying them in the joint sequence would also show them the
// prompt and the noisy image. They are clean, so this runs once, at a timestep of zero.
// `rope` is the reference rows' slice of the layout's rotary table, at `Layout::split()`.
void fill_ref_cache(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
                    const __nv_bfloat16* zero_emb, nn::Tensor<const __nv_bfloat16> refs,
                    const float2* rope, kv::Cache& cache);

// The weight a reference's keys carry over everything else the image attends to, as the attention
// kernel takes it: one natural-log value per key, and the row range it acts on -- the image's own
// rows, since a weight every row saw equally would renormalize away. Default-constructed means the
// references count for exactly what they were trained to.
struct Boost {
  const float* key_bias = nullptr;
  int row0 = 0, row1 = 0;
};

// Predicts the flow-matching velocity for the image tokens. `joint` is `[text, image]` already
// projected to the transformer's width; `out` takes the image rows only.
//
// References reach the blocks one of two ways, and `refs` picks between them. Filled, it holds
// what `fill_ref_cache` encoded and `joint` stops at `Layout::split()`. Empty, any references ride
// at the end of `joint` and modulate from `zero_emb`, which is then required and is otherwise
// refused.
void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, const __nv_bfloat16* zero_emb,
             nn::Tensor<const __nv_bfloat16> joint, const float2* rope, const kv::Cache& refs,
             const Boost& boost, nn::Tensor<__nv_bfloat16> out);

std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout);
std::size_t text_scratch_bytes(const Config& cfg, const Weights& w, int text_rows);
std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout,
                          bool cached_refs = false);
std::size_t ref_cache_bytes(const Config& cfg, const Layout& layout);
std::size_t ref_cache_scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout);

}
