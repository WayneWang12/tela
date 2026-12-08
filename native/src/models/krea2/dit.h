#pragma once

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

// Predicts the flow-matching velocity for the image tokens. `joint` is `[text, image]` already
// projected to the transformer's width; `out` takes the image rows only.
// `zero_emb` is the timestep embedding at zero, which the reference span modulates from; it is
// required when the layout carries references and refused when it does not.
void forward(nn::Ctx& c, const Config& cfg, const Weights& w, const Layout& layout,
             const __nv_bfloat16* time_emb, const __nv_bfloat16* zero_emb,
             nn::Tensor<const __nv_bfloat16> joint, const float2* rope, nn::Tensor<__nv_bfloat16> out);

std::size_t pack_scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout);
std::size_t text_scratch_bytes(const Config& cfg, const Weights& w, int text_rows);
std::size_t scratch_bytes(const Config& cfg, const Weights& w, const Layout& layout);

}
