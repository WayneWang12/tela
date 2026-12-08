#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::krea2 {

namespace modulation {

// Widens one block's modulation into the float the norm and gate kernels read: the timestep
// projection every block shares, plus this block's own learned table. Six parts of `hidden` --
// scale, shift and gate before attention, then the same three before the feed-forward.
void widen_block(const __nv_bfloat16* shared, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream);

// The final layer's two parts, scale and shift. They add to the timestep embedding itself rather
// than to the projection of it, which is the one asymmetry in this model's modulation.
void widen_final(const __nv_bfloat16* temb, const __nv_bfloat16* table, int hidden, float* out,
                 cudaStream_t stream);

}

namespace attn {

// The attention output gate: `x *= sigmoid(g)`, applied before the output projection.
void gate_sigmoid(__nv_bfloat16* x, const __nv_bfloat16* g, std::size_t count, cudaStream_t stream);

}

namespace bias {

// Row-broadcast bias add, in place.
void add(__nv_bfloat16* x, const __nv_bfloat16* bias, int rows, int cols, cudaStream_t stream);

}

namespace text {

// Collapses the tapped encoder layers: `out[token][c] = sum_l weight[l] * tapped[token][l][c]`.
// The reference does it as a `[layers -> 1]` linear over a transposed view; done directly here it
// needs no transpose, and the weight an adapter folded into is read exactly where it sits.
void project_layers(const __nv_bfloat16* tapped, const __nv_bfloat16* weight, int tokens, int layers,
                    int dim, __nv_bfloat16* out, cudaStream_t stream);

// Attention bounds for the layerwise stage: one segment per token, `layers` rows each, so every
// token mixes its own tapped layers and nothing else.
void layer_segments(int tokens, int layers, std::int32_t* out, cudaStream_t stream);

}

namespace latent {

// Flow matching's forward process. A latent at noise level `sigma` is the clean one and pure noise
// mixed in that proportion, so an edit that starts part-way down the ladder starts here. `state`
// holds the noise on the way in and the mixture on the way out.
void renoise(float* state, const float* clean, std::size_t count, float sigma, cudaStream_t stream);

// Where an inpainting mask lives relative to the packed tokens the sampler holds. A token folds a
// `patch`-square of autoencoder cells into its channels, so a mask on the autoencoder's own grid
// -- twice as fine as the token grid -- addresses what a repaint actually covers, and the user's
// feathering survives at the resolution they drew it.
struct Masked {
  const float* mask = nullptr; // [grid_h * patch][grid_w * patch], 1 repaints and 0 keeps
  int grid_w = 0;              // tokens across
  int patch = 0;
  int channels = 0;
};

// The forward process, held outside the mask. Inside it the sample is left to evolve; outside it
// the sample is pulled back onto where the original sits at this noise level, so the kept region
// never drifts. `noise` is the render's own, not a fresh draw, which is what makes the pull
// consistent from one step to the next.
void renoise_masked(float* state, const float* clean, const float* noise, const Masked& m,
                    std::size_t count, float sigma, cudaStream_t stream);

// Pins the kept region to the original in the prediction the step is about to take, which is what
// makes the last step land on the original exactly rather than on what the model imagined there.
// Applied to the velocity, since that is what the sampler steps along: the clean sample the model
// predicts is `state - sigma * velocity`, so holding that to `clean` outside the mask is the same
// as holding the velocity to `(state - clean) / sigma` there.
void hold_outside(float* velocity, const float* state, const float* clean, const Masked& m,
                  std::size_t count, float sigma, cudaStream_t stream);

}

namespace patch {

// Latent plane <-> transformer token. A token covers a `patch`-square of the latent grid and holds
// it channel-major: element `(c, i, j)` of the square sits at `c * patch^2 + i * patch + j`. The
// grid is in tokens, so the latent plane is `patch * height` by `patch * width`.
void fold(const float* latent, int channels, int patch, int height, int width, __nv_bfloat16* tokens,
          cudaStream_t stream);
void fold(const float* latent, int channels, int patch, int height, int width, float* tokens,
          cudaStream_t stream);
void unfold(const float* tokens, int channels, int patch, int height, int width, float* latent,
            cudaStream_t stream);

}

}
