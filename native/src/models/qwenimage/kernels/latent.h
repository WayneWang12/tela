#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::qwenimage::latent {

// The sampler keeps the latent in float so that fifty Euler steps do not grind it down, while the
// transformer reads bf16.
void narrow(const float* x, std::size_t count, __nv_bfloat16* out, cudaStream_t stream);

void widen(const __nv_bfloat16* x, std::size_t count, float* out, cudaStream_t stream);

// The autoencoder speaks in planes and the transformer in rows: one row per latent pixel, channels
// innermost, which is the flatten-and-transpose the reference calls packing.
void to_rows(const float* planar, int channels, int pixels, __nv_bfloat16* rows, cudaStream_t stream);

void to_planar(const float* rows, int channels, int pixels, float* planar, cudaStream_t stream);

}
