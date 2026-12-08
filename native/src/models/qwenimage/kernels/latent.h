#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::qwenimage::latent {

// The autoencoder speaks in planes and the transformer in rows: one row per latent pixel, channels
// innermost, which is the flatten-and-transpose the reference calls packing.
void to_rows(const float* planar, int channels, int pixels, __nv_bfloat16* rows, cudaStream_t stream);

void to_planar(const float* rows, int channels, int pixels, float* planar, cudaStream_t stream);

}
