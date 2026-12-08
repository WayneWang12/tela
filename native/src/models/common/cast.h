#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>

namespace h3::cast {

// A sampler keeps its latent in float so that dozens of Euler steps do not grind it down, while
// every transformer reads bf16. These two moves sit between them, and nothing about either depends
// on what the values mean.
void narrow(const float* x, std::size_t count, __nv_bfloat16* out, cudaStream_t stream);

void widen(const __nv_bfloat16* x, std::size_t count, float* out, cudaStream_t stream);

}
