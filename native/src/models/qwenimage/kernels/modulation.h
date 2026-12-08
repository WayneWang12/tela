#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace h3::qwenimage::modulation {

// Widens the modulation block `[2, 4 * hidden]` and the final norm's scale `[2, hidden]` into the
// float the norm kernels read, and squashes the two gate windows through `tanh` on the way. The
// projections themselves ride the model's bf16 linears; only this tail needs float.
void widen(const __nv_bfloat16* block, const __nv_bfloat16* out, int hidden, float* block_out,
           float* out_out, cudaStream_t stream);

}
