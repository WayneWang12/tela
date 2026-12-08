#include "models/qwenimage/kernels/modulation.h"

#include "core/check.h"
#include "models/qwenimage/config.h"

namespace h3::qwenimage::modulation {
namespace {

constexpr int k_threads = 256;

// Parts 1 and 3 of every row are the attention and mlp gates, which the reference squashes.
__device__ constexpr bool is_gate(int part) { return part == 1 || part == 3; }

__global__ void widen_kernel(const __nv_bfloat16* __restrict__ block,
                             const __nv_bfloat16* __restrict__ out, int hidden,
                             float* __restrict__ block_out, float* __restrict__ out_out) {
  const int i = int(blockIdx.x) * k_threads + int(threadIdx.x);
  const int row_width = k_mod_parts * hidden;
  if (i < 2 * row_width) {
    const float v = __bfloat162float(block[i]);
    block_out[i] = is_gate((i % row_width) / hidden) ? tanhf(v) : v;
  }
  if (i < 2 * hidden) out_out[i] = __bfloat162float(out[i]);
}

}

void widen(const __nv_bfloat16* block, const __nv_bfloat16* out, int hidden, float* block_out,
           float* out_out, cudaStream_t stream) {
  const int total = 2 * k_mod_parts * hidden;
  widen_kernel<<<(total + k_threads - 1) / k_threads, k_threads, 0, stream>>>(block, out, hidden,
                                                                             block_out, out_out);
  CUDA_CHECK(cudaGetLastError());
}

}
