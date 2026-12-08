#include "core/check.h"
#include "models/qwenimage/kernels/latent.h"

namespace h3::qwenimage::latent {
namespace {

constexpr int k_threads = 256;

__global__ void narrow_kernel(const float* __restrict__ x, std::size_t count, __nv_bfloat16* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) out[i] = __float2bfloat16_rn(x[i]);
}

__global__ void widen_kernel(const __nv_bfloat16* __restrict__ x, std::size_t count, float* __restrict__ out) {
  const std::size_t i = std::size_t(blockIdx.x) * k_threads + threadIdx.x;
  if (i < count) out[i] = __bfloat162float(x[i]);
}

__global__ void to_rows_kernel(const float* __restrict__ planar, int channels, int pixels,
                               __nv_bfloat16* __restrict__ rows) {
  const int pixel = blockIdx.x;
  for (int c = threadIdx.x; c < channels; c += k_threads)
    rows[std::size_t(pixel) * channels + c] =
        __float2bfloat16_rn(planar[std::size_t(c) * pixels + pixel]);
}

__global__ void to_planar_kernel(const float* __restrict__ rows, int channels, int pixels,
                                 float* __restrict__ planar) {
  const int pixel = blockIdx.x;
  for (int c = threadIdx.x; c < channels; c += k_threads)
    planar[std::size_t(c) * pixels + pixel] = rows[std::size_t(pixel) * channels + c];
}

}

void narrow(const float* x, std::size_t count, __nv_bfloat16* out, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + k_threads - 1) / k_threads;
  narrow_kernel<<<unsigned(blocks), k_threads, 0, stream>>>(x, count, out);
  CUDA_CHECK(cudaGetLastError());
}

void widen(const __nv_bfloat16* x, std::size_t count, float* out, cudaStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + k_threads - 1) / k_threads;
  widen_kernel<<<unsigned(blocks), k_threads, 0, stream>>>(x, count, out);
  CUDA_CHECK(cudaGetLastError());
}

void to_rows(const float* planar, int channels, int pixels, __nv_bfloat16* rows, cudaStream_t stream) {
  if (channels <= 0 || pixels <= 0) return;
  to_rows_kernel<<<unsigned(pixels), k_threads, 0, stream>>>(planar, channels, pixels, rows);
  CUDA_CHECK(cudaGetLastError());
}

void to_planar(const float* rows, int channels, int pixels, float* planar, cudaStream_t stream) {
  if (channels <= 0 || pixels <= 0) return;
  to_planar_kernel<<<unsigned(pixels), k_threads, 0, stream>>>(rows, channels, pixels, planar);
  CUDA_CHECK(cudaGetLastError());
}

}
