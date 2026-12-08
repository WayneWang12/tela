#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace h3::qwenimage::vae::kernels {

// Every tensor here is NHWC with a single frame folded away, `stride` counting the channels one
// pixel occupies, which can exceed `channels` when a convolution wanted them padded to eight.

// `x / max(||x||, 1e-12) * sqrt(channels) * gamma`, the reference's channel-wise L2 normalisation,
// accumulated in float the way it promotes fp16 inputs. `silu` folds in the activation that
// follows it everywhere bar the attention block's own norm.
void rms_scale(const __half* x, int pixels, int channels, int in_stride, const __half* gamma, bool silu,
               int out_stride, __half* out, cudaStream_t stream);

// Wan's parameter-free residual shortcuts. For a still image the reference pads a zero frame onto
// the front before pooling (so half of a temporal group averages in nothing) and drops the leading
// frame after duplicating -- both change the result, so neither can be skipped.
void avg_down(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
              int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream);

void dup_up(const __half* x, int height, int width, int in_channels, int in_stride, int out_channels,
            int out_stride, int factor_s, int factor_t, __half* out, cudaStream_t stream);

// Nearest 2x, which is what the reference's `nearest-exact` comes to at an integer scale.
void upsample2x(const __half* x, int height, int width, int channels, int in_stride, int out_stride,
                __half* out, cudaStream_t stream);

// `out = x + residual`, for the shortcut sums the convolution could not fold in itself.
void add(const __half* residual, int pixels, int channels, int residual_stride, int out_stride, __half* out,
         cudaStream_t stream);

// Row-wise softmax over `cols` scores already scaled, in place.
void softmax(float* scores, int rows, int cols, cudaStream_t stream);

// float to fp16, for handing softmaxed scores back to a half-precision matmul.
void narrow(const float* x, std::size_t count, __half* out, cudaStream_t stream);

// RGB bytes to the model's [-1, 1] with an opaque alpha, and back. The reference clamps on the way
// out; the fourth channel it produces is that alpha, which an opaque render discards.
void pack_image(const std::uint8_t* rgb, int pixels, int channels, int stride, __half* out,
                cudaStream_t stream);

void unpack_image(const __half* x, int pixels, int stride, std::uint8_t* rgb, cudaStream_t stream);

// The encoder emits mean and log-variance interleaved per pixel; conditioning takes the mean and
// normalises it by the published per-channel statistics. `latent` is planar [z][h][w] float.
void latent_out(const __half* moments, int pixels, int z_dim, int stride, const float* mean, const float* inv_std,
                float* latent, cudaStream_t stream);

void latent_in(const float* latent, int pixels, int z_dim, const float* mean, const float* std, int stride,
               __half* out, cudaStream_t stream);

}
