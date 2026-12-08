#pragma once

#include <cuda_runtime.h>

#include <cstddef>

namespace h3::model {

inline float shift_sigma(float sigma, float from, float to) noexcept {
  const float base = sigma / (from + sigma * (1.f - from));
  return to * base / (1.f + (to - 1.f) * base);
}

namespace steps {

void mask_input(const float* x, const float* noise, const float* clean, const float* mask, float* x_in,
                std::size_t video_floats, std::size_t floats, float aug, float audio_factor, cudaStream_t stream,
                float diff_threshold = -1.f);
void mask_output(const float* clean, const float* mask, float* denoised, std::size_t floats, cudaStream_t stream,
                 float diff_threshold = -1.f, std::size_t video_floats = 0);
void lcm(const float* denoised, const float* step_noise, float* x, std::size_t floats, float sigma_next,
         cudaStream_t stream);
void euler(const float* denoised, float* x, std::size_t floats, float sigma, float sigma_next, cudaStream_t stream);

// `x += dt * velocity`, the flow-matching Euler step for a model that predicts the velocity rather
// than the clean sample. At the last step `dt == -sigma`, which lands exactly on the clean sample,
// so the schedule needs no special case for it.
void advance(float* x, const float* velocity, std::size_t floats, float dt, cudaStream_t stream);
void cfg_combine(float* cond_in_out, const float* uncond, float cfg_scale, std::size_t floats, cudaStream_t stream);

}

}
