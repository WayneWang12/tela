#pragma once

#include <vector>

namespace h3::krea2 {

// `FlowMatchEulerDiscreteScheduler` as the Krea 2 pipeline configures it: a resolution-aware
// exponential time shift and no terminal stretch. Returns `steps + 1` sigmas, the last of them
// zero; a step reads `sigma[i]` and `sigma[i + 1]`, and `sigma[i]` is also the flow time the
// transformer is conditioned on.
//
// `distilled` is the few-step turbo checkpoint, which was trained against one fixed shift and
// ignores the resolution. Getting this backwards is not a subtle error: eight steps on the base
// schedule leaves the image half-denoised.
std::vector<float> plan_sigmas(int steps, int image_tokens, bool distilled);

// The ladder an edit walks. Starting from a canvas instead of from noise means walking only the
// bottom of the ladder, and there are two honest ways to get there.
//
// When this family plans the ladder, it plans `steps / denoise` of them and keeps the last `steps`
// -- the user gets the step count they asked for, taken at the stride the full ladder would have
// had, which is what ComfyUI does. Shortening the ladder instead would denoise the same distance
// in coarser jumps.
//
// A ladder handed over by `--knots` is the checkpoint's own and cannot be re-planned, so that one
// is entered part-way down: at its first sigma at or below `denoise`. The step count then follows
// from the ladder rather than from `--steps`.
std::vector<float> plan_edit_sigmas(const std::vector<float>& knots, int steps, int image_tokens,
                                    bool distilled, float denoise);

}
