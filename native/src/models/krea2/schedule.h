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

}
