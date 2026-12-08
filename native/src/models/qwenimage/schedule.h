#pragma once

#include <vector>

namespace h3::qwenimage {

// `FlowMatchEulerDiscreteScheduler` as this checkpoint configures it: an even sigma ramp, shifted by
// how many tokens the target image covers, then stretched so the last step lands on the configured
// terminal. Returns `steps + 1` sigmas, the last of them zero.
std::vector<float> plan_sigmas(int steps, int target_tokens);

}
