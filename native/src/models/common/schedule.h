#pragma once

#include <string_view>
#include <vector>

namespace h3::schedule {

// How far a flow-matching sigma ramp is warped, as the reference's `calculate_shift` computes it: a
// line through `(base_tokens, base)` and `(max_tokens, max)`, read at the image's token count. A
// bigger image gets a bigger shift, which spends more of the schedule near sigma 1.
struct Shift {
  double base_tokens = 0.0;
  double max_tokens = 0.0;
  double base = 0.0;
  double max = 0.0;
};

double shift_mu(int tokens, const Shift& shift);

// `FlowMatchEulerDiscreteScheduler` with dynamic shifting: an even ramp from 1 down to `1 / steps`,
// warped by `exp(mu)`, then -- when `terminal` is positive -- stretched so the last step lands there
// rather than wherever the warp left it. Returns `steps + 1` sigmas, the last of them zero, so a
// step reads `sigma[i]` and `sigma[i + 1]`.
std::vector<float> flow_sigmas(int steps, double mu, double terminal);

// An explicit sigma ladder, which is how a distilled checkpoint ships its schedule: the numbers
// are a property of the distillation, not of the image, so no formula reproduces them. Takes the
// comma-separated list verbatim -- `1.0, 0.978453, ..., 0` -- so it can be pasted from whatever
// sampler node the checkpoint was published with. `steps + 1` values, strictly decreasing, the
// last of them zero, which is the same shape `flow_sigmas` returns.
std::vector<float> parse_knots(std::string_view key, std::string_view value);

}
