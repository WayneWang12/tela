#include "models/qwenimage/schedule.h"

#include "core/check.h"

#include <cmath>

namespace h3::qwenimage {
namespace {

constexpr double k_base_seq = 256.0, k_max_seq = 8192.0;
constexpr double k_base_shift = 0.5, k_max_shift = 0.9;
constexpr double k_terminal = 0.02;

}

std::vector<float> plan_sigmas(int steps, int target_tokens) {
  // A single step leaves the ramp at sigma 1, and stretching that to the terminal divides by zero --
  // the reference scheduler returns NaN here rather than an image.
  H3_CHECK(steps > 1, "qwenimage schedule: a render needs at least two steps");
  H3_CHECK(target_tokens > 0, "qwenimage schedule: the target image has no tokens");

  const double slope = (k_max_shift - k_base_shift) / (k_max_seq - k_base_seq);
  const double mu = double(target_tokens) * slope + k_base_shift - slope * k_base_seq;
  const double shift = std::exp(mu);

  std::vector<double> sigma(static_cast<std::size_t>(steps), 0.0);
  for (int i = 0; i < steps; ++i) {
    // The ramp is `linspace(1, 1/steps, steps)`, which for a single step is just 1.
    const double ramp = steps == 1 ? 1.0 : 1.0 + (1.0 / double(steps) - 1.0) * double(i) / double(steps - 1);
    sigma[std::size_t(i)] = shift / (shift + (1.0 / ramp - 1.0));
  }
  // Stretch so the schedule ends on the terminal sigma rather than wherever the ramp landed.
  const double scale = (1.0 - sigma.back()) / (1.0 - k_terminal);

  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  for (double s : sigma) out.push_back(float(1.0 - (1.0 - s) / scale));
  out.push_back(0.f);
  return out;
}

}
