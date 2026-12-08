#include "models/common/schedule.h"

#include "core/check.h"

#include <cmath>

namespace h3::schedule {

double shift_mu(int tokens, const Shift& shift) {
  H3_CHECK(tokens > 0, "schedule: the image has no tokens");
  H3_CHECK(shift.max_tokens > shift.base_tokens, "schedule: the shift ramp has no width");
  const double slope = (shift.max - shift.base) / (shift.max_tokens - shift.base_tokens);
  return double(tokens) * slope + shift.base - slope * shift.base_tokens;
}

std::vector<float> flow_sigmas(int steps, double mu, double terminal) {
  H3_CHECK(steps > 0, "schedule: a render needs at least one step");
  // A single step leaves the ramp at sigma 1, and stretching that to a terminal divides by zero --
  // the reference scheduler returns NaN here rather than an image.
  H3_CHECK(terminal <= 0.0 || steps > 1, "schedule: a stretched schedule needs at least two steps");
  H3_CHECK(terminal < 1.0, "schedule: the terminal sigma must be below one");

  const double warp = std::exp(mu);
  std::vector<double> sigma(static_cast<std::size_t>(steps), 0.0);
  for (int i = 0; i < steps; ++i) {
    // The ramp is `linspace(1, 1/steps, steps)`, which for a single step is just 1.
    const double ramp =
        steps == 1 ? 1.0 : 1.0 + (1.0 / double(steps) - 1.0) * double(i) / double(steps - 1);
    sigma[std::size_t(i)] = warp / (warp + (1.0 / ramp - 1.0));
  }

  std::vector<float> out;
  out.reserve(std::size_t(steps) + 1);
  if (terminal > 0.0) {
    const double scale = (1.0 - sigma.back()) / (1.0 - terminal);
    for (double s : sigma) out.push_back(float(1.0 - (1.0 - s) / scale));
  } else {
    for (double s : sigma) out.push_back(float(s));
  }
  out.push_back(0.f);
  return out;
}

}
