#include "models/krea2/schedule.h"

#include "models/common/schedule.h"

namespace h3::krea2 {
namespace {

constexpr schedule::Shift k_shift{.base_tokens = 256.0, .max_tokens = 6400.0, .base = 0.5, .max = 1.15};
// The turbo checkpoint's one fixed shift, which happens to be the top of the ramp above.
constexpr double k_distilled_mu = 1.15;

}

std::vector<float> plan_sigmas(int steps, int image_tokens, bool distilled) {
  const double mu = distilled ? k_distilled_mu : schedule::shift_mu(image_tokens, k_shift);
  return schedule::flow_sigmas(steps, mu, /*terminal=*/0.0);
}

}
