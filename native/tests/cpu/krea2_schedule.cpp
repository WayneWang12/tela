#include "check.h"
#include "core/safetensors.h"
#include "models/krea2/schedule.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;

// The reference keeps its sigmas in float32, so agreement is to float rounding and no further.
constexpr float k_tolerance = 2e-6f;

template <class T>
std::vector<T> read_raw(const Safetensors& st, const std::string& name) {
  const TensorView& v = st.at(name);
  std::vector<T> out(v.bytes / sizeof(T));
  std::memcpy(out.data(), v.data, v.bytes);
  return out;
}

void test_matches_reference(const std::filesystem::path& fixture) {
  const Safetensors st(fixture);
  const std::vector<std::int32_t> cases = read_raw<std::int32_t>(st, "cases");
  require(cases.size() % 3 == 0 && !cases.empty(), "the fixture lists (steps, tokens, distilled) triples");

  for (std::size_t c = 0; c + 2 < cases.size(); c += 3) {
    const int steps = cases[c], tokens = cases[c + 1], distilled = cases[c + 2];
    const std::string name = "sigmas." + std::to_string(steps) + "." + std::to_string(tokens) + "." +
                             std::to_string(distilled);
    const std::vector<float> want = read_raw<float>(st, name);
    const std::vector<float> got = krea2::plan_sigmas(steps, tokens, distilled != 0);

    require(got.size() == want.size(), name + ": " + std::to_string(got.size()) +
                                           " sigmas, the reference has " + std::to_string(want.size()));
    float worst = 0.f;
    std::size_t at = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
      require(std::isfinite(got[i]), name + ": sigma " + std::to_string(i) + " is not a finite number");
      const float off = std::fabs(got[i] - want[i]);
      if (off > worst) worst = off, at = i;
    }
    std::printf("  steps=%3d tokens=%6d distilled=%d sigma[0]=%.6f sigma[%zu]=%.6f worst=%.3e\n", steps,
                tokens, distilled, got[0], got.size() - 2, got[got.size() - 2], double(worst));
    require(worst <= k_tolerance, name + ": sigma " + std::to_string(at) + " is " + std::to_string(got[at]) +
                                      ", the reference has " + std::to_string(want[at]));
    require(got.back() == 0.f, name + ": the schedule has to end on zero");
  }
}

// The turbo checkpoint carries one shift for every resolution, which is the whole point of the flag:
// a render that passes it the wrong way gets a schedule meant for 28 steps.
void test_distilled_ignores_resolution() {
  const std::vector<float> small = krea2::plan_sigmas(8, 1024, true);
  const std::vector<float> large = krea2::plan_sigmas(8, 65536, true);
  require(small == large, "the distilled schedule does not move with the image size");

  const std::vector<float> base_small = krea2::plan_sigmas(8, 1024, false);
  const std::vector<float> base_large = krea2::plan_sigmas(8, 65536, false);
  require(base_small != base_large, "the base schedule does move with the image size");
  // The first sigma is 1 on every schedule; the shift shows up in how fast the ramp falls away
  // from it, so the comparison has to be on an interior step.
  require(base_small[1] < small[1], "a smaller shift drops the schedule faster");
}

}

int main() {
  return check::run("krea2_schedule", [] {
    test_matches_reference(check::data("krea2/parity/krea2_schedule_fixture.safetensors"));
    test_distilled_ignores_resolution();
  });
}
