#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

namespace h3::rope {

// One rotary axis's inverse frequencies: `dim / 2` of them, the j-th being `theta^(-2j/dim)`. Kept
// in double because the angle a table entry stores is a position times one of these, and rounding
// the frequency first shows up as a visible phase error at the far end of a long sequence.
inline std::vector<double> axis_inv_freqs(int dim, float theta) {
  std::vector<double> inv(std::size_t(dim / 2));
  for (std::size_t j = 0; j < inv.size(); ++j)
    inv[j] = 1.0 / std::pow(double(theta), double(2 * j) / double(dim));
  return inv;
}

}
