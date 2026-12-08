#include "models/krea2/layout.h"

#include "models/common/rope.h"

#include <cmath>
#include <stdexcept>
#include <string>

namespace h3::krea2 {
namespace {

[[noreturn]] void refuse(const std::string& what) {
  throw std::runtime_error("krea2: " + what);
}

}

Layout Layout::plan(int text_rows, Grid grid) {
  if (text_rows <= 0) refuse("the prompt encodes to no text rows");
  if (grid.height <= 0 || grid.width <= 0)
    refuse("the token grid must be positive, got " + std::to_string(grid.height) + " x " +
           std::to_string(grid.width));
  return {text_rows, grid};
}

std::vector<float2> rope_table(const Config& cfg, const Layout& layout) {
  const int pairs = cfg.head_dim / 2;
  if (pairs <= 0) refuse("rope_table needs a configured head_dim");
  if (layout.rows() <= 0) refuse("rope_table needs a non-empty layout");

  // Checked before anything is written: the axes decide how far into each row the fill reaches.
  int tiled = 0;
  for (int axis : cfg.rope_axes) {
    if (axis <= 0 || axis % 2 != 0) refuse("every rope axis must be positive and even");
    tiled += axis / 2;
  }
  if (tiled != pairs)
    refuse("the rope axes do not tile one head: " + std::to_string(2 * tiled) + " of " +
           std::to_string(cfg.head_dim) + " channels");

  const int rows = layout.rows();
  std::vector<float2> out(std::size_t(rows) * std::size_t(pairs));

  int base = 0;
  for (int axis = 0; axis < 3; ++axis) {
    const std::vector<double> inv = rope::axis_inv_freqs(cfg.rope_axes[std::size_t(axis)], cfg.rope_theta);
    for (int r = 0; r < rows; ++r) {
      // Text rows sit at the origin; the frame axis is flat because this family is single-frame, so
      // only an image row's height and width ever leave zero.
      const int image = r - layout.text_rows;
      int position = 0;
      if (image >= 0) {
        if (axis == 1) position = image / layout.grid.width;
        if (axis == 2) position = image % layout.grid.width;
      }

      float2* dst = out.data() + std::size_t(r) * std::size_t(pairs) + base;
      for (std::size_t j = 0; j < inv.size(); ++j) {
        const double angle = double(position) * inv[j];
        dst[j] = {float(std::cos(angle)), float(std::sin(angle))};
      }
    }
    base += int(inv.size());
  }
  if (base != pairs) refuse("the rope axes do not tile one head");
  return out;
}

}
