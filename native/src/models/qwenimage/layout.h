#pragma once

#include "kernels/norm/norm.h"
#include "models/qwenimage/config.h"

#include <cstdint>
#include <span>
#include <vector>

namespace h3::qwenimage {

// A latent image's extent in tokens. A request lists its condition images first and the target last.
struct Extent {
  int frames = 1;
  int height = 0;
  int width = 0;

  constexpr int tokens() const noexcept { return frames * height * width; }
};

// Each vision-language image slot stands for a 2x2 group of latent tokens.
inline constexpr int k_tokens_per_slot = 4;

// How the joint text/image sequence is cut up. Every run attends to all rows before it; a text run
// is additionally causal inside itself, while an image block is bidirectional. The target image is
// the last run, and the only one that modulates from the sampled timestep.
struct Layout {
  int rows = 0;
  int prefix_rows = 0;
  std::vector<std::int32_t> bounds;      // runs + 1 entries, bounds.front() == 0, bounds.back() == rows
  std::vector<std::uint8_t> text_run;    // one flag per run
  std::vector<std::uint8_t> image_token; // one flag per joint row
  // Where each joint row's hidden state comes from: a non-negative value is that vision-language
  // text row, a negative one is `~value` into the latents, which the slots consume in order.
  std::vector<std::int32_t> source;
  std::vector<norm::Range> mod_ranges;   // prefix rows read modulation row 1 (t=0), target rows row 0

  int runs() const noexcept { return int(text_run.size()); }
  int target_rows() const noexcept { return rows - prefix_rows; }

  // `image_slot` carries one flag per vision-language position, including the zero slots appended
  // for the target image. Its set slots must account for every token in `images`.
  static Layout plan(std::span<const std::uint8_t> image_slot, std::span<const Extent> images);
};

// Interleaved (cos, sin) per rope channel pair per row: `head_dim / 2` pairs, the three axes
// tiling one head. Text rows advance a shared position on all axes; an image block freezes the
// frame axis and lays its tokens on a height/width grid centred on zero.
std::vector<float2> rope_table(const Config& cfg, const Layout& layout, std::span<const Extent> images);

}
