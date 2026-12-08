#pragma once

#include "models/krea2/config.h"

#include <cuda_runtime.h>

#include <vector>

namespace h3::krea2 {

// The latent image's extent in transformer tokens: one token per `patch_size`-square patch of the
// autoencoder's latent grid, so a `H x W` pixel image at an 8x autoencoder is `H/16 x W/16` here.
struct Grid {
  int height = 0;
  int width = 0;

  constexpr int tokens() const noexcept { return height * width; }
};

// How the joint sequence is cut up: the text rows first, then the image rows, attending both ways
// across the whole thing. Nothing here is causal, which is why this family cannot carry a prefix
// KV cache across sampling steps the way Qwen-Image's block-causal mask lets it.
//
// The reference additionally takes a key-padding mask, because it pads a batch of prompts to one
// length. tela encodes a single prompt, so it keeps no padding and needs no mask: a padded row is
// excluded as a key everywhere and its own lane is dropped at the output slice, so leaving those
// rows out entirely is the same arithmetic. `scripts/krea2_parity_fixture.py` pins that down by
// dumping both runs from the reference and asserting they agree.
struct Layout {
  int text_rows = 0;
  Grid grid{};

  constexpr int rows() const noexcept { return text_rows + grid.tokens(); }

  static Layout plan(int text_rows, Grid grid);
};

// Interleaved (cos, sin) per rope channel pair per joint row: `head_dim / 2` pairs, the three axes
// tiling one head in order. Text rows sit at the origin on all three axes, so their rotation is the
// identity; image rows carry `(0, h, w)` off the token grid.
std::vector<float2> rope_table(const Config& cfg, const Layout& layout);

}
