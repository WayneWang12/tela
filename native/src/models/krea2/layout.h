#pragma once

#include "models/krea2/config.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace h3::krea2 {

// The latent image's extent in transformer tokens: one token per `patch_size`-square patch of the
// autoencoder's latent grid, so a `H x W` pixel image at an 8x autoencoder is `H/16 x W/16` here.
// Where a reference's tokens sit on the height and width axes of the rotation, which is how the
// model is told whether to keep the reference where it is or to put it somewhere new. The target
// is always `aligned`, trivially, since it is what the others are aligned against.
enum class Place : std::uint8_t {
  // Token for token on the target's own grid, which is what the adapters were trained on: the model
  // is being asked to keep what is there where it is, as a skeleton or an empty scene wants.
  aligned,
  // To the right of the target and of any earlier `beside`, overlapping nothing. Sharing no
  // position with the target leaves the model free to re-pose what it reads, which is what a
  // dressed-character sheet wants.
  beside,
  // Every token at the target's centre, so the reference's own layout says nothing and only its
  // content decides what it is worth. Experimental upstream, and kept so here.
  bag,
};

struct Grid {
  int height = 0;
  int width = 0;
  Place place = Place::aligned;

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
  // Reference pictures ride at the end of the image span, each with its own token grid. They are
  // clean rather than noisy, so the sampler never reads their lanes back; what they contribute is
  // attention keys. The frame axis of the rotation is what keeps them apart from the target: the
  // target sits at 0 and reference `i` at `i + 1`, which is how the trained adapter tells them
  // apart when their height and width grids overlap -- and `Grid::place` decides whether they do.
  std::vector<Grid> refs;

  constexpr int ref_rows() const noexcept {
    int n = 0;
    for (const Grid& g : refs) n += g.tokens();
    return n;
  }
  // Where the reference span starts, counted from the front of the joint sequence. Everything
  // before it carries the step's own timestep; everything from here on is conditioned at zero.
  constexpr int split() const noexcept { return text_rows + grid.tokens(); }
  constexpr int rows() const noexcept { return split() + ref_rows(); }

  static Layout plan(int text_rows, Grid grid, std::vector<Grid> refs = {});

  // One natural-log weight per key the attention walks, built from the two a render carries: the
  // last reference is the subject and any earlier one the scene, which is the convention the edit
  // adapters were trained under. `cached` says where the references sit -- ahead of the sequence as
  // a prefix, or at the end of it -- because that is the order the kernel indexes the weights in.
  // Empty when there is nothing to weight, which the caller takes as "no bias at all".
  std::vector<float> boost_weights(float subject, float scene, bool cached) const;
};

// Interleaved (cos, sin) per rope channel pair per joint row: `head_dim / 2` pairs, the three axes
// tiling one head in order. Text rows sit at the origin on all three axes, so their rotation is the
// identity; a target image row carries `(0, h, w)` off its token grid and a row of reference `i`
// carries `(i + 1, h, w)` off its own.
std::vector<float2> rope_table(const Config& cfg, const Layout& layout);

}
