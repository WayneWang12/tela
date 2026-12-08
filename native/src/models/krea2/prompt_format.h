#pragma once

#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <array>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::krea2::prompt_format {

// Krea 2 wraps the prompt in a chat template and drops the system turn from what the transformer
// reads. Unlike every other family here it pads in the *middle*: the reference tokenizes
// `[system | user | prompt]` to a fixed length and concatenates the assistant suffix after the
// padding, so the suffix sits downstream of a hole. tela leaves the padding out.
//
// That is the same arithmetic, not an approximation. The reference numbers positions by
// `cumsum(mask) - 1`, so a padded row consumes no rotary position; it is excluded as an attention
// key everywhere by the key-padding mask; and its own output lane is dropped at the transformer's
// output slice. The parity fixture asserts the two agree end to end.
inline constexpr std::string_view k_prefix =
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, "
    "text, spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n";
inline constexpr std::string_view k_suffix = "<|im_end|>\n<|im_start|>assistant\n";

// What those two come to once tokenized. The reference hardcodes both -- it slices the first
// `k_prefix_rows` states off and sizes its padded block around `k_suffix_rows` -- so a tokenizer
// that disagrees would quietly shift every text row the transformer reads.
inline constexpr int k_prefix_rows = 34;
inline constexpr int k_suffix_rows = 5;

// How many rows the transformer sees when the prompt fills the reference's padded block.
inline constexpr int k_max_rows = 512;

// The hidden states the text-fusion tower stacks, in the reference's own `hidden_states` numbering:
// 0 is the embedding output and `i` is the input to layer `i`. Twelve taps across a 36-layer
// Qwen3-VL-4B.
inline constexpr std::array<int, 12> k_tap_layers = {2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35};

// A reference picture's pixel size as the text encoder sees it, which is what decides its vision
// grid. The encoder reads a coarse copy -- the detail reaches the transformer through the
// autoencoder instead -- so this is a much smaller picture than the one that gets encoded.
struct Ref {
  int width = 0, height = 0;
};

// The coarse size the text encoder reads a reference at: aspect held, area capped, never upscaled.
Ref fit_vision(int width, int height);

struct Built {
  text_encoder::Tokens tokens;
  // Each reference picture's `[begin, end)` rows, which is what `TokenBatch::vision_spans` wants.
  std::vector<std::pair<int, int>> spans;
  // The system turn, which the encoder runs but the transformer never sees.
  int drop_rows = 0;

  int kept_rows() const noexcept { return int(tokens.ids.size()) - drop_rows; }
};

// `max_rows` is the reference's `max_sequence_length`. A prompt longer than fits is truncated the
// same way the reference's tokenizer truncates it, so the suffix still lands. Each reference picture
// contributes a `Picture N:` label and its vision block, ahead of the prompt, which is where the
// edit LoRAs were trained to find them.
Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs = {}, int max_rows = k_max_rows);

}
