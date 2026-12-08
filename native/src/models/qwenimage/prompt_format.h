#pragma once

#include "models/common/tokenizer.h"
#include "models/qwen3vl/qwen3vl.h"
#include "models/qwen3vl/qwen3vl_tokens.h"

#include <cstdint>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace h3::qwenimage::prompt_format {

// Qwen-Image 2.1 hands its text encoder a raw chat-template string rather than going through the
// processor's `apply_chat_template`: the two tokenize differently and the checkpoint expects this
// one. Each condition image contributes a literal `<imageN>` label followed by its vision block.
inline constexpr std::string_view k_system = "Comprehend and analyze the provided prompt.";

// A condition image's pixel size after `fit`, which is what decides its vision grid.
struct Ref {
  int width = 0, height = 0;
};

struct Size {
  int width = 0, height = 0;
};

// The pipeline's own resize: hold the aspect ratio, match the output's area, land on a multiple of
// 32. One resize feeds both the text encoder and the VAE.
Size fit(int output_side, int width, int height);

struct Built {
  text_encoder::Tokens tokens;
  // Each condition image's `[begin, end)` rows, which is what `TokenBatch::vision_spans` wants --
  // `append_vision` reports `(begin, count)` instead.
  std::vector<std::pair<int, int>> spans;
  // One byte per row the transformer sees, set where a condition image's token sits. The target
  // image's own slots are appended later, once its latent size is known.
  std::vector<std::uint8_t> img_mask;
  // Leading system rows the transformer never sees, dropped from the encoder's hidden states.
  int drop_rows = 0;

  int kept_rows() const noexcept { return int(tokens.ids.size()) - drop_rows; }
};

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs);

}
