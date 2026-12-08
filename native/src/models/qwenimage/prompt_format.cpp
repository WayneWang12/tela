#include "models/qwenimage/prompt_format.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace h3::qwenimage::prompt_format {
namespace {

// The latent grid is 16 pixels wide and the transformer groups latents in pairs on each axis, so
// every side the pipeline accepts is a multiple of this.
constexpr int k_multiple = 32;

std::string user_prefix() {
  return "<|im_start|>system\n" + std::string(k_system) + "<|im_end|>\n";
}

}

Size fit(int output_side, int width, int height) {
  H3_CHECK(output_side > 0 && width > 0 && height > 0,
           "qwenimage prompt: a fit needs a positive output side and image size");
  const double ratio = double(width) / double(height);
  const double area = double(output_side) * double(output_side);
  const double w = std::sqrt(area * ratio);
  const auto snap = [](double value) {
    return std::max(k_multiple, int(std::nearbyint(value / k_multiple)) * k_multiple);
  };
  return {snap(w), snap(w / ratio)};
}

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs) {
  Built built{};

  // The system turn is tokenized as part of the same string the reference hands the processor, and
  // `<|im_end|>` is a special token, so splitting here cannot move a merge across the seam.
  text_encoder::append_text(built.tokens, tok, user_prefix());
  built.drop_rows = int(built.tokens.ids.size());

  text_encoder::append_text(built.tokens, tok, "<|im_start|>user\n");
  for (std::size_t i = 0; i < refs.size(); ++i) {
    // `<imageN>` is ordinary text, not a special token, and every label past the first is preceded
    // by a space.
    const std::string label = (i == 0 ? "" : " ") + ("<image" + std::to_string(i + 1) + ">");
    text_encoder::append_text(built.tokens, tok, label);
    H3_CHECK(refs[i].width > 0 && refs[i].height > 0, "qwenimage prompt: a condition image needs a size");
    text_encoder::append_vision(built.tokens, tok, refs[i].height, refs[i].width, cfg.patch_size,
                                cfg.spatial_merge, built.spans);
  }
  // Qwen has no bos token, so an empty prompt would leave the encoder with nothing to read.
  text_encoder::append_text(built.tokens, tok, prompt.empty() ? std::string_view(" ") : prompt);
  text_encoder::append_text(built.tokens, tok, "<|im_end|>\n<|im_start|>assistant\n");

  // `fill_positions` reads the spans as `(begin, count)`, the way `append_vision` wrote them, so the
  // conversion to the half-open pair `TokenBatch` wants waits until after it.
  text_encoder::fill_positions(built.tokens, built.spans, 0, 0.f, cfg.spatial_merge);
  for (auto& span : built.spans) span.second += span.first;

  built.img_mask.assign(std::size_t(built.kept_rows()), 0);
  for (std::int32_t row : built.tokens.vision) {
    H3_CHECK(row >= built.drop_rows, "qwenimage prompt: a condition image landed in the dropped system turn");
    built.img_mask[std::size_t(row - built.drop_rows)] = 1;
  }
  return built;
}

}
