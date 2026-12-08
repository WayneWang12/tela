#include "models/krea2/prompt_format.h"

#include "core/check.h"

#include <algorithm>
#include <cmath>
#include <string>

namespace h3::krea2::prompt_format {
namespace {

// What the Qwen3-VL tower reads a reference at. The autoencoder carries the detail, so the encoder
// gets a thumbnail; the trained adapters saw this cap, which is why it is a cap and not a target.
constexpr int k_vision_pixels = 384 * 384;
// A vision grid is counted in merged patches, so both sides land on this.
constexpr int k_vision_multiple = 16;

}

Ref fit_vision(int width, int height) {
  H3_CHECK(width > 0 && height > 0, "krea2 prompt: a reference picture needs a positive size");
  // Never upscaled: a reference smaller than the cap is read at its own size.
  const double scale = std::min(1.0, std::sqrt(double(k_vision_pixels) / (double(width) * double(height))));
  const auto snap = [](double value) {
    return std::max(k_vision_multiple,
                    int(std::nearbyint(value / k_vision_multiple)) * k_vision_multiple);
  };
  return {snap(double(width) * scale), snap(double(height) * scale)};
}

Built build(const text_encoder::Tokenizer& tok, const text_encoder::Config& cfg, std::string_view prompt,
            std::span<const Ref> refs, int max_rows) {
  H3_CHECK(max_rows > k_suffix_rows,
           "krea2 prompt: " + std::to_string(max_rows) + " rows leaves no room for the assistant turn");

  Built built{};
  // The prefix goes in as one string, the way the reference tokenizes it, so no merge can straddle
  // the seam between the system text and the user turn that follows it.
  text_encoder::append_text(built.tokens, tok, k_prefix);
  built.drop_rows = int(built.tokens.ids.size());
  H3_CHECK(built.drop_rows == k_prefix_rows,
           "krea2 prompt: the system prefix came to " + std::to_string(built.drop_rows) +
               " tokens, not the " + std::to_string(k_prefix_rows) + " the reference slices off");

  // Each reference contributes its label and its vision block, ahead of the prompt -- which is
  // where the edit LoRAs were trained to find them.
  for (std::size_t i = 0; i < refs.size(); ++i) {
    text_encoder::append_text(built.tokens, tok, "Picture " + std::to_string(i + 1) + ": ");
    H3_CHECK(refs[i].width > 0 && refs[i].height > 0,
             "krea2 prompt: reference " + std::to_string(i + 1) + " needs a size");
    text_encoder::append_vision(built.tokens, tok, refs[i].height, refs[i].width, cfg.patch_size,
                                cfg.spatial_merge, built.spans);
  }
  // Truncating has to leave the vision blocks whole: half a block is not a smaller picture, it is a
  // corrupt one. So the room is measured after them, and a reference set that fills it is refused.
  const std::size_t fixed = built.tokens.ids.size();
  const std::size_t room = std::size_t(k_prefix_rows) + std::size_t(max_rows - k_suffix_rows);
  H3_CHECK(fixed < room, "krea2 prompt: " + std::to_string(refs.size()) +
                             " reference pictures come to " + std::to_string(fixed - std::size_t(k_prefix_rows)) +
                             " rows, which fills the " + std::to_string(max_rows) +
                             " the text encoder reads");

  // Qwen has no bos token, so an empty prompt would leave the encoder with nothing to read.
  text_encoder::append_text(built.tokens, tok, prompt.empty() ? std::string_view(" ") : prompt);

  // The reference truncates the prefix and prompt together, then appends the suffix, so a long
  // prompt loses its tail rather than its assistant turn.
  if (built.tokens.ids.size() > room) built.tokens.ids.resize(room);

  const std::size_t before_suffix = built.tokens.ids.size();
  text_encoder::append_text(built.tokens, tok, k_suffix);
  H3_CHECK(int(built.tokens.ids.size() - before_suffix) == k_suffix_rows,
           "krea2 prompt: the assistant suffix came to " +
               std::to_string(built.tokens.ids.size() - before_suffix) + " tokens, not " +
               std::to_string(k_suffix_rows));

  // Positions count real tokens only, which with the padding gone is just the row index -- except
  // inside a vision block, where the spans give the grid its own two-dimensional count.
  text_encoder::fill_positions(built.tokens, built.spans, 0, 0.f, cfg.spatial_merge);
  for (auto& span : built.spans) span.second += span.first;
  return built;
}

}
