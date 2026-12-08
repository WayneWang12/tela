#include "models/krea2/prompt_format.h"

#include "core/check.h"

#include <string>

namespace h3::krea2::prompt_format {

Built build(const text_encoder::Tokenizer& tok, std::string_view prompt, int max_rows) {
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

  // Qwen has no bos token, so an empty prompt would leave the encoder with nothing to read.
  text_encoder::append_text(built.tokens, tok, prompt.empty() ? std::string_view(" ") : prompt);

  // The reference truncates the prefix and prompt together, then appends the suffix, so a long
  // prompt loses its tail rather than its assistant turn.
  const std::size_t room = std::size_t(k_prefix_rows) + std::size_t(max_rows - k_suffix_rows);
  if (built.tokens.ids.size() > room) built.tokens.ids.resize(room);

  const std::size_t before_suffix = built.tokens.ids.size();
  text_encoder::append_text(built.tokens, tok, k_suffix);
  H3_CHECK(int(built.tokens.ids.size() - before_suffix) == k_suffix_rows,
           "krea2 prompt: the assistant suffix came to " +
               std::to_string(built.tokens.ids.size() - before_suffix) + " tokens, not " +
               std::to_string(k_suffix_rows));

  // Positions count real tokens only, which with the padding gone is just the row index.
  text_encoder::fill_positions(built.tokens, {}, 0, 0.f, 1);
  return built;
}

}
