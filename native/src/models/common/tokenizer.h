#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace h3::text_encoder {

class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& dir,
                     std::span<const std::pair<std::string_view, std::int32_t>> extra_added = {});
  std::vector<std::int32_t> encode(std::string_view text) const;
  std::optional<std::int32_t> find_special_id(std::string_view token) const;
  std::int32_t special_id(std::string_view token) const;

 private:
  std::unordered_map<std::string, std::int32_t> vocab_;
  std::unordered_map<std::string, int> ranks_;
  std::vector<std::pair<std::string, std::int32_t>> added_;
};

// Is this a directory tela can tokenize out of?
bool is_tokenizer_dir(const std::filesystem::path& dir);

// Where the bundled `qwen2-tokenizer` lives: next to the executable, under a model root's
// `text_encoders/`, or in the source tree. `given` short-circuits it and is checked rather than
// searched, so a wrong `--tokenizer` says so instead of silently falling back.
std::filesystem::path find_tokenizer_dir(const std::filesystem::path& given,
                                         const std::filesystem::path& models, bool has_explicit_models);

}
