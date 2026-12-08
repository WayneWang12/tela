#include "models/qwenimage/options.h"

#include "models/common/schedule.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace h3::models::qwenimage {
namespace {

[[noreturn]] void fail(std::string_view key, std::string_view value, const std::string& wanted) {
  throw std::runtime_error("tela qwen-image: --" + std::string(key) + " " + std::string(value) +
                           " -- expected " + wanted);
}

// Whatever the shared parser did not claim lands in `extra` as `key=value`. Anything this family
// does not know is refused rather than dropped, so a misspelled flag is not silently ignored --
// and so the engine can tell, from the flags alone, that a request was not meant for this family.
void apply_extra(Options& opts, std::string_view pair) {
  const std::size_t eq = pair.find('=');
  const std::string_view key = pair.substr(0, eq);
  const std::string_view value = eq == std::string_view::npos ? std::string_view{} : pair.substr(eq + 1);
  if (key == "vae") {
    if (value.empty()) fail(key, value, "a path or a filename under <models>/vae/");
    opts.vae = value;
    return;
  }
  if (key == "knots") {
    opts.knots = schedule::parse_knots(key, value);
    // These families hand the ladder straight to the sampler as `sigma[0..steps]`, so a ladder
    // that stops above zero leaves the image part-way denoised rather than finished.
    if (opts.knots.back() != 0.f) fail(key, value, "a ladder that ends at zero");
    // The ladder says how many steps there are; a separate count could only disagree with it.
    opts.steps = int(opts.knots.size()) - 1;
    return;
  }
  throw std::runtime_error("tela qwen-image: --" + std::string(key) +
                           " is not an option this family reads");
}

}

Options resolve(const engine::Options& base) {
  // Copying the shared options over the family's own wipes what the constructor set, so every
  // default this family owns is restored here rather than left to the member initialiser.
  Options out;
  static_cast<engine::Options&>(out) = base;
  out.extra.clear();
  if (!base.has_explicit_sampler || base.sampler_name.empty()) out.sampler_name = "euler";
  if (!base.has_explicit_text_encoder || base.text_encoder.empty()) out.text_encoder = k_text_bf16_file;
  if (!base.has_explicit_cfg && base.cfg_scale <= 0.f) out.cfg_scale = k_default_cfg;
  if (base.megapixels <= 0.0) out.megapixels = k_default_megapixels;
  for (const std::string& pair : base.extra) apply_extra(out, pair);
  // An explicit ladder has already set the step count; otherwise fall back to the default.
  if (out.knots.empty() && base.steps <= 0) out.steps = k_default_steps;
  // This family edits through `--ref`, not through a canvas it partly renoises. Taking the flags
  // and ignoring them would read as a render that quietly did nothing.
  if (!out.canvas.empty()) throw std::runtime_error("tela qwenimage: --canvas is not read by this family; edit with --ref");
  if (!out.mask.empty()) throw std::runtime_error("tela qwenimage: --mask is not read by this family");
  if (out.denoise < 1.f - 1e-6f)
    throw std::runtime_error("tela qwenimage: --denoise needs a --canvas, which this family does not read");
  return out;
}

}
