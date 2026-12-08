#include "check.h"
#include "models/krea2/options.h"

#include <string>
#include <string_view>
#include <vector>

namespace {

using check::require;
namespace engine = h3::engine;
namespace krea2 = h3::models::krea2;

// The shared parser claims what it knows and leaves the rest in `extra` as `key=value`; this is
// what a family's `resolve` actually sees.
krea2::Options resolve(std::vector<std::string> extra, engine::Options base = {}) {
  base.extra = std::move(extra);
  return krea2::resolve(base);
}

std::string refusal(std::vector<std::string> extra) {
  return check::error_of([&] { (void)resolve(std::move(extra)); });
}

void test_defaults_come_from_the_turbo_checkpoint() {
  const krea2::Options opts = resolve({});
  require(opts.steps == krea2::k_default_steps, "an unset --steps takes the distilled checkpoint's eight");
  require(opts.megapixels == krea2::k_default_megapixels, "an unset --size takes a megapixel");
  require(opts.cfg_scale == krea2::k_default_cfg, "an unset --cfg takes the reference's own scale");
  require(opts.text_encoder == krea2::k_text_bf16_file, "an unset --text-encoder takes the 4B encoder");
  require(opts.vae == krea2::k_vae_file, "an unset --vae takes Wan 2.1's autoencoder");
  require(opts.sampler_name == "euler", "the family samples with euler");
  require(opts.distilled, "the default checkpoint is the distilled one, so the shift is fixed");
  require(opts.extra.empty(), "resolve consumes the family's own options rather than passing them on");
}

void test_an_explicit_value_wins() {
  engine::Options base;
  base.steps = 28;
  base.megapixels = 2.25;
  base.cfg_scale = 4.f;
  base.has_explicit_cfg = true;
  base.text_encoder = "my_encoder.safetensors";
  base.has_explicit_text_encoder = true;
  const krea2::Options opts = resolve({"vae=/models/elsewhere.safetensors", "distilled=off"}, base);
  require(opts.steps == 28, "an explicit --steps is kept");
  require(opts.megapixels == 2.25, "an explicit --size is kept");
  require(opts.cfg_scale == 4.f, "an explicit --cfg is kept");
  require(opts.text_encoder == "my_encoder.safetensors", "an explicit --text-encoder is kept");
  require(opts.vae == "/models/elsewhere.safetensors", "--vae takes a path");
  require(!opts.distilled, "--distilled off switches the schedule to the base weights' shift");
}

// Every spelling the shared parser accepts elsewhere, so a flag does not mean one thing here and
// another there.
void test_the_boolean_spellings() {
  for (const char* yes : {"distilled=on", "distilled=true", "distilled=1"})
    require(resolve({yes}).distilled, std::string(yes) + " turns it on");
  for (const char* no : {"distilled=off", "distilled=false", "distilled=0"})
    require(!resolve({no}).distilled, std::string(no) + " turns it off");
}

void test_what_is_refused() {
  const std::string unknown = refusal({"knots=0.9,0.5"});
  require(unknown.find("knots") != std::string::npos,
          "an option this family does not read is refused by name, got \"" + unknown + "\"");
  const std::string bad_bool = refusal({"distilled=maybe"});
  require(bad_bool.find("on or off") != std::string::npos,
          "--distilled says what it wanted, got \"" + bad_bool + "\"");
  const std::string empty_vae = refusal({"vae="});
  require(empty_vae.find("vae") != std::string::npos,
          "an empty --vae is refused rather than silently clearing the default, got \"" + empty_vae + "\"");
}

}

int main() {
  return check::run("krea2_options", [] {
    test_defaults_come_from_the_turbo_checkpoint();
    test_an_explicit_value_wins();
    test_the_boolean_spellings();
    test_what_is_refused();
  });
}
