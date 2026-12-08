#include "check.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/common/stage.h"
#include "models/qwenimage/config.h"
#include "models/qwenimage/weights.h"

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace h3;
using check::require;
namespace fs = std::filesystem;

// The checkpoint fuses the two SwiGLU inputs into one `img_mlp.gate_up` plane, but every adapter is
// trained against them as the two linears they are. So two entries of the inventory share one
// tensor, and the inventory deliberately names neither of them after it.
//
// Which half is which was read off the upstream weights rather than guessed: the fused plane's
// first half is bit-identical to the diffusers checkpoint's `img_mlp.gate_layer.weight` and its
// second to `img_mlp.proj.weight`, and tela's SwiGLU runs the activation on the first half.
bool is_half(const std::string& key) {
  return key.ends_with("img_mlp.gate_layer") || key.ends_with("img_mlp.proj");
}

std::string fused_name(const std::string& key) {
  return key.substr(0, key.rfind("img_mlp.")) + "img_mlp.gate_up.weight";
}

// Every `.weight` an adapter could reach has to be claimed by exactly one entry of `linears()`, and
// claimed at the right shape. Walking the checkpoint rather than a hand-written list is what makes
// this catch a projection that was forgotten instead of one that was mistyped.
void test_inventory_covers_every_weight(const Safetensors& st) {
  const qwenimage::Config cfg = qwenimage::Config::load(st);
  const std::vector<lora::Linear> linears = qwenimage::linears(cfg);

  std::set<std::string> claimed;
  int halves = 0;
  for (const lora::Linear& lin : linears) {
    const bool half = is_half(lin.key);
    const std::string tensor = half ? fused_name(lin.key) : lin.key + ".weight";
    if (half) ++halves;
    else require(claimed.insert(tensor).second, "no whole linear is listed twice (" + tensor + ")");
    require(st.has(tensor), "the checkpoint has " + tensor + " for " + lin.key);

    const TensorView& v = st.at(tensor);
    require(v.shape.size() == 2, tensor + " is a plane");
    const std::int64_t rows = half ? v.shape[0] / 2 : v.shape[0];
    require(rows == lin.rows && v.shape[1] == lin.cols,
            lin.key + " is listed as " + std::to_string(lin.rows) + " x " + std::to_string(lin.cols) +
                ", the checkpoint holds " + std::to_string(rows) + " x " + std::to_string(v.shape[1]));
  }
  claimed.insert(fused_name("transformer_blocks.0.img_mlp."));
  require(halves == 2 * cfg.blocks, "both SwiGLU halves are listed for every block");

  // The fused planes are claimed by their halves, so put them in before looking for strays.
  for (int i = 0; i < cfg.blocks; ++i)
    claimed.insert("transformer_blocks." + std::to_string(i) + ".img_mlp.gate_up.weight");

  std::string missed;
  for (const std::string& name : st.names()) {
    if (!name.ends_with(".weight") || st.at(name).shape.size() != 2) continue;
    if (!claimed.contains(name)) missed += " " + name;
  }
  require(missed.empty(), "every 2-D weight is reachable by an adapter, missed:" + missed);
  std::printf("  %zu linears cover every 2-D weight of a %d-block checkpoint\n", linears.size(), cfg.blocks);
}

// The split itself, on a plane that is only an address: a half that pointed at the wrong offset
// would fold an adapter's delta onto the other half's channels, and the picture would still look
// like something.
void test_halves_split_where_the_checkpoint_fused() {
  constexpr int ffn = 7, cols = 5;
  auto* base = reinterpret_cast<std::byte*>(std::uintptr_t{4096});
  nn::Linear both{};
  both.w.codes = base;
  both.w.rows = 2 * ffn;
  both.w.cols = cols;
  both.format = linear::Format::bf16;

  const stage::Stacked split = stage::Staging::halves(both);
  require(split.both.w.codes == base && split.both.w.rows == 2 * ffn, "the whole plane is unchanged");
  require(split.first.w.codes == base && split.first.w.rows == ffn, "the gate is the leading rows");
  require(split.second.w.codes == base + std::size_t(ffn) * cols * sizeof(__nv_bfloat16) &&
              split.second.w.rows == ffn,
          "the half it multiplies starts where the gate ends");
  require(split.first.w.cols == cols && split.second.w.cols == cols, "neither half is reshaped");

  nn::Linear odd = both;
  odd.w.rows = 2 * ffn + 1;
  require(!check::error_of([&] { (void)stage::Staging::halves(odd); }).empty(),
          "a plane that cannot be halved is refused rather than rounded");
}

// A real adapter, to assert the naming against instead of trusting the rule. `lora::open` refuses a
// file outright when a tensor names no linear of the model rather than dropping it, so this passing
// means every target the adapter carries was placed -- including the two SwiGLU halves, which a
// checkpoint-shaped inventory would have missed entirely.
void test_a_real_adapter_binds(const Safetensors& st, const fs::path& adapter) {
  const qwenimage::Config cfg = qwenimage::Config::load(st);
  const std::vector<lora::Linear> linears = qwenimage::linears(cfg);

  const lora::File file{adapter, 0.85f, lora::Apply::fold};
  const lora::Stack stack = lora::open({&file, 1}, linears);

  int bound = 0, gates = 0;
  for (const lora::Linear& lin : linears) {
    if (lora::factor_bytes(stack, lora::Apply::fold, lin.key) == 0) continue;
    ++bound;
    if (is_half(lin.key)) ++gates;
  }
  std::printf("  %s: %d of %zu linears carry factors, %d of them SwiGLU halves\n",
              adapter.filename().string().c_str(), bound, linears.size(), gates);

  // A style adapter need not reach every linear, but one that reached none would mean the naming is
  // wrong in a way `open` happened not to refuse.
  require(bound > 0, "the adapter reaches something");
  require(gates == 2 * cfg.blocks,
          "both SwiGLU halves are reached in every block, got " + std::to_string(gates) + " of " +
              std::to_string(2 * cfg.blocks));
}

fs::path find_qwenimage_adapter() {
  const fs::path dir = check::data("qwenimage/loras");
  for (const fs::directory_entry& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() != ".safetensors") continue;
    try {
      const Safetensors file(entry.path());
      for (const std::string& name : file.names())
        if (name.find("img_mlp.gate_layer") != std::string::npos) return entry.path();
    } catch (const std::exception&) {
      continue;  // Not a readable safetensors file; these directories collect stray junk.
    }
  }
  throw check::Skip{"no Qwen-Image adapter in " + dir.string()};
}

}

int main() {
  return check::run("qwenimage_lora", [] {
    test_halves_split_where_the_checkpoint_fused();
    const Safetensors st(check::data("qwenimage/diffusion_models/qwen_image_2.1_bf16.safetensors"));
    test_inventory_covers_every_weight(st);
    test_a_real_adapter_binds(st, find_qwenimage_adapter());
  });
}
