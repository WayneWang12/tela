#include "models/krea2/weights.h"

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "models/common/stage.h"

#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace h3::krea2 {
namespace {

std::string block_key(int index, std::string_view leaf) {
  return "blocks." + std::to_string(index) + "." + std::string(leaf);
}

std::string text_key(const char* which, int index, std::string_view leaf) {
  return "txtfusion." + std::string(which) + "." + std::to_string(index) + "." + std::string(leaf);
}

// One linear of this family: where it lives in the checkpoint, how big it is, and whether its rows
// were reordered for the rotating attention kernel.
struct LinearRef {
  std::string key;
  int rows = 0;
  int cols = 0;
  int rope_head_dim = 0;
  nn::Linear* at = nullptr;
};

// The single account of which linears this family has. `w` may be null, which yields the
// descriptions without touching any weights -- that is how `linears()` answers before a load, and
// loading, LoRA folding and the adapter key list all walk this one list instead of three.
template <class Fn>
void each_linear(const Config& cfg, Weights* w, Fn&& fn) {
  const int hidden = cfg.hidden, text = cfg.text_dim;
  auto one = [&](std::string key, int rows, int cols, int rope_head_dim, Biased* biased,
                 nn::Linear* plain) {
    fn(LinearRef{std::move(key), rows, cols, rope_head_dim,
                 w == nullptr ? nullptr : (biased != nullptr ? &biased->w : plain)});
  };

  one("first", hidden, cfg.patch_elems(), 0, w ? &w->first : nullptr, nullptr);
  one("tmlp.0", hidden, k_timestep_dim, 0, w ? &w->time_1 : nullptr, nullptr);
  one("tmlp.2", hidden, hidden, 0, w ? &w->time_2 : nullptr, nullptr);
  one("tproj.1", cfg.mod_rows(), hidden, 0, w ? &w->time_mod : nullptr, nullptr);
  one("txtfusion.projector", 1, cfg.text_layers, 0, nullptr, w ? &w->projector : nullptr);
  one("txtmlp.1", hidden, text, 0, w ? &w->txt_1 : nullptr, nullptr);
  one("txtmlp.3", hidden, hidden, 0, w ? &w->txt_2 : nullptr, nullptr);
  one("last.linear", cfg.patch_elems(), hidden, 0, w ? &w->last : nullptr, nullptr);

  // The image blocks rotate, so their q and k carry the head-split row order; the text tower's
  // blocks take no rotary embedding at all and keep the checkpoint's own order.
  auto attn_and_mlp = [&](const std::string& prefix, Attn* attn, Swiglu* mlp, int q_dim, int kv_dim,
                          int width, int ffn, int rope_head_dim) {
    one(prefix + "attn.wq", q_dim, width, rope_head_dim, nullptr, attn ? &attn->wq : nullptr);
    one(prefix + "attn.wk", kv_dim, width, rope_head_dim, nullptr, attn ? &attn->wk : nullptr);
    one(prefix + "attn.wv", kv_dim, width, 0, nullptr, attn ? &attn->wv : nullptr);
    one(prefix + "attn.gate", width, width, 0, nullptr, attn ? &attn->gate : nullptr);
    one(prefix + "attn.wo", width, width, 0, nullptr, attn ? &attn->wo : nullptr);
    one(prefix + "mlp.gate", ffn, width, 0, nullptr, mlp ? &mlp->gate : nullptr);
    one(prefix + "mlp.up", ffn, width, 0, nullptr, mlp ? &mlp->up : nullptr);
    one(prefix + "mlp.down", width, ffn, 0, nullptr, mlp ? &mlp->down : nullptr);
  };

  for (int i = 0; i < cfg.blocks; ++i)
    attn_and_mlp(block_key(i, ""), w ? &w->blocks[std::size_t(i)].attn : nullptr,
                 w ? &w->blocks[std::size_t(i)].mlp : nullptr, cfg.q_dim(), cfg.kv_dim(), hidden,
                 cfg.ffn, cfg.head_dim);

  const std::pair<const char*, std::vector<TextBlock>*> towers[] = {
      {"layerwise_blocks", w ? &w->layerwise : nullptr}, {"refiner_blocks", w ? &w->refiner : nullptr}};
  const int tower_counts[] = {cfg.layerwise_blocks, cfg.refiner_blocks};
  for (int t = 0; t < 2; ++t) {
    const auto& [which, tower] = towers[t];
    for (int i = 0; i < tower_counts[t]; ++i)
      attn_and_mlp(text_key(which, i, ""), tower ? &(*tower)[std::size_t(i)].attn : nullptr,
                   tower ? &(*tower)[std::size_t(i)].mlp : nullptr, cfg.text_q_dim(), cfg.text_kv_dim(),
                   text, cfg.text_ffn, 0);
  }
}

// The q/k norms are zero-centered like every other norm here; the rotating blocks additionally need
// them in the same head-split order as the projections they scale.
void load_qk_norms(stage::Staging& s, const std::string& prefix, Attn& attn, int head_dim, bool rotary) {
  attn.q_norm = rotary ? s.zero_centered_paired(prefix + "attn.qknorm.qnorm.scale", head_dim)
                       : s.zero_centered(prefix + "attn.qknorm.qnorm.scale", head_dim);
  attn.k_norm = rotary ? s.zero_centered_paired(prefix + "attn.qknorm.knorm.scale", head_dim)
                       : s.zero_centered(prefix + "attn.qknorm.knorm.scale", head_dim);
}

void load_text_block(stage::Staging& s, const Config& cfg, const char* which, int index,
                     TextBlock& block) {
  const std::string prefix = text_key(which, index, "");
  load_qk_norms(s, prefix, block.attn, cfg.text_head_dim, false);
  block.prenorm = s.zero_centered(prefix + "prenorm.scale", cfg.text_dim);
  block.postnorm = s.zero_centered(prefix + "postnorm.scale", cfg.text_dim);
}

// Patches one resident bf16 weight in place: widen to float, add every adapter's delta, narrow
// back. The weight is already on the device, so nothing is re-read from the checkpoint.
void fold_into(const lora::Stack& stack, const LinearRef& ref, Arena& values, Arena& factors,
               cudaStream_t stream) {
  const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::fold, ref.key);
  if (bytes == 0) return;

  const std::size_t count = std::size_t(ref.rows) * std::size_t(ref.cols);
  values.resize(count * sizeof(float));
  factors.resize(bytes);
  auto* widened = reinterpret_cast<float*>(values.at(0));

  linear::Weight w{};
  w.codes = ref.at->w.codes;
  w.rows = ref.rows;
  w.cols = ref.cols;
  linear::dequantize_weight(linear::Format::bf16, w, widened, stream);
  lora::fold(widened, ref.rows, ref.cols,
             lora::read_factors(stack, lora::Apply::fold, ref.key, factors.at(0), stream), stream);
  // Dithered, keyed off the name, so a fold's rounding error does not line up across the stack.
  linear::quantize_weight(linear::Format::bf16, widened, lora::seed_of(ref.key), w, stream);
}

}

std::vector<lora::Linear> linears(const Config& cfg) {
  std::vector<lora::Linear> out;
  each_linear(cfg, nullptr, [&](const LinearRef& ref) {
    out.push_back({ref.key, ref.rows, ref.cols, ref.rope_head_dim});
  });
  return out;
}

std::size_t vram_bytes(const Config& cfg) {
  std::size_t total = 0;
  each_linear(cfg, nullptr,
              [&](const LinearRef& ref) { total += stage::plane_bytes(ref.rows, ref.cols); });

  // The biases, the norms and the per-block modulation tables.
  const std::int64_t hidden = cfg.hidden;
  total += 4 * stage::plane_bytes(hidden, 1) + stage::plane_bytes(cfg.mod_rows(), 1) +
           stage::plane_bytes(cfg.patch_elems(), 1) + stage::plane_bytes(cfg.text_dim, 1) +
           stage::plane_bytes(hidden, 1) + stage::plane_bytes(k_final_mod_parts * hidden, 1);
  total += std::size_t(cfg.blocks) *
           (3 * stage::plane_bytes(hidden, 1) + 2 * stage::plane_bytes(cfg.head_dim, 1) +
            stage::plane_bytes(cfg.mod_rows(), 1));
  total += std::size_t(cfg.layerwise_blocks + cfg.refiner_blocks) *
           (2 * stage::plane_bytes(cfg.text_dim, 1) + 2 * stage::plane_bytes(cfg.text_head_dim, 1));
  return total;
}

Weights load(const Safetensors& st, const Config& cfg, const lora::Stack& stack, Heap& heap,
             PinnedUploader& uploader, cudaStream_t stream) {
  if (cfg.blocks <= 0) throw std::runtime_error("krea2::load: configure the model first");

  const std::int64_t hidden = cfg.hidden;
  stage::Staging s{st, heap};

  Weights w{};
  w.blocks.resize(std::size_t(cfg.blocks));
  w.layerwise.resize(std::size_t(cfg.layerwise_blocks));
  w.refiner.resize(std::size_t(cfg.refiner_blocks));

  each_linear(cfg, &w, [&](const LinearRef& ref) {
    *ref.at = ref.rope_head_dim > 0
                  ? s.rope_linear(ref.key + ".weight", ref.rows, ref.cols, ref.rope_head_dim)
                  : s.linear(ref.key + ".weight", ref.rows, ref.cols);
  });

  w.first.bias = s.vector("first.bias", hidden);
  w.time_1.bias = s.vector("tmlp.0.bias", hidden);
  w.time_2.bias = s.vector("tmlp.2.bias", hidden);
  w.time_mod.bias = s.vector("tproj.1.bias", cfg.mod_rows());
  w.txt_1.bias = s.vector("txtmlp.1.bias", hidden);
  w.txt_2.bias = s.vector("txtmlp.3.bias", hidden);
  w.last.bias = s.vector("last.linear.bias", cfg.patch_elems());

  w.txt_norm = s.zero_centered("txtmlp.0.scale", cfg.text_dim);
  w.last_norm = s.zero_centered("last.norm.scale", hidden);
  // The final layer's table is the only modulation that is not zero-centered: the reference adds it
  // to `temb` and then applies `1 + scale`, so it reaches the kernels exactly as stored.
  w.last_mod = s.vector("last.modulation.lin", k_final_mod_parts * hidden);

  for (int i = 0; i < cfg.blocks; ++i) {
    Block& block = w.blocks[std::size_t(i)];
    const std::string prefix = block_key(i, "");
    load_qk_norms(s, prefix, block.attn, cfg.head_dim, true);
    block.prenorm = s.zero_centered(prefix + "prenorm.scale", hidden);
    block.postnorm = s.zero_centered(prefix + "postnorm.scale", hidden);
    block.mod = s.vector(prefix + "mod.lin", cfg.mod_rows());
  }
  for (int i = 0; i < cfg.layerwise_blocks; ++i)
    load_text_block(s, cfg, "layerwise_blocks", i, w.layerwise[std::size_t(i)]);
  for (int i = 0; i < cfg.refiner_blocks; ++i)
    load_text_block(s, cfg, "refiner_blocks", i, w.refiner[std::size_t(i)]);

  uploader.upload_batch(s.batch, stream);

  // Folding runs after the upload, on the weights where they already sit, so the only extra memory
  // is one float copy of the widest patched linear plus its factors.
  if (!stack.by_target.empty()) {
    Arena values, factors;
    each_linear(cfg, &w, [&](const LinearRef& ref) { fold_into(stack, ref, values, factors, stream); });
  }
  return w;
}

}
