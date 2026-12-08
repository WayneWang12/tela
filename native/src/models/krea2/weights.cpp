#include "models/krea2/weights.h"

#include "core/arena.h"
#include "kernels/linear/linear.h"
#include "models/common/stage.h"

#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace h3::krea2 {
namespace {

std::string block_key(int index, std::string_view leaf) {
  return "blocks." + std::to_string(index) + "." + std::string(leaf);
}

std::string text_key(const char* which, int index, std::string_view leaf) {
  return "txtfusion." + std::string(which) + "." + std::to_string(index) + "." + std::string(leaf);
}

// One linear of this family as an adapter sees it: where it lives in the checkpoint, how big it is,
// and whether its rows were reordered for the rotating attention kernel.
struct LinearRef {
  std::string key;
  int rows = 0;
  int cols = 0;
  int rope_head_dim = 0;
  const nn::Linear* at = nullptr;
};

// The single account of which linears an adapter can reach. `w` may be null, which yields the
// descriptions without touching any weights -- that is how `linears()` answers before a load. The
// VRAM estimate, the LoRA fold and the post-load audit all walk this one list.
template <class Fn>
void each_linear(const Config& cfg, const Weights* w, Fn&& fn) {
  const int hidden = cfg.hidden, text = cfg.text_dim;
  auto one = [&](std::string key, int rows, int cols, int rope_head_dim, const nn::Linear* at) {
    fn(LinearRef{std::move(key), rows, cols, rope_head_dim, at});
  };

  one("first", hidden, cfg.patch_elems(), 0, w ? &w->first.w : nullptr);
  one("tmlp.0", hidden, cfg.timestep_dim, 0, w ? &w->time_1.w : nullptr);
  one("tmlp.2", hidden, hidden, 0, w ? &w->time_2.w : nullptr);
  one("tproj.1", cfg.mod_rows(), hidden, 0, w ? &w->time_mod.w : nullptr);
  one("txtfusion.projector", 1, cfg.text_layers, 0, w ? &w->projector : nullptr);
  one("txtmlp.1", hidden, text, 0, w ? &w->txt_1.w : nullptr);
  one("txtmlp.3", hidden, hidden, 0, w ? &w->txt_2.w : nullptr);
  one("last.linear", cfg.patch_elems(), hidden, 0, w ? &w->last.w : nullptr);

  // The image blocks rotate, so their q and k carry the head-split row order; the text tower's
  // blocks take no rotary embedding at all and keep the checkpoint's own order.
  auto attn_and_mlp = [&](const std::string& prefix, const Attn* attn, const Swiglu* mlp, int q_dim,
                          int kv_dim, int width, int ffn, int rope_head_dim) {
    one(prefix + "attn.wq", q_dim, width, rope_head_dim, attn ? &attn->wq : nullptr);
    one(prefix + "attn.wk", kv_dim, width, rope_head_dim, attn ? &attn->wk : nullptr);
    one(prefix + "attn.wv", kv_dim, width, 0, attn ? &attn->wv : nullptr);
    one(prefix + "attn.gate", width, width, 0, attn ? &attn->gate : nullptr);
    one(prefix + "attn.wo", width, width, 0, attn ? &attn->wo : nullptr);
    // The two SwiGLU halves share one plane, and each half is patched where it sits in it.
    one(prefix + "mlp.gate", ffn, width, 0, mlp ? &mlp->gate : nullptr);
    one(prefix + "mlp.up", ffn, width, 0, mlp ? &mlp->up : nullptr);
    one(prefix + "mlp.down", width, ffn, 0, mlp ? &mlp->down : nullptr);
  };

  for (int i = 0; i < cfg.blocks; ++i) {
    const Block* block = w ? &w->blocks[std::size_t(i)] : nullptr;
    attn_and_mlp(block_key(i, ""), block ? &block->attn : nullptr, block ? &block->mlp : nullptr,
                 cfg.q_dim(), cfg.kv_dim(), hidden, cfg.ffn, cfg.head_dim);
  }

  const std::pair<const char*, const std::vector<TextBlock>*> towers[] = {
      {"layerwise_blocks", w ? &w->layerwise : nullptr}, {"refiner_blocks", w ? &w->refiner : nullptr}};
  const int counts[] = {cfg.layerwise_blocks, cfg.refiner_blocks};
  for (int t = 0; t < 2; ++t) {
    for (int i = 0; i < counts[t]; ++i) {
      const TextBlock* block = towers[t].second ? &(*towers[t].second)[std::size_t(i)] : nullptr;
      attn_and_mlp(text_key(towers[t].first, i, ""), block ? &block->attn : nullptr,
                   block ? &block->mlp : nullptr, cfg.text_q_dim(), cfg.text_kv_dim(), text, cfg.text_ffn, 0);
    }
  }
}

// `rotary` splits q and k -- and the norms that scale them -- into the halves the flash kernel
// rotates against each other. The text tower takes no rotary embedding, so it keeps the
// checkpoint's own channel order.
Attn load_attn(stage::Staging& s, const std::string& prefix, int q_dim, int kv_dim, int width,
               int head_dim, bool rotary) {
  Attn a{};
  if (rotary) {
    a.wq = s.rope_linear(prefix + "attn.wq.weight", q_dim, width, head_dim);
    a.wk = s.rope_linear(prefix + "attn.wk.weight", kv_dim, width, head_dim);
    a.q_norm = s.zero_centered_paired(prefix + "attn.qknorm.qnorm.scale", head_dim);
    a.k_norm = s.zero_centered_paired(prefix + "attn.qknorm.knorm.scale", head_dim);
  } else {
    a.wq = s.linear(prefix + "attn.wq.weight", q_dim, width);
    a.wk = s.linear(prefix + "attn.wk.weight", kv_dim, width);
    a.q_norm = s.zero_centered(prefix + "attn.qknorm.qnorm.scale", head_dim);
    a.k_norm = s.zero_centered(prefix + "attn.qknorm.knorm.scale", head_dim);
  }
  a.wv = s.linear(prefix + "attn.wv.weight", kv_dim, width);
  a.gate = s.linear(prefix + "attn.gate.weight", width, width);
  a.wo = s.linear(prefix + "attn.wo.weight", width, width);
  return a;
}

Swiglu load_swiglu(stage::Staging& s, const std::string& prefix, int ffn, int width) {
  Swiglu m{};
  const stage::Stacked both = s.stacked(prefix + "mlp.gate.weight", prefix + "mlp.up.weight", ffn, width);
  m.gate_up = both.both;
  m.gate = both.first;
  m.up = both.second;
  m.down = s.linear(prefix + "mlp.down.weight", width, ffn);
  return m;
}

TextBlock load_text_block(stage::Staging& s, const Config& cfg, const char* which, int index) {
  const std::string prefix = text_key(which, index, "");
  TextBlock block{};
  block.attn = load_attn(s, prefix, cfg.text_q_dim(), cfg.text_kv_dim(), cfg.text_dim, cfg.text_head_dim,
                         false);
  block.mlp = load_swiglu(s, prefix, cfg.text_ffn, cfg.text_dim);
  block.prenorm = s.zero_centered(prefix + "prenorm.scale", cfg.text_dim);
  block.postnorm = s.zero_centered(prefix + "postnorm.scale", cfg.text_dim);
  return block;
}

// Patches one resident bf16 weight in place: widen to float, add every adapter's delta, narrow
// back. The weight is already on the device, so nothing is re-read from the checkpoint.
void fold_into(const lora::Stack& stack, const LinearRef& ref, Arena& values, Arena& factors,
               cudaStream_t stream) {
  const std::size_t bytes = lora::factor_bytes(stack, lora::Apply::fold, ref.key);
  if (bytes == 0) return;

  values.resize(std::size_t(ref.rows) * std::size_t(ref.cols) * sizeof(float));
  factors.resize(bytes);
  auto* widened = reinterpret_cast<float*>(values.at(0));

  linear::Weight w{};
  w.codes = ref.at->w.codes;
  w.rows = ref.rows;
  w.cols = ref.cols;
  linear::dequantize_weight(linear::Format::bf16, w, widened, stream);
  lora::fold(widened, ref.rows, ref.cols,
             lora::read_factors(stack, lora::Apply::fold, ref.key, factors.at(0), stream), stream);
  // Dithered off the name, so a fold's rounding error does not line up across the stack.
  linear::quantize_weight(linear::Format::bf16, widened, lora::seed_of(ref.key), w, stream);
}

// A weight that is loaded but not listed is unreachable by any adapter, and a weight that is listed
// but not loaded would fold into a null pointer. Walking the one list against the loaded struct
// rules out both, at load time rather than mid-render.
void audit(const Config& cfg, const Weights& w) {
  each_linear(cfg, &w, [&](const LinearRef& ref) {
    if (ref.at == nullptr || ref.at->w.codes == nullptr)
      throw std::runtime_error("krea2::load: " + ref.key + " is listed but was never loaded");
    if (ref.at->w.rows != ref.rows || ref.at->w.cols != ref.cols)
      throw std::runtime_error("krea2::load: " + ref.key + " loaded as " +
                               std::to_string(ref.at->w.rows) + " x " + std::to_string(ref.at->w.cols) +
                               ", listed as " + std::to_string(ref.rows) + " x " + std::to_string(ref.cols));
  });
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
           (2 * stage::plane_bytes(hidden, 1) + 2 * stage::plane_bytes(cfg.head_dim, 1) +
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

  w.first.w = s.linear("first.weight", hidden, cfg.patch_elems());
  w.first.bias = s.vector("first.bias", hidden);
  w.time_1.w = s.linear("tmlp.0.weight", hidden, cfg.timestep_dim);
  w.time_1.bias = s.vector("tmlp.0.bias", hidden);
  w.time_2.w = s.linear("tmlp.2.weight", hidden, hidden);
  w.time_2.bias = s.vector("tmlp.2.bias", hidden);
  w.time_mod.w = s.linear("tproj.1.weight", cfg.mod_rows(), hidden);
  w.time_mod.bias = s.vector("tproj.1.bias", cfg.mod_rows());

  w.projector = s.linear("txtfusion.projector.weight", 1, cfg.text_layers);
  w.txt_norm = s.zero_centered("txtmlp.0.scale", cfg.text_dim);
  w.txt_1.w = s.linear("txtmlp.1.weight", hidden, cfg.text_dim);
  w.txt_1.bias = s.vector("txtmlp.1.bias", hidden);
  w.txt_2.w = s.linear("txtmlp.3.weight", hidden, hidden);
  w.txt_2.bias = s.vector("txtmlp.3.bias", hidden);

  w.last.w = s.linear("last.linear.weight", cfg.patch_elems(), hidden);
  w.last.bias = s.vector("last.linear.bias", cfg.patch_elems());
  w.last_norm = s.zero_centered("last.norm.scale", hidden);
  // The final layer's table is the only modulation that is not zero-centered: the reference adds it
  // to `temb` and then applies `1 + scale`, so it reaches the kernels exactly as stored.
  w.last_mod = s.table("last.modulation.lin", k_final_mod_parts, hidden);

  w.blocks.reserve(std::size_t(cfg.blocks));
  for (int i = 0; i < cfg.blocks; ++i) {
    const std::string prefix = block_key(i, "");
    Block block{};
    block.attn = load_attn(s, prefix, cfg.q_dim(), cfg.kv_dim(), int(hidden), cfg.head_dim, true);
    block.mlp = load_swiglu(s, prefix, cfg.ffn, int(hidden));
    block.prenorm = s.zero_centered(prefix + "prenorm.scale", hidden);
    block.postnorm = s.zero_centered(prefix + "postnorm.scale", hidden);
    block.mod = s.vector(prefix + "mod.lin", cfg.mod_rows());
    w.blocks.push_back(block);
  }
  w.layerwise.reserve(std::size_t(cfg.layerwise_blocks));
  for (int i = 0; i < cfg.layerwise_blocks; ++i)
    w.layerwise.push_back(load_text_block(s, cfg, "layerwise_blocks", i));
  w.refiner.reserve(std::size_t(cfg.refiner_blocks));
  for (int i = 0; i < cfg.refiner_blocks; ++i)
    w.refiner.push_back(load_text_block(s, cfg, "refiner_blocks", i));

  audit(cfg, w);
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
