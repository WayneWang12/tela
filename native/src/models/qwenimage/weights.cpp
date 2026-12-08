#include "models/qwenimage/weights.h"

#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>

namespace h3::qwenimage {
namespace {

constexpr std::size_t k_align_bytes = 256;

constexpr std::size_t align_up(std::size_t bytes) {
  return (bytes + k_align_bytes - 1) / k_align_bytes * k_align_bytes;
}

constexpr std::size_t plane_bytes(std::int64_t rows, std::int64_t cols) {
  return align_up(std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16));
}

std::string block_key(int index, std::string_view leaf) {
  return "transformer_blocks." + std::to_string(index) + "." + std::string(leaf);
}

struct Staging {
  const Safetensors& st;
  Heap& heap;
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> owned;

  void* carve(const std::string& name, std::initializer_list<std::int64_t> shape) {
    const TensorView& view = expect_float(st, name, shape);
    if (view.dtype != Dtype::bf16)
      throw std::runtime_error(st.path().string() + ": " + name + " is " + dtype_name(view.dtype) +
                               ", this family loads bf16 weights");
    void* dst = heap.alloc(view.bytes, k_align_bytes);
    batch.push_back({dst, st.slice(view)});
    return dst;
  }

  nn::Linear linear(const std::string& name, std::int64_t rows, std::int64_t cols) {
    nn::Linear out{};
    out.w.codes = carve(name, {rows, cols});
    out.w.rows = int(rows);
    out.w.cols = int(cols);
    out.format = linear::Format::bf16;
    return out;
  }

  nn::Linear rope_linear(const std::string& name, std::int64_t rows, std::int64_t cols, int head_dim) {
    nn::Linear out{};
    out.w.codes = const_cast<__nv_bfloat16*>(rope_paired(name, rows, cols, head_dim));
    out.w.rows = int(rows);
    out.w.cols = int(cols);
    out.format = linear::Format::bf16;
    return out;
  }

  const __nv_bfloat16* vector(const std::string& name, std::int64_t elems) {
    return static_cast<const __nv_bfloat16*>(carve(name, {elems}));
  }

  // The flash kernel rotates channel `d` against `d + head_dim/2`, while this family pairs `2j`
  // with `2j+1`. Permuting the rows once here makes the two agree at no runtime cost: q and k get
  // the same permutation so their dot product is unchanged, v is left alone, and `to_out` consumes
  // v's layout, not q's. `norm_q`/`norm_k` ride along as a single head of width 1.
  const __nv_bfloat16* rope_paired(const std::string& name, std::int64_t rows, std::int64_t cols,
                                   int head_dim) {
    const TensorView& view = cols == 1 ? expect_float(st, name, {rows}) : expect_float(st, name, {rows, cols});
    if (view.dtype != Dtype::bf16)
      throw std::runtime_error(st.path().string() + ": " + name + " is " + dtype_name(view.dtype) +
                               ", this family loads bf16 weights");
    if (rows % head_dim != 0)
      throw std::runtime_error(st.path().string() + ": " + name + " has " + std::to_string(rows) +
                               " rows, not a whole number of heads of " + std::to_string(head_dim));

    const std::size_t width = std::size_t(cols);
    const int half = head_dim / 2;
    owned.emplace_back(view.bytes / sizeof(__nv_bfloat16));
    std::vector<__nv_bfloat16>& dst = owned.back();
    const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(view.data);

    for (std::int64_t h = 0; h < rows / head_dim; ++h) {
      const std::size_t base = std::size_t(h) * std::size_t(head_dim) * width;
      for (int j = 0; j < half; ++j) {
        std::memcpy(&dst[base + std::size_t(j) * width], src + base + std::size_t(2 * j) * width,
                    width * sizeof(__nv_bfloat16));
        std::memcpy(&dst[base + std::size_t(half + j) * width],
                    src + base + std::size_t(2 * j + 1) * width, width * sizeof(__nv_bfloat16));
      }
    }

    void* out = heap.alloc(view.bytes, k_align_bytes);
    batch.push_back({out, ByteSource{reinterpret_cast<const std::byte*>(dst.data()), view.bytes}});
    return static_cast<const __nv_bfloat16*>(out);
  }

  // This norm's checkpoint holds `scale - 1`, so the +1 folds in here and the kernel's plain
  // `x * inv * w` reproduces the reference's `x * rrms * (w + 1)`.
  const __nv_bfloat16* zero_centered(const std::string& name, std::int64_t elems) {
    expect_float(st, name, {elems});
    std::vector<float> raw(static_cast<std::size_t>(elems));
    read_into(st, name, raw.data(), raw.size());
    owned.emplace_back(raw.size());
    std::vector<__nv_bfloat16>& folded = owned.back();
    for (std::size_t i = 0; i < raw.size(); ++i) folded[i] = __float2bfloat16_rn(raw[i] + 1.0f);

    const std::size_t bytes = folded.size() * sizeof(__nv_bfloat16);
    void* dst = heap.alloc(bytes, k_align_bytes);
    batch.push_back({dst, ByteSource{reinterpret_cast<const std::byte*>(folded.data()), bytes}});
    return static_cast<const __nv_bfloat16*>(dst);
  }
};

Block load_block(Staging& s, const Config& cfg, int index) {
  const std::int64_t square = cfg.q_dim();
  const std::int64_t hidden = cfg.hidden;
  Block b{};
  b.to_q = s.rope_linear(block_key(index, "attn.to_q.weight"), square, hidden, cfg.head_dim);
  b.to_k = s.rope_linear(block_key(index, "attn.to_k.weight"), square, hidden, cfg.head_dim);
  b.to_v = s.linear(block_key(index, "attn.to_v.weight"), square, hidden);
  b.to_out = s.linear(block_key(index, "attn.to_out.0.weight"), square, hidden);
  b.gate_up = s.linear(block_key(index, "img_mlp.gate_up.weight"), 2 * std::int64_t(cfg.ffn), hidden);
  b.mlp_out = s.linear(block_key(index, "img_mlp.out.weight"), hidden, cfg.ffn);
  b.q_norm = s.rope_paired(block_key(index, "attn.norm_q.weight"), cfg.head_dim, 1, cfg.head_dim);
  b.k_norm = s.rope_paired(block_key(index, "attn.norm_k.weight"), cfg.head_dim, 1, cfg.head_dim);
  return b;
}

}

std::size_t vram_bytes(const Config& cfg) {
  const std::int64_t hidden = cfg.hidden;
  std::size_t total = plane_bytes(hidden, cfg.patch_elems()) + plane_bytes(cfg.patch_elems(), hidden) +
                      plane_bytes(cfg.mod_rows(), hidden) + plane_bytes(hidden, cfg.context_dim) +
                      plane_bytes(hidden, hidden) + plane_bytes(hidden, hidden) +
                      plane_bytes(hidden, k_timestep_dim) + plane_bytes(hidden, hidden) +
                      plane_bytes(cfg.context_dim, 1);
  const std::size_t per_block = 4 * plane_bytes(cfg.q_dim(), hidden) +
                                plane_bytes(2 * std::int64_t(cfg.ffn), hidden) +
                                plane_bytes(hidden, cfg.ffn) + 2 * plane_bytes(cfg.head_dim, 1);
  return total + std::size_t(cfg.blocks) * per_block;
}

Weights load(const Safetensors& st, const Config& cfg, Heap& heap, PinnedUploader& uploader,
             cudaStream_t stream) {
  if (cfg.blocks <= 0) throw std::runtime_error("qwenimage::load: configure the model first");

  const std::int64_t hidden = cfg.hidden;
  Staging s{st, heap, {}, {}};
  s.batch.reserve(std::size_t(cfg.blocks) * 8 + 9);

  Weights w{};
  w.img_in = s.linear("img_in.weight", hidden, cfg.patch_elems());
  w.proj_out = s.linear("proj_out.weight", cfg.patch_elems(), hidden);
  w.modulation = s.linear("modulation.1.weight", cfg.mod_rows(), hidden);
  w.txt_in = s.linear("txt_in.in_layer.weight", hidden, cfg.context_dim);
  w.txt_out = s.linear("txt_in.out_layer.weight", hidden, hidden);
  w.norm_out = s.linear("norm_out.linear.weight", hidden, hidden);
  w.time_1 = s.linear("time_text_embed.timestep_embedder.linear_1.weight", hidden, k_timestep_dim);
  w.time_2 = s.linear("time_text_embed.timestep_embedder.linear_2.weight", hidden, hidden);
  w.txt_norm = s.zero_centered("txt_in.text_norm.weight", cfg.context_dim);

  w.blocks.reserve(std::size_t(cfg.blocks));
  for (int i = 0; i < cfg.blocks; ++i) w.blocks.push_back(load_block(s, cfg, i));

  uploader.upload_batch(s.batch, stream);
  return w;
}

}
