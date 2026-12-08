#include "models/qwenimage/weights.h"

#include "models/common/stage.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace h3::qwenimage {
namespace {

std::string block_key(int index, std::string_view leaf) {
  return "transformer_blocks." + std::to_string(index) + "." + std::string(leaf);
}

Block load_block(stage::Staging& s, const Config& cfg, int index) {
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
  std::size_t total = stage::plane_bytes(hidden, cfg.patch_elems()) + stage::plane_bytes(cfg.patch_elems(), hidden) +
                      stage::plane_bytes(cfg.mod_rows(), hidden) + stage::plane_bytes(hidden, cfg.context_dim) +
                      stage::plane_bytes(hidden, hidden) + stage::plane_bytes(hidden, hidden) +
                      stage::plane_bytes(hidden, k_timestep_dim) + stage::plane_bytes(hidden, hidden) +
                      stage::plane_bytes(cfg.context_dim, 1);
  const std::size_t per_block = 4 * stage::plane_bytes(cfg.q_dim(), hidden) +
                                stage::plane_bytes(2 * std::int64_t(cfg.ffn), hidden) +
                                stage::plane_bytes(hidden, cfg.ffn) + 2 * stage::plane_bytes(cfg.head_dim, 1);
  return total + std::size_t(cfg.blocks) * per_block;
}

Weights load(const Safetensors& st, const Config& cfg, Heap& heap, PinnedUploader& uploader,
             cudaStream_t stream) {
  if (cfg.blocks <= 0) throw std::runtime_error("qwenimage::load: configure the model first");

  const std::int64_t hidden = cfg.hidden;
  stage::Staging s{st, heap};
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
