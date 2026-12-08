#pragma once

#include "core/heap.h"
#include "core/pinned_uploader.h"
#include "core/safetensors.h"
#include "lora/lora.h"
#include "models/krea2/config.h"
#include "nn/linear.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <vector>

namespace h3::krea2 {

// A projection that carries a bias. Only the embeddings, the two projections and the output head
// have one; none of the attention or feed-forward weights do.
struct Biased {
  nn::Linear w;
  const __nv_bfloat16* bias = nullptr;
};

// Grouped-query self-attention with per-head q/k norms and a sigmoid output gate.
struct Attn {
  nn::Linear wq, wk, wv, gate, wo;
  const __nv_bfloat16* q_norm = nullptr;
  const __nv_bfloat16* k_norm = nullptr;
};

// The checkpoint keeps the two SwiGLU halves apart; the fused kernel wants them as one plane. They
// share memory: `gate_up` is what the GEMM reads, and `gate` and `up` are views of its halves,
// which is what an adapter names and folds into.
struct Swiglu {
  nn::Linear gate_up;
  nn::Linear gate, up;
  nn::Linear down;
};

// One of the 28 image blocks. `mod` is this block's own addition to the timestep projection every
// block shares: six rows of scale, shift and gate, before attention and before the feed-forward.
struct Block {
  Attn attn;
  Swiglu mlp;
  const __nv_bfloat16* prenorm = nullptr;
  const __nv_bfloat16* postnorm = nullptr;
  const __nv_bfloat16* mod = nullptr;
};

// A text-fusion block: the same shape as an image block without the modulation, and with no rotary
// embedding, so its q and k keep the checkpoint's channel order.
struct TextBlock {
  Attn attn;
  Swiglu mlp;
  const __nv_bfloat16* prenorm = nullptr;
  const __nv_bfloat16* postnorm = nullptr;
};

struct Weights {
  Biased first;      // packed latent patches -> hidden
  Biased time_1;     // sinusoidal flow time -> hidden
  Biased time_2;
  Biased time_mod;   // hidden -> 6 * hidden, shared by every block

  nn::Linear projector;  // collapses the tapped text-encoder layers, [1, text_layers]
  const __nv_bfloat16* txt_norm = nullptr;
  Biased txt_1;      // fused text features -> hidden
  Biased txt_2;

  Biased last;       // hidden -> packed latent patches
  const __nv_bfloat16* last_norm = nullptr;
  const __nv_bfloat16* last_mod = nullptr;  // [2, hidden]: scale and shift, no gate

  std::vector<Block> blocks;
  std::vector<TextBlock> layerwise;
  std::vector<TextBlock> refiner;
};

// Every linear an adapter can reach, keyed by its checkpoint name without the `.weight`. That is
// what the shipped adapters are named after: `lora_unet_` plus the key with dots turned into
// underscores, which `lora::open` already derives on its own.
std::vector<lora::Linear> linears(const Config& cfg);

std::size_t vram_bytes(const Config& cfg);

Weights load(const Safetensors& st, const Config& cfg, const lora::Stack& stack, Heap& heap,
             PinnedUploader& uploader, cudaStream_t stream);

}
