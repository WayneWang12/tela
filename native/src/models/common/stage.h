#pragma once

#include "core/heap.h"
#include "core/safetensors.h"
#include "nn/linear.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

namespace h3::stage {

inline constexpr std::size_t k_align_bytes = 256;

constexpr std::size_t align_up(std::size_t bytes) {
  return (bytes + k_align_bytes - 1) / k_align_bytes * k_align_bytes;
}

// One bf16 weight plane's share of VRAM, so a family can size its heap before opening it.
constexpr std::size_t plane_bytes(std::int64_t rows, std::int64_t cols) {
  return align_up(std::size_t(rows) * std::size_t(cols) * sizeof(__nv_bfloat16));
}

// Two projections a checkpoint stores apart but the fused SwiGLU kernel wants as one plane.
struct Stacked {
  nn::Linear both;    // the whole [2 * rows, cols] plane, which is what the GEMM reads
  nn::Linear first;   // rows [0, rows), addressable on its own because an adapter names it
  nn::Linear second;  // rows [rows, 2 * rows)
};

// Carves a checkpoint's tensors one heap allocation at a time and collects them into a single
// upload batch. Two readers do real work on the way: `rope_paired` reorders a projection's rows
// into the half-split the flash kernel rotates, and `zero_centered` folds in the `+1` that a
// zero-centered RMS norm's checkpoint leaves out. Both keep a host copy alive in `owned` until the
// batch has been uploaded.
//
// Everything here lands on the device as bf16, which is what these families compute in. A bf16
// tensor goes up as a straight slice of the file; an f32 one is narrowed on the host first, since
// checkpoints routinely keep the small tensors -- norms, modulation tables, the embedding and head
// projections -- in full precision while the large GEMM weights are already bf16.
struct Staging {
  const Safetensors& st;
  Heap& heap;
  std::vector<DevCopy> batch;
  std::vector<std::vector<__nv_bfloat16>> owned;

  Staging(const Safetensors& file, Heap& h) : st(file), heap(h) {}

  void* carve(const std::string& name, std::initializer_list<std::int64_t> shape);
  nn::Linear linear(const std::string& name, std::int64_t rows, std::int64_t cols);
  nn::Linear rope_linear(const std::string& name, std::int64_t rows, std::int64_t cols, int head_dim);
  const __nv_bfloat16* vector(const std::string& name, std::int64_t elems);
  // A table the checkpoint stores as a plane but the kernels index flat, such as a modulation
  // table of one row per scale, shift and gate.
  const __nv_bfloat16* table(const std::string& name, std::int64_t rows, std::int64_t cols);
  const __nv_bfloat16* rope_paired(const std::string& name, std::int64_t rows, std::int64_t cols,
                                   int head_dim);
  const __nv_bfloat16* zero_centered(const std::string& name, std::int64_t elems);
  const __nv_bfloat16* zero_centered_paired(const std::string& name, std::int64_t head_dim);
  Stacked stacked(const std::string& first, const std::string& second, std::int64_t rows, std::int64_t cols);

  // The same two views over a plane the checkpoint already fused. Nothing is read or allocated --
  // `both` is where it was loaded -- so this is only the naming an adapter needs: a SwiGLU whose
  // halves arrive as one tensor is still trained as two linears, and a delta has to land on the
  // half it was named after.
  static Stacked halves(const nn::Linear& both);

 private:
  std::vector<__nv_bfloat16> fold_zero_centered(const std::string& name, std::int64_t elems);
  std::vector<__nv_bfloat16> narrow(const std::string& name, const TensorView& view);
  const __nv_bfloat16* adopt(std::vector<__nv_bfloat16>&& host);
};

}
