#pragma once

#include "core/arena.h"
#include "lora/lora.h"
#include "nn/linear.h"

#include <cuda_runtime.h>

#include <string>
#include <string_view>

namespace h3::fold {

// One linear an adapter can reach, as the family's single account of them describes it. `at` is
// null while the account is being read without a loaded model, which is how a family answers what
// an adapter may target before it loads anything.
struct Ref {
  std::string key; // the checkpoint's own name, without `.weight`
  int rows = 0;
  int cols = 0;
  // Non-zero when the family split this projection's output rows from rotary pairs into the halves
  // the flash kernel rotates against each other, which an adapter's rows have to follow.
  int rope_head_dim = 0;
  const nn::Linear* at = nullptr;
};

// Patches one resident bf16 weight in place: widen to float, add every adapter's delta, narrow
// back. The weight is already on the device, so nothing is re-read from the checkpoint, and the
// only extra memory is one float copy of the widest patched linear plus its factors -- which is why
// the two arenas are the caller's to reuse across a whole walk.
void patch(const lora::Stack& stack, const Ref& ref, Arena& values, Arena& factors,
           cudaStream_t stream);

// A weight that is loaded but not listed is unreachable by any adapter, and a weight that is listed
// but not loaded would fold into a null pointer. Walking a family's one list against what it loaded
// rules out both, at load time rather than mid-render. `who` names the family for the message.
void check(std::string_view who, const Ref& ref);

}
