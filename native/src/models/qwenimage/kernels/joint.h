#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace h3::qwenimage::joint {

// Lays the projected text rows and latent rows out in joint-sequence order. `source[r]` is the
// vision-language text row when non-negative, and `~source[r]` into the latents when negative --
// the layout's own account of which rows a vision-language image slot stands in for.
void gather(const __nv_bfloat16* text, const __nv_bfloat16* latents, const std::int32_t* source, int rows,
            int cols, __nv_bfloat16* out, cudaStream_t stream);

}
