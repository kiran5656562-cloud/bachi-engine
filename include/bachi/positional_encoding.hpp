#ifndef BACHI_POSITIONAL_ENCODING_HPP
#define BACHI_POSITIONAL_ENCODING_HPP

#include "bachi/tensor.hpp"

#include <cstddef>

namespace bachi::nn {

// Applies rotary positional embeddings in-place to a copy of the input.
// Input rank is 2 [sequence, dim] or 3 [sequence, heads, dim].
// The final dimension must be even.
bool apply_rotary_embedding(const Tensor& input, Tensor& output,
                            std::size_t position_offset = 0,
                            float base = 10000.0F);

} // namespace bachi::nn

#endif
