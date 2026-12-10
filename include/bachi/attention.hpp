#ifndef BACHI_ATTENTION_HPP
#define BACHI_ATTENTION_HPP

#include "bachi/tensor.hpp"

namespace bachi::nn {

// Single-head scaled dot-product attention.
// Query [query_length, head_dim], Key [key_length, head_dim],
// Value [key_length, value_dim] -> [query_length, value_dim].
bool scaled_dot_product_attention(const Tensor& query, const Tensor& key,
                                  const Tensor& value, Tensor& output,
                                  bool causal = false);

// Multi-head form: Q/K [sequence, heads, head_dim], V [key_length, heads, value_dim].
// Returns [query_length, heads, value_dim].
bool multi_head_attention(const Tensor& query, const Tensor& key,
                          const Tensor& value, Tensor& output,
                          bool causal = false);

// Grouped-query attention: query heads must be a multiple of KV heads.
// Optional causal sliding window is anchored at each query position.
bool grouped_query_attention(const Tensor& query, const Tensor& key,
                             const Tensor& value, Tensor& output,
                             bool causal = true, std::size_t window_size = 0);

} // namespace bachi::nn

#endif
