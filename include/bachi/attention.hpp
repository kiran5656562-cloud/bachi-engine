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

} // namespace bachi::nn

#endif
