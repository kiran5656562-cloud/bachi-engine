# M4.5 — Scaled Dot-Product Attention

Adds a correctness-first single-head attention operation.

- Query: [query_length, head_dim]
- Key: [key_length, head_dim]
- Value: [key_length, value_dim]
- Output: [query_length, value_dim]
- Computes softmax(Q × Kᵀ / sqrt(head_dim)) × V.
- Optional causal mask prevents each query row from using later key positions.
- Stable softmax subtracts the maximum score before exponentiation.
- Scalar CPU reference implementation; no multi-head projection, KV cache, rotary embeddings, or optimized kernels yet.

## Multi-head extension

A multi-head reference operation accepts Q/K tensors shaped [sequence, heads, head_dim] and V shaped [key_length, heads, value_dim], returning [query_length, heads, value_dim]. It evaluates each head independently and supports the same optional causal mask. This is a simple correctness-first implementation; it does not include learned Q/K/V projections or optimized batched kernels.
