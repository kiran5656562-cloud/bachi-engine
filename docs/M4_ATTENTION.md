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
