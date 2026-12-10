# M4.8 — Rotary Positional Embeddings

Adds RoPE for rank-2 [sequence, dimension] and rank-3 [sequence, heads, dimension] tensors.

- Rotates adjacent feature pairs using position-dependent sine/cosine frequencies.
- Supports a position offset for chunked or cached sequences.
- Requires an even feature dimension and a finite base greater than one.
- This is a scalar reference implementation; no cache, scaling variants, or optimized kernels.
