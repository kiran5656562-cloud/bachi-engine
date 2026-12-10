# M4.9 — Gated Matrix-State Recurrence

Adds a compact recurrent matrix-state primitive.

For each sequence position:
- State update: S_t = decay_t * S_(t-1) + beta_t * k_t * v_t^T.
- Output: y_t = q_t^T * S_t.

Shapes:
- Query and key: [sequence, key_dim].
- Value: [sequence, value_dim].
- Decay and beta gates: [sequence], each constrained to [0, 1].
- Initial/final state: [key_dim, value_dim].
- Output: [sequence, value_dim].

The state is carried across positions and final state is returned for continuation. This is a scalar reference implementation, not a complete trained recurrent architecture; gate generation, gradient training, batching, and fused kernels remain future work.
