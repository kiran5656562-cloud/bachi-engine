# M4 — Hybrid sequence architecture

This milestone provides the reference tensor and neural-network operations used by the Bachi hybrid sequence design.

## Core components
- Tensor core and linear layers.
- RMS normalization and GELU/SiLU activations.
- Two-layer position-wise feed-forward network.
- Stable scaled dot-product attention and multi-head attention.
- Grouped-query attention with causal sliding-window anchoring.
- Rotary positional embeddings.
- Gated matrix-state recurrence with carried final state.

## Integrated hybrid mixer
The hybrid_sequence_mixer operation composes:
1. Rotary position encoding on the supplied attention Q/K streams.
2. Causal grouped-query attention over the supplied attention Q/K/V streams.
3. Gated matrix-state recurrence over a second supplied Q/K/V stream.
4. Elementwise addition of both branch outputs.

The attention branch output width (query_heads × head_dim) must match the recurrence value width. Query/key/value projections, decay/beta gate generation, initial state, and surrounding residual/feed-forward layers are caller-owned inputs. This integration is a forward reference implementation, not a complete transformer block with learned projections and automatic differentiation.

## Validation
All operations are CPU reference implementations with explicit shape and finite-value checks. CTest includes independent tests for the tensor, layers, attention, RoPE, recurrence, and integrated hybrid mixer. ARM64 Android compilation and 16 KB ELF alignment are checked in CI.
