# M4.6 — Position-wise Feed-Forward Network

Adds a two-layer feed-forward module for transformer-style networks.

- First projection: [features] -> [hidden_features].
- GELU activation.
- Second projection: [hidden_features] -> [features].
- Supports vector and batch inputs.
- Uses explicit supplied weights and biases.
- No automatic parameter initialization, gradients, or optimizer yet.
