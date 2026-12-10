# M4.3 — RMS Normalization

Adds RMS normalization over the last tensor dimension.

- Scale parameter shape: [features].
- Supports vector [features] and batch [batch, features] inputs.
- Computes x / sqrt(mean(x²) + epsilon) * scale.
- Uses double-precision accumulation for squared sums.
- Rejects invalid epsilon and shape mismatches.
- No learned-parameter training or optimizer is included yet.

CI checks known numerical outputs, batched behavior, and invalid input handling on the host, then builds the Android ARM64 library with 16 KB ELF alignment.
