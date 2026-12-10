# Bachi AI — M4.1 Tensor Core

Status: **Implemented; CI verification pending.**

M4.1 introduces the small CPU tensor foundation used by later neural-network layers. It does not yet implement a neural network, model weights, training, or text generation.

## Tensor contract

- Contiguous row-major float32 storage.
- Rank 1 through 4; every dimension must be nonzero.
- Maximum tensor size: 16,777,216 elements (64 MiB of float32 values).
- Construction rejects mismatched value counts and non-finite input values.
- Failed operations leave the caller's output tensor unchanged.

## Operations

- Elementwise addition for identical shapes.
- Rank-2 matrix multiplication: [M,K] × [K,N] → [M,N].
- ReLU activation.
- Numerically stable softmax over the last axis.

## Deliberate limits

This is a portable scalar CPU implementation, not an optimized ARM NEON/SDOT kernel. It provides correctness-first primitives for later layers. Performance optimization will follow correctness tests and device benchmarks. No external math or inference library is used.

## Tests

Covers construction limits, shape mismatch, addition, matrix multiplication, ReLU, stable softmax, and output preservation on invalid operations.
