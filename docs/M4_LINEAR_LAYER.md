# M4.2 — Linear Layer

## Scope
Adds a portable C++20 fully connected layer on top of the M4.1 tensor core.

## Parameters
- Weights: rank-2 tensor [output_features, input_features].
- Bias: rank-1 tensor [output_features].
- Parameters are supplied explicitly; no hidden random initialization is performed.

## Forward pass
- Vector input [input_features] produces [output_features].
- Batch input [batch, input_features] produces [batch, output_features].
- Computes input × transpose(weights) + bias.
- Shape mismatches and non-finite results fail without modifying output.

## Limitations
- Scalar CPU implementation through the tensor matrix multiplication.
- No gradients, optimizer, random initialization, checkpoint, or trained model.
- No transformer or text-generation behavior yet.

## Verification
The bachi_layer_tests target checks known vector and batch outputs and rejects invalid dimensions. Standard CI rebuilds Android ARM64 and verifies 16 KB ELF alignment.
