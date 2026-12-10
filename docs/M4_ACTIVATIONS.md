# M4.4 — GELU and SiLU Activations

Adds two elementwise nonlinear activation functions to the tensor core.

- GELU uses the common tanh approximation: 0.5*x*(1+tanh(sqrt(2/pi)*(x+0.044715*x^3))).
- SiLU computes x/(1+exp(-x)).
- Both preserve the input tensor shape.
- Both reject empty inputs and non-finite or unrepresentable outputs.
- These are scalar CPU reference implementations; vectorized optimization is deferred.

The tensor unit test checks zero behavior and a known SiLU value. Host CI runs all tests; Android CI checks ARM64 compilation and 16 KB ELF alignment.
