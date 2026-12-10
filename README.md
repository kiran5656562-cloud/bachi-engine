# Bachi Engine

Original offline AI runtime engine targeting Android ARM64 devices.

## Milestone M1 Scope
- Standalone C++20 shared library (`libbachi_engine.so`) with stable C ABI (`bachi_api.h`).
- Zero third-party AI inference engines, zero pretrained weights, zero external APIs.
- Runtime OS page-size and ARM64 SIMD (`SDOT`/NEON) hardware detection.
- Host unit tests (`ctest`), native CLI probe (`bachi_cli`), and Android ARM64 NDK r29/r30 build with 16 KB ELF page alignment.

*(Note: Neural network layers and `.bachi` model loading are not implemented in M1.)*
