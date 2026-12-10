# Portable Transformer tensor bundle

A trained PyTorch `state_dict` can be exported without PyTorch runtime dependencies on Android:

    python3 tools/transformer_export.py --checkpoint build/bachi-transformer.weights.pt --output build/bachi-transformer.bachi

Format v1 is deliberately simple for a C++ loader: eight-byte magic `BACHIF01`, a 32-bit little-endian JSON-header length, a JSON tensor directory, then concatenated little-endian FP32 payloads. Each tensor entry has a stable name, shape, byte offset and byte length. The exporter sorts names and writes atomically.

This is an interchange format only. It does not quantize, train, or make a checkpoint useful. Native Android loading/inference and compatibility tests are still required.
