# Training-to-Android tokenizer handoff

The Transformer data-preparation tool writes `tokenizer.json` for the Python reference generator. The Android JNI BPE loader consumes the engine's compact `BCHBPE1` binary format instead. Convert it with:

    python tools/tokenizer_export_bpe.py --tokenizer build/data/tokenizer.json --output build/data/bachi-tokenizer.bpe

The converter preserves the exact ordered merge IDs, writes format version 1 and pretokenizer version 1, and appends the CRC32 checksum expected by `bachi::tokenizer::BpeModel::load_vocab`.

The model weights are a separate artifact. Do not install a tokenizer with weights trained using a different merge list, even if the vocabulary sizes match. The converter is a serialization bridge only; it does not train a model or create learned weights.
