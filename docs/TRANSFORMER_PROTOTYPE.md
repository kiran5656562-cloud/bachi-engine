# Transformer prototype (from-scratch path)

This is an experimental training path; it is not yet the production Android runtime.

## Prepare a corpus

Place UTF-8 .txt documents you have permission to use in corpus/transformer-input/. Use multiple documents so the split is performed by document rather than by random sentences from the same document.

    python3 tools/prepare_transformer_data.py --input-dir corpus/transformer-input --output-dir build/transformer-data --vocab-size 8192

The script creates train.ids and validation.ids as little-endian uint16 token streams and writes tokenizer.json. It trains byte-pair merges using only the training documents. The manifest records which documents entered each split. Do not add private, copyrighted, or unlicensed text.

## Train

Install CPU PyTorch (or a compatible CUDA build), then run:

    python3 tools/transformer_train.py --train-ids build/transformer-data/train.ids --validation-ids build/transformer-data/validation.ids --output build/bachi-transformer --epochs 1 --batch-size 2

Use --max-steps N for a bounded smoke run. --resume restores optimizer and model state from the .resume.pt file. The default architecture is vocab 8192, width 536, six decoder blocks, eight attention heads and context 128. The test checks its unique FP32 trainable tensor storage against the approximately 100 MB target. Checkpoint container bytes may differ from raw tensor bytes.

## Reference generation

    python3 tools/transformer_generate.py --weights build/bachi-transformer.weights.pt --tokenizer build/transformer-data/tokenizer.json --prompt "Hello, Bachi"

This Python reference implementation is for validating tokenizer/checkpoint compatibility. It is not the Android integration. Android currently uses the separate compact RNN JNI path; Transformer export, native C++ inference, model asset packaging, and on-device RAM/latency measurements remain required before the app can load this checkpoint.

## Evidence required before calling it trained

Keep the training report, validation loss, source manifest, checkpoint byte count, generation samples, and resource measurements together. A model that merely has the target file size is not evidence of useful training.
