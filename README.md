# Bachi Engine

A from-scratch, offline C++20 neural-network runtime and training research project targeting Android ARM64.

## Project constraints
- No pretrained weights or downloaded inference engines.
- No third-party AI runtime and no network requirement.
- CPU float32 reference implementations first; optimize only after correctness.
- Android ARM64 build with 16 KB ELF page alignment.
- Designed to keep the first trainable experiments small enough to inspect and test.

## Implemented foundations
- Byte tokenizer and trainable byte-level BPE vocabulary with versioned serialization.
- Contiguous row-major tensor core, linear layers, RMSNorm, GELU/SiLU, feed-forward network, attention, GQA sliding window, RoPE, and gated matrix-state recurrence.
- Hybrid sequence mixer composing RoPE + causal GQA with the gated matrix-state branch.
- Stable cross-entropy and MSE losses, linear/embedding gradients, AdamW, and a trainable tiny bigram language-model baseline.
- CRC-checked BPE tokenizer and BMDL model-weight files.

## Build and tests
The GitHub Actions workflow builds the host C++20 targets, runs CTest, builds Android ARM64 with the NDK, and verifies 16 KB ELF alignment.

## Train a tiny model from a UTF-8 text corpus
Build the bachi_train target, then run:

    bachi_train corpus.txt tokenizer.bpe model.bmdl [vocab=512] [hidden=32] [epochs=3]

The CLI trains a BPE tokenizer from the supplied corpus, then trains a randomly initialized tiny bigram model on adjacent token pairs. It writes the tokenizer and model weights locally. Corpus input is capped at 16 MiB. No corpus is bundled or uploaded.

## Important limitations
The integrated M4 mixer is a correctness-first forward reference. Its projections and recurrence gates are supplied by the caller; full automatic differentiation through the hybrid transformer, multi-layer language-model stack, dataset pipeline, and evaluation are not implemented. TinyBigramModel predicts from only the current token, so it is a training proof-of-concept, not a capable conversational assistant. A useful offline assistant requires a much larger properly licensed corpus, more training compute, full-context architecture training, and device profiling.


## Generate text with the M6 CPU runtime

After training a local model and matching tokenizer, run:

    bachi_generate tokenizer.bpe model.bmdl "Your prompt" 64 0.8 12345

The runtime supports greedy decoding (temperature 0), temperature sampling, top-k/top-p filtering, repetition penalty, and deterministic seeds. The current checkpoint is still a tiny bigram baseline that predicts from the latest token only; it is not yet the M4 hybrid model.


## Transformer research prototype (not yet the Android runtime)

A separate Python reference trainer now defines a decoder-only causal Transformer from random initialization. The default profile uses an 8,192-token vocabulary, width 536, six blocks, eight attention heads, and context 128. Its unique FP32 parameter storage is designed to be approximately 100 MB. This is an architecture target, **not evidence that a 100 MB model has been trained**.

Prepare your own UTF-8 text documents (at least two files, split by document):

    python tools/prepare_transformer_data.py --input-dir corpus-text --output-dir build/data --vocab-size 8192

Train from scratch:

    python tools/transformer_train.py --train-ids build/data/train.ids --validation-ids build/data/validation.ids --output build/bachi-transformer --epochs 1

Export the model tensors and the matching native Android tokenizer:

    python tools/transformer_export.py --checkpoint build/bachi-transformer.weights.pt --output build/bachi-transformer.bachi
    python tools/tokenizer_export_bpe.py --tokenizer build/data/tokenizer.json --output build/bachi-tokenizer.bpe

The .bachi tensor bundle and .bpe tokenizer must come from the same training run. The Python generator is a reference implementation. Native C++ Transformer inference, Android JNI integration, real-corpus training, and on-device latency and memory validation remain unfinished. The current Android app still uses its existing tiny RNN path; it does not yet load the Transformer bundle.
