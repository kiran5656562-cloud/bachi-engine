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


## 100 MB Transformer training pipeline (training artifact, not Android runtime)

A GitHub Actions workflow can build original educational question-answer dialogue documents and train from random initialization. This dialogue-only experiment is not general language-model pretraining. The conversation dataset is split into held-out question-answer pairs independently within each subject domain. Classic books are deliberately excluded from this conversational training experiment so validation measures assistant-response learning rather than next-word prediction on literature.

The compact-vocabulary profile is configured for 100,019,168 bytes of unique FP32 trainable weights:
- vocabulary: 512
- width: 824
- layers: 3
- attention heads: 8
- context: 128

The training workflow is `.github/workflows/train-100m.yml` and is manual-dispatch only. The current experiment trains for up to eight epochs, selects the checkpoint with the lowest dialogue-only held-out validation loss, and runs eight held-out conversation prompts. Each User:/Bachi: pair is split independently within its subject domain; only training pairs are repeated for extra training weight. The workflow runs regression tests before training and uploads the evaluation report even when the quality gate fails. The evaluator removes the next User: turn from generated text and rejects short, repetitive, role-leaking, or obviously off-topic answers using conservative concept checks. The workflow stops before exporting or packaging the model if any case fails. Passing this smoke test is only a minimum gate; human review is still required, and keyword checks cannot prove that an answer is correct. Evaluation code and regression tests are in `tools/evaluate_transformer.py`, `tests/test_conversation_quality.py`, and `tests/test_dialogue_dataset.py`.

**Important quality limitation:** the original dialogue corpus is still small (roughly a few hundred question-answer turns with paraphrase variants), so this is a focused pipeline experiment, not a general-purpose assistant. Dialogue-only validation makes the metric relevant, but it cannot create knowledge that is absent from the training examples or guarantee reliable answers. Review every generated response, expand the corpus with substantially more independently checked examples, and profile memory/latency before calling it usable. Native C++ Transformer inference and Android JNI loading remain unfinished; the current Android app still uses its existing small RNN path.



## Current training status (December 2026)

The 100 MB workflow is intentionally manual-only. It is a dialogue fine-tuning-style experiment on a small hand-authored corpus, not large-scale language pretraining. Do not treat it as the production Bachi training run. The Python token-stream trainer uses memory-mapped uint16 files and bounded block shuffling; it still needs end-to-end tests, a scalable corpus/tokenizer preparation path, and a suitable training runner before a long pretraining job is launched. Standard GitHub-hosted CPU runners are not a practical substitute for sustained GPU training of this model.
