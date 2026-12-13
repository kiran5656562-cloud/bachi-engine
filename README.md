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

A reproducible GitHub Actions workflow fetches thirteen selected classic English texts from a Project Gutenberg-approved rsync mirror, audits them, adds original educational question-answer dialogue documents, creates a document-level training/validation split, trains from random initialization, and exports a BACHI tensor bundle plus the matching native BPE tokenizer.

The compact-vocabulary profile is configured for 100,019,168 bytes of unique FP32 trainable weights:
- vocabulary: 512
- width: 824
- layers: 3
- attention heads: 8
- context: 128

The training workflow is .github/workflows/train-100m.yml. It runs on a matching push or can be started manually from GitHub Actions. The expanded run trains for up to eight epochs with a cap of 1,000 optimizer steps per epoch (up to 8,000 total), selects the checkpoint with the lowest held-out validation loss, and runs eight held-out conversation prompts. Dialogue documents preserve their User:/Bachi: line structure, receive extra weight during tokenizer learning, and are repeated only in the training split; held-out validation documents are not repeated. The workflow runs regression tests before training and uploads the evaluation report even when the quality gate fails. The evaluation rejects short, repetitive, role-leaking, or obviously off-topic answers using conservative concept checks. The workflow is configured to stop before exporting or packaging the model if any case fails. Passing this smoke test is only a minimum gate; human review is still required, and keyword checks cannot prove that an answer is correct. Evaluation code and regression tests are in `tools/evaluate_transformer.py`, `tests/test_conversation_quality.py`, and `tests/test_balanced_transformer_data.py`.

**Important quality limitation:** three classic books are only a pipeline bootstrap corpus, not enough data to create a useful general-purpose assistant. A successful 100 MB checkpoint proves the model has been trained and exported at the target size; it does not prove conversational quality. The expanded corpus and longer run are still only a stronger experiment, not proof of assistant-level capability. Review the generated evaluation report, track held-out loss, add much larger independently reviewed dialogue and instruction datasets, and profile memory/latency before calling it a usable chatbot. Project Gutenberg asks automated bulk retrieval to use mirrors and warns non-US users to check local copyright law. Native C++ Transformer inference and Android JNI loading remain unfinished; the current Android app still uses its existing small RNN path.

