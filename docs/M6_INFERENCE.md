# M6 — CPU inference runtime

M6 adds a self-contained C++20 generation runtime for the model format implemented at M5: TinyBigramModel checkpoints (.bmdl) paired with the matching byte-level BPE vocabulary (.bpe).

## Runtime API
- InferenceEngine::load loads both files into temporary candidates, validates both formats and requires exact vocabulary-size agreement before replacing the active runtime.
- generate preserves the prompt and appends decoded generated tokens. The output argument is unchanged on failure.
- Supports greedy decoding (temperature 0), temperature sampling, top-k, nucleus top-p, repetition penalty and deterministic seeded sampling.
- Generation is bounded to 1–4096 new tokens; prompts are bounded to 4096 encoded tokens.
- No network, external inference runtime or pretrained data is used.

## CLI
After building, run:

    bachi_generate tokenizer.bpe model.bmdl "Your prompt" 64 0.8 12345

Arguments after the prompt are optional: maximum new tokens, temperature, and random seed. Temperature zero selects greedy decoding.

## Current model limitation
This runtime executes the M5 TinyBigramModel. It predicts from the latest token only; it does not execute the M4 hybrid attention/matrix-state mixer, does not maintain a transformer KV cache, and is not a ChatGPT-level assistant. M6 establishes model-loading and generation plumbing for the implemented checkpoint. Full-context hybrid-model inference requires a trained hybrid checkpoint format and learned hybrid model weights in a later architecture/training step.
