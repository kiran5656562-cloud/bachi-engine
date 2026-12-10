# M7 — Recurrent Neural Network Baseline

Bachi Engine now includes a small Elman recurrent language model trained from random initialization. It uses a learned token embedding, recurrent hidden-state matrix, tanh activation, vocabulary projection, backpropagation through time (BPTT), gradient clipping, and AdamW.

## Train from a UTF-8 corpus

```bash
./bachi_rnn_train corpus.txt tokenizer.bpe model.brnn 512 32 3
```

Arguments after the three paths are vocabulary limit, hidden width, and epoch count. The corpus is limited to 16 MiB. No pretrained weights or external inference runtime are used.

## Generate text

```bash
./bachi_rnn_generate tokenizer.bpe model.brnn "Hello Bachi" 64
```

Generation uses greedy next-token selection and is limited to 512 tokens by the CLI.

## Checkpoint format

The `.brnn` file stores the model dimensions and float32 weights in a versioned binary format with CRC32 corruption detection. Optimizer state is not stored, so loading a checkpoint is for inference rather than exact training resume.

## Limitations

This is a small experimental baseline, not a ChatGPT-scale model. Its quality depends heavily on the size and quality of the training corpus. It is not the M4 hybrid attention architecture, and the hybrid architecture does not yet have a complete end-to-end training pipeline. Android can load a matching `.bpe` and `.brnn` pair through JNI; the bundled seed model is only a pipeline demonstration and should not be expected to answer arbitrary questions reliably.
