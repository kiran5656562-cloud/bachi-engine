# RNN checkpoint capacity\n\nThe RNN implementation accepts hidden dimensions up to 4096 and the checkpoint container limit is 384 MiB. Capacity is not evidence that a model has been trained or that it can generate useful conversation.\n\nSee [100MB_MODEL_TARGET.md](100MB_MODEL_TARGET.md) for the current 100 MB target, exact sizing profile, compute warning, and training requirements.\n

The RNN implementation now accepts hidden dimensions up to 4096 and tensor allocations up to 67,108,864 float32 elements. The checkpoint container limit is 384 MiB.

This is a capacity change, not evidence that a large model has been trained. The current Android workflow still uses a small configuration and the seed corpus is not large enough to teach broad English conversation.

## Approximate parameter and checkpoint size

For this Elman RNN, the stored parameter count is:

    parameters = 2 * vocabulary_size * hidden_size
               + hidden_size * hidden_size
               + 2 * hidden_size + vocabulary_size

The checkpoint stores float32 values, so approximate weight bytes are parameters multiplied by four, plus a small header and checksum.

For example, vocabulary 8192 and hidden size 3500 gives roughly 69.6 million parameters (about 278 MB in decimal units). Actual tokenizer vocabulary must match the model vocabulary; the trainer does not fabricate unused tokens to reach a file-size target.

## Important memory warning

Training uses backpropagation through time and AdamW moment tensors. Peak RAM is several times the checkpoint size and grows with vocabulary and hidden size. Do not select the largest configuration blindly, especially on a 4 GB phone. Train on a suitable machine/CI runner, measure peak memory, then test quantization or memory-mapped inference before bundling a large model into Android.

A 300 MB checkpoint is a storage target, not a quality guarantee. Quality depends on a sufficiently large, diverse, correctly prepared corpus and many successful training updates. The current small seed corpus is only a smoke-test corpus.