# 100 MB model target

The requested Bachi checkpoint target is **100,000,000 decimal bytes** of actual float32 trainable weights (not 100 MiB, padding, or placeholder values).

## Current RNN sizing

The current Elman RNN stores:

    parameters = 2 * vocabulary * hidden
               + hidden * hidden
               + 2 * hidden + vocabulary

At vocabulary 8192, the closest configuration not exceeding 100,000,000 weight bytes is hidden size 1404:

- 24,985,352 trainable parameters
- 99,941,408 bytes of float32 weights (99.94 decimal MB)
- about 95.31 MiB on disk, before the checkpoint header

Run the reproducible sizing calculation:

    python3 tools/plan_rnn_size.py --target-mb 100 --vocab 8192

The script reports a size plan only. It does **not** initialize, train, or certify a checkpoint.

## Why training has not been switched to this profile

The current trainer is a dense Elman RNN trained with backpropagation through time. At vocabulary 8192 and hidden size 1404, its vocabulary projection and recurrent operations require roughly 25 million multiply-accumulates per token. The starter corpus contains only about 375,000 encoded tokens and is literary prose, not a broad conversational dataset. Running the 100 MB configuration over that corpus for multiple epochs would be an expensive experiment with poor expected conversational value.

The existing 5 GiB trainer memory guard is not a runtime guarantee. A memory-safe run can still exceed the available CPU time by a wide margin. Do not launch a long training job merely because the checkpoint fits the file-size limit.

## Required next engineering milestone

Before claiming a 100 MB trained chatbot, replace the dense Elman RNN training path with a more scalable architecture and matching inference implementation, acquire a much larger, diverse, permission-audited conversational/text corpus, and demonstrate:

1. successful training from random initialization;
2. a real checkpoint close to the target size;
3. held-out validation improvement;
4. non-repetitive generation tests;
5. measured peak RAM and Android inference latency.

A checkpoint size is a storage target, not a measure of intelligence. The current starter checkpoint remains a small smoke-test baseline.
