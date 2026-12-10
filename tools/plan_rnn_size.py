#!/usr/bin/env python3
"""Plan a genuine float32 Bachi RNN checkpoint size; this does not train weights."""
import argparse
import json
import math
import sys

def parameters(vocab: int, hidden: int) -> int:
    return 2 * vocab * hidden + hidden * hidden + 2 * hidden + vocab

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-mb", type=float, default=100.0,
                        help="decimal megabytes of float32 weights (default: 100)")
    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--max-hidden", type=int, default=4096)
    args = parser.parse_args()
    if not math.isfinite(args.target_mb) or args.target_mb <= 0:
        parser.error("--target-mb must be positive")
    if not 256 <= args.vocab <= 8192 or args.max_hidden < 1:
        parser.error("vocab must be 256..8192 and max-hidden must be positive")

    target_bytes = round(args.target_mb * 1_000_000)
    target_params = target_bytes // 4
    candidates = []
    for hidden in range(1, args.max_hidden + 1):
        count = parameters(args.vocab, hidden)
        size = count * 4
        if size <= target_bytes:
            candidates.append((target_bytes - size, hidden, count, size))
    if not candidates:
        print("No model configuration fits the target under max-hidden.", file=sys.stderr)
        return 2
    _, hidden, count, size = min(candidates)
    # Conservative approximation matching the trainer's five parameter-sized
    # arrays (weights, gradients, and Adam moments) plus bounded BPTT buffers.
    activation_bytes = 2 * 65 * (args.vocab + hidden) * 4
    estimated_peak = count * 5 * 4 + activation_bytes
    # Dense Elman RNN multiply-add estimate per token: recurrent, embedding,
    # and vocabulary projection. This is a rough workload indicator, not a
    # wall-clock prediction.
    macs_per_token = hidden * hidden + 2 * args.vocab * hidden
    result = {
        "status": "size_plan_only_not_trained",
        "format": "float32",
        "target_decimal_bytes": target_bytes,
        "target_mb": args.target_mb,
        "vocabulary": args.vocab,
        "hidden_size": hidden,
        "trainable_parameters": count,
        "checkpoint_weight_bytes": size,
        "checkpoint_decimal_mb": size / 1_000_000,
        "checkpoint_mib": size / (1024 * 1024),
        "unused_target_bytes": target_bytes - size,
        "estimated_training_peak_bytes": estimated_peak,
        "estimated_training_peak_mib": estimated_peak / (1024 * 1024),
        "approx_multiply_accumulates_per_token": macs_per_token,
        "warning": "A size plan is not a trained checkpoint or a quality guarantee."
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
