#!/usr/bin/env python3
"""Build a dialogue-only, example-stratified dataset for Bachi.

Each User:/Bachi: pair is split independently inside its subject document.
This keeps validation focused on assistant responses instead of book-language
prediction, and prevents near-duplicate variants from crossing the split.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.prepare_transformer_data import train_bpe, encode, write_ids


def read_pairs(root: Path) -> dict[str, list[str]]:
    domains: dict[str, list[str]] = {}
    for path in sorted(root.rglob("dialogue_*.txt")):
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        pairs: list[str] = []
        # Corpus files begin with assistant-behaviour guidance. Ignore that
        # preamble, but remain strict once the first User:/Bachi: pair starts.
        i = 0
        while i < len(lines) and not lines[i].startswith("User:"):
            i += 1
        if i == len(lines):
            raise ValueError(f"{path}: no User:/Bachi: dialogue pairs found")
        while i < len(lines):
            if not lines[i].startswith("User:"):
                raise ValueError(f"{path}: expected User: at line {i + 1}")
            if i + 1 >= len(lines) or not lines[i + 1].startswith("Bachi:"):
                raise ValueError(f"{path}: expected Bachi: after User: at line {i + 1}")
            pairs.append(lines[i] + "\n" + lines[i + 1] + "\n")
            i += 2
        if pairs:
            domains[path.stem] = pairs
    if len(domains) < 2:
        raise ValueError("expected at least two dialogue_*.txt domain files")
    return domains


def split_pairs(domains: dict[str, list[str]], validation_fraction: float,
                seed: int) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    rng = random.Random(seed)
    training: list[str] = []
    validation: list[str] = []
    counts = {}
    for domain, pairs in sorted(domains.items()):
        shuffled = list(pairs)
        rng.shuffle(shuffled)
        nval = max(1, min(len(shuffled) - 1, round(len(shuffled) * validation_fraction)))
        validation.extend(shuffled[:nval])
        training.extend(shuffled[nval:])
        counts[domain] = {
            "total_pairs": len(pairs),
            "train_pairs": len(pairs) - nval,
            "validation_pairs": nval,
        }
    return training, validation, counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--validation-fraction", type=float, default=0.1)
    ap.add_argument("--dialogue-bpe-repeat", type=int, default=8)
    ap.add_argument("--dialogue-train-repeat", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    if not 256 < args.vocab_size <= 8192:
        ap.error("vocab-size must be between 257 and 8192")
    if not 0.05 <= args.validation_fraction <= 0.4:
        ap.error("validation-fraction must be between 0.05 and 0.4")
    if min(args.dialogue_bpe_repeat, args.dialogue_train_repeat) < 1:
        ap.error("repeat values must be at least one")

    domains = read_pairs(args.input_dir)
    training, validation, split_counts = split_pairs(
        domains, args.validation_fraction, args.seed
    )

    tokenizer_texts = []
    for example in training:
        tokenizer_texts.extend([example] * args.dialogue_bpe_repeat)
    merges, actual_vocab = train_bpe(tokenizer_texts, args.vocab_size)

    train_ids: list[int] = []
    for example in training:
        ids = encode(example + "\n", merges)
        train_ids.extend(ids * args.dialogue_train_repeat)
    valid_ids = [token for example in validation for token in encode(example + "\n", merges)]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_ids(args.output_dir / "train.ids", train_ids)
    write_ids(args.output_dir / "validation.ids", valid_ids)
    metadata = {
        "format": "uint16-le-token-ids",
        "tokenizer": "byte-pair-encoding",
        "dataset": "dialogue_only_stratified_by_domain",
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size": actual_vocab,
        "merge_count": len(merges),
        "dialogue_bpe_repeat": args.dialogue_bpe_repeat,
        "dialogue_train_repeat": args.dialogue_train_repeat,
        "domain_splits": split_counts,
        "training_pairs": len(training),
        "validation_pairs": len(validation),
        "training_tokens": len(train_ids),
        "validation_tokens": len(valid_ids),
        "seed": args.seed,
    }
    (args.output_dir / "tokenizer.json").write_text(
        json.dumps({"metadata": metadata, "merges": merges}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metadata, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
