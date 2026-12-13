#!/usr/bin/env python3
"""Prepare answer-supervised dialogue examples with leakage-safe domain splits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.prepare_transformer_data import train_bpe, encode


def read_pairs(root: Path) -> dict[str, list[str]]:
    domains: dict[str, list[str]] = {}
    for path in sorted(root.rglob("dialogue_*.txt")):
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        pairs: list[str] = []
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


def _group_key(pair: str) -> str:
    answer = pair.split("\n", 1)[1].removeprefix("Bachi:").strip().lower()
    answer = answer.removeprefix("in simple words,").strip()
    return " ".join(answer.split())


def split_pairs(domains: dict[str, list[str]], validation_fraction: float,
                seed: int) -> tuple[list[str], list[str], dict[str, dict[str, int]]]:
    rng = random.Random(seed)
    training: list[str] = []
    validation: list[str] = []
    counts = {}
    for domain, pairs in sorted(domains.items()):
        groups: dict[str, list[str]] = {}
        for pair in pairs:
            groups.setdefault(_group_key(pair), []).append(pair)
        keys = sorted(groups)
        if len(keys) < 2:
            raise ValueError(f"{domain}: need at least two independent answer groups")
        rng.shuffle(keys)
        nval = max(1, min(len(keys) - 1, round(len(keys) * validation_fraction)))
        val_keys = set(keys[:nval])
        domain_train = [p for key, group in groups.items() if key not in val_keys for p in group]
        domain_valid = [p for key, group in groups.items() if key in val_keys for p in group]
        training.extend(domain_train)
        validation.extend(domain_valid)
        counts[domain] = {
            "total_pairs": len(pairs),
            "independent_answer_groups": len(groups),
            "train_pairs": len(domain_train),
            "validation_pairs": len(domain_valid),
            "validation_groups": nval,
        }
    return training, validation, counts


def encode_examples(pairs: list[str], merges: list[list[int]], context: int) -> list[dict]:
    result = []
    for pair in pairs:
        question, answer_line = pair.rstrip("\n").split("\n", 1)
        prefix = question + "\nBachi: "
        answer = answer_line.removeprefix("Bachi:").strip() + "\n"
        prefix_ids = encode(prefix, merges)
        answer_ids = encode(answer, merges)
        tokens = prefix_ids + answer_ids
        if len(tokens) < 2:
            raise ValueError("dialogue example encoded to fewer than two tokens")
        if len(tokens) > context + 1:
            raise ValueError(
                f"dialogue example is {len(tokens)} tokens; maximum is context+1={context + 1}: {question}"
            )
        result.append({"tokens": tokens, "answer_start": len(prefix_ids)})
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--validation-fraction", type=float, default=0.1)
    ap.add_argument("--dialogue-bpe-repeat", type=int, default=8)
    ap.add_argument("--dialogue-train-repeat", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261213)
    args = ap.parse_args()
    if not 256 < args.vocab_size <= 8192:
        ap.error("vocab-size must be between 257 and 8192")
    if args.context < 16:
        ap.error("context must be at least 16")
    if not 0.05 <= args.validation_fraction <= 0.4:
        ap.error("validation-fraction must be between 0.05 and 0.4")
    if min(args.dialogue_bpe_repeat, args.dialogue_train_repeat) < 1:
        ap.error("repeat values must be at least one")

    domains = read_pairs(args.input_dir)
    training, validation, split_counts = split_pairs(domains, args.validation_fraction, args.seed)
    tokenizer_texts = []
    for example in training:
        tokenizer_texts.extend([example] * args.dialogue_bpe_repeat)
    merges, actual_vocab = train_bpe(tokenizer_texts, args.vocab_size)

    train_examples = encode_examples(training, merges, args.context) * args.dialogue_train_repeat
    valid_examples = encode_examples(validation, merges, args.context)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, examples in (("train", train_examples), ("validation", valid_examples)):
        (args.output_dir / f"{name}.examples.json").write_text(
            json.dumps(examples, separators=(",", ":")) + "\n", encoding="utf-8"
        )
    metadata = {
        "format": "answer_supervised_token_examples",
        "tokenizer": "byte-pair-encoding",
        "dataset": "dialogue_only_grouped_by_normalized_answer",
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size": actual_vocab,
        "merge_count": len(merges),
        "dialogue_bpe_repeat": args.dialogue_bpe_repeat,
        "dialogue_train_repeat": args.dialogue_train_repeat,
        "domain_splits": split_counts,
        "training_pairs_before_repeat": len(training),
        "validation_pairs": len(validation),
        "training_examples_after_repeat": len(train_examples),
        "validation_examples": len(valid_examples),
        "training_answer_tokens": sum(len(x["tokens"]) - x["answer_start"] for x in train_examples),
        "validation_answer_tokens": sum(len(x["tokens"]) - x["answer_start"] for x in valid_examples),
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
