#!/usr/bin/env python3
"""Prepare a small deterministic byte-pair corpus for Bachi's Transformer.

Only caller-supplied UTF-8 text files are consumed. Documents are split before
BPE training to avoid validation leakage. Output token IDs are uint16 LE.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import struct


def is_dialogue_document(name: str) -> bool:
    path = Path(name)
    return "dialogue" in path.parts or path.name.startswith("dialogue_")


def load_documents(root: Path) -> list[tuple[str, str]]:
    docs = []
    for path in sorted(root.rglob("*.txt")):
        raw = path.read_text(encoding="utf-8", errors="strict").replace("\r\n", "\n")
        relative = str(path.relative_to(root))
        if is_dialogue_document(relative):
            # Preserve the exact User:/Bachi: line structure used by app prompts.
            text = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
        else:
            text = " ".join(raw.split())
        if text:
            docs.append((relative, text))
    if len(docs) < 2:
        raise ValueError("provide at least two non-empty .txt documents")
    return docs


def build_training_ids(training: list[tuple[str, str]],
                       merges: list[tuple[int, int]],
                       dialogue_repeat: int) -> list[int]:
    if dialogue_repeat < 1:
        raise ValueError("dialogue_repeat must be at least one")
    ids: list[int] = []
    for name, text in training:
        document_ids = encode(text + "\n\n", merges)
        repeats = dialogue_repeat if is_dialogue_document(name) else 1
        ids.extend(document_ids * repeats)
    return ids


def train_bpe(texts: list[str], vocab_size: int):
    # Byte alphabet guarantees lossless UTF-8 reconstruction.
    sequences = [[b for b in text.encode("utf-8")] for text in texts]
    merges: list[tuple[int, int]] = []
    next_id = 256
    while next_id < vocab_size:
        counts: Counter[tuple[int, int]] = Counter()
        for seq in sequences:
            counts.update(zip(seq, seq[1:]))
        if not counts:
            break
        pair, frequency = counts.most_common(1)[0]
        if frequency < 2:
            break
        a, b = pair
        for i, seq in enumerate(sequences):
            out, j = [], 0
            while j < len(seq):
                if j + 1 < len(seq) and seq[j] == a and seq[j + 1] == b:
                    out.append(next_id)
                    j += 2
                else:
                    out.append(seq[j])
                    j += 1
            sequences[i] = out
        merges.append(pair)
        next_id += 1
    return merges, next_id


def encode(text: str, merges: list[tuple[int, int]]) -> list[int]:
    ids = list(text.encode("utf-8"))
    for new_id, (a, b) in enumerate(merges, start=256):
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def write_ids(path: Path, ids: list[int]) -> None:
    if not ids or max(ids) > 65535:
        raise ValueError("token IDs must be non-empty uint16 values")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for token in ids:
            f.write(struct.pack("<H", token))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=8192)
    ap.add_argument("--validation-fraction", type=float, default=0.1)
    ap.add_argument("--dialogue-bpe-repeat", type=int, default=1,
                    help="weight dialogue documents while learning BPE merges")
    ap.add_argument("--dialogue-train-repeat", type=int, default=1,
                    help="repeat training dialogue documents without duplicating validation data")
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()
    if not 256 < args.vocab_size <= 8192:
        ap.error("vocab-size must be between 257 and 8192")
    if not 0.05 <= args.validation_fraction <= 0.4:
        ap.error("validation-fraction must be between 0.05 and 0.4")

    if args.dialogue_bpe_repeat < 1 or args.dialogue_train_repeat < 1:
        ap.error("dialogue repeat values must be at least one")

    docs = load_documents(args.input_dir)
    random.Random(args.seed).shuffle(docs)
    nval = max(1, min(len(docs) - 1, round(len(docs) * args.validation_fraction)))
    validation, training = docs[:nval], docs[nval:]

    # Give conversation formatting and common assistant vocabulary a fair share
    # of tokenizer merges, while keeping held-out documents completely separate.
    tokenizer_texts = []
    for name, text in training:
        repeats = args.dialogue_bpe_repeat if is_dialogue_document(name) else 1
        tokenizer_texts.extend([text] * repeats)
    merges, actual_vocab = train_bpe(tokenizer_texts, args.vocab_size)
    train_ids = build_training_ids(training, merges, args.dialogue_train_repeat)
    valid_ids = [token for _, t in validation for token in encode(t + "\n\n", merges)]
    write_ids(args.output_dir / "train.ids", train_ids)
    write_ids(args.output_dir / "validation.ids", valid_ids)
    metadata = {
        "format": "uint16-le-token-ids",
        "tokenizer": "byte-pair-encoding",
        "base_alphabet": "all 256 byte values",
        "requested_vocab_size": args.vocab_size,
        "actual_vocab_size": actual_vocab,
        "merge_count": len(merges),
        "dialogue_bpe_repeat": args.dialogue_bpe_repeat,
        "dialogue_train_repeat": args.dialogue_train_repeat,
        "training_documents": [p for p, _ in training],
        "validation_documents": [p for p, _ in validation],
        "training_tokens": len(train_ids),
        "validation_tokens": len(valid_ids),
        "seed": args.seed,
    }
    (args.output_dir / "tokenizer.json").write_text(
        json.dumps({"metadata": metadata, "merges": merges}, indent=2) + "\n",
        encoding="utf-8")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
