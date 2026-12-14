#!/usr/bin/env python3
"""Prepare a document-split, bounded-memory next-token corpus for Bachi.

BPE is learned from a deterministic, bounded prefix sample of training
documents only. Full documents are then encoded one at a time and token IDs
are streamed to uint16 little-endian files; the full corpus is never joined
into one Python list. This starter tokenizer is intentionally capped at 512
tokens to match the current Android model loader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import struct
import sys
from pathlib import Path

from prepare_transformer_data import encode, is_dialogue_document, train_bpe


def read_text(path: Path) -> str:
    raw = path.read_text(encoding="utf-8", errors="strict").replace("\r\n", "\n")
    if is_dialogue_document(str(path)):
        return "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    return " ".join(raw.split())


def stream_ids(path: Path, documents: list[tuple[str, Path]], merges: list[tuple[int, int]]) -> int:
    count = 0
    buffer: list[int] = []
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as output:
        for _, source in documents:
            text = read_text(source)
            if not text:
                continue
            for token in encode(text + "\n\n", merges):
                if not 0 <= token <= 65535:
                    raise ValueError(f"token ID {token} does not fit uint16")
                buffer.append(token)
                if len(buffer) >= 32768:
                    output.write(struct.pack("<" + "H" * len(buffer), *buffer))
                    count += len(buffer)
                    buffer.clear()
        if buffer:
            output.write(struct.pack("<" + "H" * len(buffer), *buffer))
            count += len(buffer)
    return count


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--vocab-size", type=int, default=512)
    ap.add_argument("--validation-fraction", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=20261214)
    ap.add_argument("--sample-bytes-per-document", type=int, default=32768,
                    help="maximum UTF-8 bytes per training document used to learn BPE")
    args = ap.parse_args()
    if not 257 <= args.vocab_size <= 512:
        ap.error("vocab-size must be 257..512 for the current Android model")
    if not 0.05 <= args.validation_fraction <= 0.4:
        ap.error("validation-fraction must be 0.05..0.4")
    if args.sample_bytes_per_document < 1024:
        ap.error("sample-bytes-per-document must be at least 1024")

    paths = sorted(args.input_dir.rglob("*.txt"))
    docs = [(str(p.relative_to(args.input_dir)), p) for p in paths if read_text(p)]
    if len(docs) < 2:
        raise ValueError("need at least two non-empty text documents")
    random.Random(args.seed).shuffle(docs)
    nval = max(1, min(len(docs) - 1, round(len(docs) * args.validation_fraction)))
    validation, training = docs[:nval], docs[nval:]

    # BPE sees only training documents and a fixed-size sample from each.
    samples: list[str] = []
    sample_bytes = 0
    for _, path in training:
        sample = read_text(path).encode("utf-8")[:args.sample_bytes_per_document]
        if sample:
            samples.append(sample.decode("utf-8", errors="ignore"))
            sample_bytes += len(sample)
    merges, actual_vocab = train_bpe(samples, args.vocab_size)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_count = stream_ids(args.output_dir / "train.ids", training, merges)
    valid_count = stream_ids(args.output_dir / "validation.ids", validation, merges)
    if train_count < 129 or valid_count < 129:
        raise ValueError("train and validation streams must each contain at least context+1 tokens (129)")

    manifest = {
        "format": "bachi-streaming-corpus-v1",
        "objective": "next_token_prediction",
        "token_format": "uint16-le",
        "vocab_size": actual_vocab,
        "merge_count": len(merges),
        "seed": args.seed,
        "validation_fraction": args.validation_fraction,
        "sample_bytes_per_document": args.sample_bytes_per_document,
        "tokenizer_training_sample_bytes": sample_bytes,
        "training_documents": [name for name, _ in training],
        "validation_documents": [name for name, _ in validation],
        "training_tokens": train_count,
        "validation_tokens": valid_count,
        "warning": "This is a small public-domain starter corpus, not a broad web-scale language dataset. Verify each source's rights and notices before redistribution."
    }
    (args.output_dir / "tokenizer.json").write_text(
        json.dumps({"metadata": manifest, "merges": merges}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, UnicodeError, ValueError) as exc:
        print(f"streaming corpus preparation failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
