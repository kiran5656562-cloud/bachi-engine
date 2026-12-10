#!/usr/bin/env python3
"""Audit and split a UTF-8 text corpus without silently padding or rewriting it.

Usage:
  python3 tools/audit_corpus.py corpus.txt --metadata corpus-metadata.json --out-dir build/corpus

Metadata must identify the source and its licence. This tool records declarations;
it does not independently verify copyright or licence claims.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

REQUIRED_METADATA = ("title", "source", "license", "attribution")


def load_metadata(path: Path) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in REQUIRED_METADATA if not isinstance(data.get(key), str) or not data[key].strip()]
    if missing:
        raise ValueError("metadata is missing non-empty fields: " + ", ".join(missing))
    return {key: data[key].strip() for key in REQUIRED_METADATA}


def paragraphs_from(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def audit(source: Path, metadata_path: Path, out_dir: Path) -> dict:
    raw = source.read_bytes()
    if not raw:
        raise ValueError("corpus is empty")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(f"corpus is not valid UTF-8: {exc}") from exc
    if "\x00" in text:
        raise ValueError("corpus contains NUL bytes")

    metadata = load_metadata(metadata_path)
    paragraphs = paragraphs_from(text)
    if len(paragraphs) < 10:
        raise ValueError(f"need at least 10 non-empty paragraphs for a useful split; found {len(paragraphs)}")

    seen: set[str] = set()
    unique: list[str] = []
    duplicates = 0
    for paragraph in paragraphs:
        key = hashlib.sha256(paragraph.encode("utf-8")).hexdigest()
        if key in seen:
            duplicates += 1
        else:
            seen.add(key)
            unique.append(paragraph)
    duplicate_rate = duplicates / len(paragraphs)
    if duplicate_rate > 0.05:
        raise ValueError(f"{duplicates}/{len(paragraphs)} paragraphs are exact duplicates ({duplicate_rate:.1%}); clean the source first")
    if len(unique) < 10:
        raise ValueError("fewer than 10 unique paragraphs remain")

    # Stable hash ordering makes the holdout reproducible and avoids adjacent
    # source paragraphs leaking across the train/validation boundary.
    ordered = sorted(unique, key=lambda p: hashlib.sha256(("bachi-split-v1\0" + p).encode("utf-8")).digest())
    validation_count = max(1, round(len(ordered) * 0.10))
    validation = ordered[:validation_count]
    training = ordered[validation_count:]
    if not training or set(training).intersection(validation):
        raise ValueError("internal split validation failed")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.txt"
    valid_path = out_dir / "validation.txt"
    train_path.write_text("\n\n".join(training) + "\n", encoding="utf-8")
    valid_path.write_text("\n\n".join(validation) + "\n", encoding="utf-8")

    words = re.findall(r"[^\W_]+(?:['’-][^\W_]+)*", text, flags=re.UNICODE)
    manifest = {
        "format": "bachi-corpus-split-v1",
        "source_file": source.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "source_bytes": len(raw),
        "paragraphs_total": len(paragraphs),
        "paragraphs_exact_duplicates": duplicates,
        "paragraphs_unique": len(unique),
        "training_paragraphs": len(training),
        "validation_paragraphs": len(validation),
        "word_tokens_approx": len(words),
        "unique_word_types_approx": len({w.casefold() for w in words}),
        "metadata": metadata,
        "warning": "Licence and attribution are user-supplied declarations, not independently verified.",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("--metadata", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.corpus, args.metadata, args.out_dir)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"Corpus audit failed: {exc}", file=sys.stderr)
        return 1
    for key in ("source_bytes", "paragraphs_total", "paragraphs_exact_duplicates",
                "paragraphs_unique", "training_paragraphs", "validation_paragraphs",
                "word_tokens_approx", "unique_word_types_approx"):
        print(f"{key}: {report[key]}")
    print(f"Outputs: {args.out_dir / 'train.txt'}, {args.out_dir / 'validation.txt'}, {args.out_dir / 'manifest.json'}")
    print("Note: a clean audit does not prove the text is high quality or correctly licensed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
