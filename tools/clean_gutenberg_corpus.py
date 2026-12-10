#!/usr/bin/env python3
"""Remove Project Gutenberg boilerplate and exact repeated paragraphs, preserving order."""
from __future__ import annotations
import argparse
import hashlib
import re
from pathlib import Path

def clean(source: Path, output: Path) -> tuple[int, int, int]:
    text = source.read_text(encoding="utf-8-sig")
    # Keep the actual book text between Gutenberg's standard boundary markers.
    text = re.sub(r"(?is)^.*?\\*\\*\\*\\s*START OF (?:THE |THIS )?PROJECT GUTENBERG.*?\\*\\*\\*\\s*", "", text)
    text = re.sub(r"(?is)\\*\\*\\*\\s*END OF (?:THE |THIS )?PROJECT GUTENBERG.*$", "", text)
    paragraphs = [re.sub(r"\\s+", " ", p).strip() for p in re.split(r"\\n\\s*\\n", text) if p.strip()]
    seen: set[str] = set()
    unique: list[str] = []
    removed = 0
    for p in paragraphs:
        key = hashlib.sha256(p.casefold().encode("utf-8")).hexdigest()
        if key in seen:
            removed += 1
            continue
        seen.add(key)
        unique.append(p)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\\n\\n".join(unique) + "\\n", encoding="utf-8")
    return len(paragraphs), len(unique), removed

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    total, unique, removed = clean(args.source, args.output)
    print(f"paragraphs_before_cleaning: {total}")
    print(f"paragraphs_after_cleaning: {unique}")
    print(f"exact_duplicates_removed: {removed}")
    return 0 if unique >= 10 else 1

if __name__ == "__main__":
    raise SystemExit(main())
