#!/usr/bin/env python3
"""Convert Bachi Transformer tokenizer.json into the native BCHBPE1 format."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import zlib


def export_tokenizer(source: Path, destination: Path) -> dict:
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("merges"), list):
        raise ValueError("tokenizer JSON must contain a merges array")
    merges = data["merges"]
    vocab_size = 256 + len(merges)
    if not 256 <= vocab_size <= 8192:
        raise ValueError("native BPE vocabulary must be between 256 and 8192 tokens")
    out = bytearray(b"BCHBPE1\0")
    out += struct.pack("<IIII", 1, vocab_size, len(merges), 1)
    for index, pair in enumerate(merges):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError(f"merge {index} must be a two-element array")
        left, right = pair
        expected_id = 256 + index
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in pair):
            raise ValueError(f"merge {index} IDs must be integers")
        if left < 0 or right < 0 or left >= expected_id or right >= expected_id:
            raise ValueError(f"merge {index} references a token not yet defined")
        out += struct.pack("<III", left, right, expected_id)
    out += struct.pack("<I", zlib.crc32(out) & 0xffffffff)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_name(destination.name + ".tmp")
    tmp.write_bytes(out)
    tmp.replace(destination)
    return {"vocabulary_size": vocab_size, "merge_count": len(merges),
            "bytes": len(out), "crc32": f"{zlib.crc32(out[:-4]) & 0xffffffff:08x}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(export_tokenizer(args.tokenizer, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
