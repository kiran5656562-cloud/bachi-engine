#!/usr/bin/env python3
"""Validate JSON-to-native BPE binary serialization."""
from __future__ import annotations
import json
from pathlib import Path
import struct
import tempfile
import zlib
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.tokenizer_export_bpe import export_tokenizer


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        source, output = root / "tokenizer.json", root / "tokenizer.bpe"
        source.write_text(json.dumps({"merges": [[97, 98], [256, 99], [257, 100]]}), encoding="utf-8")
        meta = export_tokenizer(source, output)
        raw = output.read_bytes()
        assert raw[:8] == b"BCHBPE1\0"
        version, vocab, count, pretokenizer = struct.unpack_from("<IIII", raw, 8)
        assert (version, vocab, count, pretokenizer) == (1, 259, 3, 1)
        assert len(raw) == 8 + 16 + 3 * 12 + 4
        assert struct.unpack_from("<III", raw, 24) == (97, 98, 256)
        assert struct.unpack_from("<III", raw, 36) == (256, 99, 257)
        assert struct.unpack_from("<III", raw, 48) == (257, 100, 258)
        stored_crc, = struct.unpack_from("<I", raw, len(raw) - 4)
        assert stored_crc == zlib.crc32(raw[:-4]) & 0xffffffff
        assert meta["vocabulary_size"] == 259
    print("native BPE export tests passed")


if __name__ == "__main__":
    main()
