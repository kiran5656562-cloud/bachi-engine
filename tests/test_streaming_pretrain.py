#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "input"
        output = root / "output"
        source.mkdir()
        paragraph = ("Bachi learns language by predicting the next token. " * 80) + "\n"
        (source / "book-one.txt").write_text(paragraph, encoding="utf-8")
        (source / "book-two.txt").write_text(
            ("A second independent document keeps validation separate. " * 80) + "\n",
            encoding="utf-8")
        subprocess.run([
            sys.executable, str(repo / "tools/prepare_streaming_pretrain.py"),
            "--input-dir", str(source), "--output-dir", str(output),
            "--vocab-size", "260", "--sample-bytes-per-document", "1024",
            "--seed", "7"
        ], check=True, cwd=repo)
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["objective"] == "next_token_prediction"
        assert manifest["training_tokens"] >= 129
        assert manifest["validation_tokens"] >= 129
        assert set(manifest["training_documents"]).isdisjoint(manifest["validation_documents"])
        assert (output / "train.ids").stat().st_size == manifest["training_tokens"] * 2
        assert (output / "validation.ids").stat().st_size == manifest["validation_tokens"] * 2
        tokenizer = json.loads((output / "tokenizer.json").read_text(encoding="utf-8"))
        assert tokenizer["metadata"]["vocab_size"] <= 260
        assert tokenizer["metadata"]["merge_count"] == len(tokenizer["merges"])
    print("streaming pretraining corpus test passed")


if __name__ == "__main__":
    main()
