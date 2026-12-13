#!/usr/bin/env python3
"""Tiny real optimizer-step smoke test for the from-scratch trainer."""
from __future__ import annotations
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import torch


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        train = root / "train.ids"
        valid = root / "validation.ids"
        # Deterministic synthetic stream; plumbing test, not language training.
        values = [i % 300 for i in range(512)]
        train.write_bytes(struct.pack("<" + "H" * len(values), *values))
        valid_values = values[:256]
        valid.write_bytes(struct.pack("<" + "H" * len(valid_values), *valid_values))
        output = root / "smoke-model"
        subprocess.run([
            sys.executable, str(Path(__file__).resolve().parents[1] / "tools/transformer_train.py"),
            "--train-ids", str(train), "--validation-ids", str(valid),
            "--output", str(output), "--vocab", "300", "--width", "32",
            "--layers", "2", "--heads", "4", "--context", "16",
            "--epochs", "1", "--batch-size", "2", "--max-steps", "2"
        ], check=True, capture_output=True, text=True)
        weights = output.with_suffix(".weights.pt")
        resume = output.with_suffix(".resume.pt")
        best = output.with_suffix(".best.weights.pt")
        assert weights.is_file() and resume.is_file() and best.is_file()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        assert state and all(torch.isfinite(t).all() for t in state.values())
        training_state = torch.load(resume, map_location="cpu", weights_only=False)
        assert training_state["step"] == 2
        assert training_state["epoch"] == 1
    print("trainer optimizer/checkpoint smoke test passed")


if __name__ == "__main__":
    main()
