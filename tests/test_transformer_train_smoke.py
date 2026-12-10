#!/usr/bin/env python3
"""Tiny real optimizer-step smoke test for the from-scratch trainer."""
from __future__ import annotations
from pathlib import Path
import subprocess
import sys
import tempfile
import torch


def main():
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        train = root / "train.ids"
        valid = root / "validation.ids"
        # Deterministic synthetic token stream; keeps this a plumbing test,
        # not a claim about language quality or a real trained chatbot.
        values = torch.arange(0, 512, dtype=torch.int16) % 300
        train.write_bytes(values.numpy().astype("<u2", copy=False).tobytes())
        valid.write_bytes(values[:256].numpy().astype("<u2", copy=False).tobytes())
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
        assert weights.is_file() and resume.is_file()
        state = torch.load(weights, map_location="cpu", weights_only=True)
        assert state and all(torch.isfinite(t).all() for t in state.values())
        training_state = torch.load(resume, map_location="cpu", weights_only=False)
        assert training_state["step"] == 2
        assert training_state["epoch"] == 1
    print("trainer optimizer/checkpoint smoke test passed")


if __name__ == "__main__":
    main()
