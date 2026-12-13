#!/usr/bin/env python3
"""Check the compact-vocabulary profile still stores about 100 MB of real weights."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from tools.transformer_train import BachiTransformer, tensor_bytes


def main():
    model = BachiTransformer(vocab=512, width=824, layers=3, heads=8, context=128)
    size = tensor_bytes(model)
    assert 100_000_000 <= size <= 101_000_000, size
    with torch.no_grad():
        logits = model(torch.tensor([[1, 2, 3, 4]], dtype=torch.long))
    assert logits.shape == (1, 4, 512)
    assert torch.isfinite(logits).all()
    print(f"100 MB profile passed: params={sum(p.numel() for p in model.parameters())}, bytes={size}")


if __name__ == "__main__":
    main()
