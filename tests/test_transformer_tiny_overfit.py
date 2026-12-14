#!/usr/bin/env python3
"""Fast CPU diagnostics for the from-scratch Transformer training path."""
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.transformer_train import (
    BachiTransformer,
    masked_cross_entropy,
    supervised_batches,
)


def main() -> None:
    torch.manual_seed(7)
    device = torch.device("cpu")
    model = BachiTransformer(vocab=32, width=16, layers=1, heads=2, context=16)
    examples = [
        {"tokens": [1, 2, 3, 4], "answer_start": 2},
        {"tokens": [5, 6, 7, 8], "answer_start": 2},
        {"tokens": [9, 10, 11, 12], "answer_start": 2},
        {"tokens": [13, 14, 15, 16], "answer_start": 2},
    ]
    x, y = next(supervised_batches(examples, 16, 4, device, shuffle=False))
    assert y.tolist() == [[-100, 3, 4], [-100, 7, 8],
                          [-100, 11, 12], [-100, 15, 16]]

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02, weight_decay=0.0)
    model.train()
    with torch.no_grad():
        initial = float(masked_cross_entropy(model(x), y))
    for _ in range(120):
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = masked_cross_entropy(logits, y)
        if not torch.isfinite(loss):
            raise AssertionError("training loss became non-finite")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            raise AssertionError("gradient norm became non-finite")
        optimizer.step()

    model.eval()
    with torch.no_grad():
        final = float(masked_cross_entropy(model(x), y))
    if not final < initial * 0.20:
        raise AssertionError(
            f"tiny-set overfit diagnostic failed: initial={initial:.4f}, final={final:.4f}"
        )
    print(
        "tiny-set overfit diagnostic passed: "
        f"initial_loss={initial:.4f}, final_loss={final:.4f}"
    )


if __name__ == "__main__":
    main()
