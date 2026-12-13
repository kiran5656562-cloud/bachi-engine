#!/usr/bin/env python3
"""Regression tests for answer-only supervised Transformer batches."""
import sys
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.transformer_train import masked_cross_entropy, supervised_batches


def test_only_answer_tokens_contribute_to_loss():
    examples = [{"tokens": [10, 11, 12, 13, 14], "answer_start": 3}]
    x, y = next(supervised_batches(examples, 8, 1, torch.device("cpu"), shuffle=False))
    assert x.tolist() == [[10, 11, 12, 13]]
    assert y.tolist() == [[-100, -100, 13, 14]]
    logits = torch.zeros((1, 4, 32), requires_grad=True)
    loss = masked_cross_entropy(logits, y)
    assert abs(float(loss) - torch.log(torch.tensor(32.0)).item()) < 1e-5
    loss.backward()
    assert torch.count_nonzero(logits.grad[0, :2]).item() == 0
    assert torch.count_nonzero(logits.grad[0, 2:]).item() > 0


def test_batch_padding_is_ignored():
    examples = [
        {"tokens": [1, 2, 3, 4], "answer_start": 2},
        {"tokens": [5, 6, 7, 8, 9, 10], "answer_start": 3},
    ]
    x, y = next(supervised_batches(examples, 8, 2, torch.device("cpu"), shuffle=False))
    assert x.shape == (2, 5)
    assert y[0, 3:].tolist() == [-100, -100]
    assert y[1].tolist() == [-100, -100, 8, 9, 10]


if __name__ == "__main__":
    test_only_answer_tokens_contribute_to_loss()
    test_batch_padding_is_ignored()
    print("Answer-supervised training tests passed.")
