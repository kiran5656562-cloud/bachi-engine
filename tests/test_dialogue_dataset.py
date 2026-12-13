#!/usr/bin/env python3
"""Tests that dialogue examples are paired and split per subject domain."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.prepare_dialogue_dataset import read_pairs, split_pairs


def test_pairs_are_parsed_and_domains_are_stratified():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "dialogue_science.txt").write_text(
            "Bachi is a helpful learning assistant.\n"
            "When unsure, it should say so.\n\n"
            "User: Q1?\nBachi: A1.\n\n"
            "User: Q2?\nBachi: A2.\n\n"
            "User: Q3?\nBachi: A3.\n",
            encoding="utf-8",
        )
        (root / "dialogue_math.txt").write_text(
            "User: M1?\nBachi: N1.\n\nUser: M2?\nBachi: N2.\n",
            encoding="utf-8",
        )
        domains = read_pairs(root)
        assert len(domains["dialogue_science"]) == 3
        assert len(domains["dialogue_math"]) == 2

        train, valid, counts = split_pairs(domains, 0.2, 123)
        assert counts["dialogue_science"]["validation_pairs"] == 1
        assert counts["dialogue_math"]["validation_pairs"] == 1
        assert len(train) == 3
        assert len(valid) == 2
        assert not set(train).intersection(valid)


if __name__ == "__main__":
    test_pairs_are_parsed_and_domains_are_stratified()
    print("Dialogue dataset tests passed.")
