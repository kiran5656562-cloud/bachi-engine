#!/usr/bin/env python3
"""Tests for dialogue-aware formatting and balanced training-token construction."""
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.prepare_transformer_data import (
    build_training_ids,
    encode,
    load_documents,
)


def test_dialogue_line_structure_is_preserved():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        dialogue = root / "dialogue" / "dialogue_science.txt"
        dialogue.parent.mkdir(parents=True)
        dialogue.write_text("User: What is gravity?\nBachi: Gravity pulls objects.\n", encoding="utf-8")
        book = root / "book.txt"
        book.write_text("A sentence on one line.\nA second sentence.", encoding="utf-8")

        docs = dict(load_documents(root))
        assert "User: What is gravity?\nBachi: Gravity pulls objects." == docs["dialogue/dialogue_science.txt"]
        assert docs["book.txt"] == "A sentence on one line. A second sentence."


def test_dialogue_repeat_weights_only_training_dialogue():
    dialogue = ("dialogue/dialogue_science.txt", "User: What is gravity?\nBachi: Gravity pulls objects.")
    book = ("book.txt", "A book sentence.")
    merges = []
    dialogue_ids = encode(dialogue[1] + "\n\n", merges)
    book_ids = encode(book[1] + "\n\n", merges)

    actual = build_training_ids([dialogue, book], merges, dialogue_repeat=3)
    expected = dialogue_ids * 3 + book_ids
    assert actual == expected
    assert len(actual) == len(dialogue_ids) * 3 + len(book_ids)


if __name__ == "__main__":
    test_dialogue_line_structure_is_preserved()
    test_dialogue_repeat_weights_only_training_dialogue()
    print("Balanced Transformer data tests passed.")
