#!/usr/bin/env python3
"""Regression tests for Bachi's held-out response quality gate."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.evaluate_transformer import assess_response, keep_first_assistant_turn


def test_relevant_clear_answer_passes():
    answer = (
        "Gravity is the force of attraction between objects with mass. "
        "On Earth, it pulls objects toward the planet."
    )
    assert assess_response(answer, [["gravity", "attraction"], ["mass", "earth"]]) == []


def test_short_answer_fails():
    failures = assess_response("I don't know.", [["gravity"]])
    assert "too_short<28_chars" in failures


def test_off_topic_answer_fails():
    failures = assess_response(
        "A blue flower grows beside the quiet river every morning.",
        [["gravity", "attraction"], ["mass", "earth"]],
    )
    assert any(item.startswith("missing_concept_group_") for item in failures)


def test_repetitive_answer_fails():
    answer = "gravity pulls objects gravity pulls objects gravity pulls objects gravity pulls objects"
    assert "repetitive_3grams" in assess_response(answer, [["gravity"]])


def test_next_user_turn_is_not_part_of_assistant_answer():
    answer = "Gravity pulls objects toward Earth.\nUser: What is mass?\nBachi: ..."
    assert keep_first_assistant_turn(answer) == "Gravity pulls objects toward Earth."


if __name__ == "__main__":
    test_relevant_clear_answer_passes()
    test_short_answer_fails()
    test_off_topic_answer_fails()
    test_repetitive_answer_fails()
    test_next_user_turn_is_not_part_of_assistant_answer()
    print("Conversation quality gate tests passed.")
