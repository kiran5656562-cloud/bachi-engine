#!/usr/bin/env python3
"""Deterministic quality gate for Bachi's from-scratch language model.

This is a conservative smoke test, not a substitute for human evaluation.
When --enforce-quality is enabled, weak, repetitive, empty, or off-topic
outputs fail the workflow and are not packaged as a usable assistant.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.transformer_train import BachiTransformer
from tools.transformer_generate import encode, decode, generate


# Held-out phrasings differ from the short training examples. Each concept
# group requires at least one matching term; these checks catch obvious drift,
# not deep semantic correctness.
CASES = [
    {
        "prompt": "User: In simple words, what does gravity do?\nBachi: ",
        "concepts": [["gravity", "pull", "attract"], ["mass", "earth", "object"]],
    },
    {
        "prompt": "User: How can I recognise a prime number?\nBachi: ",
        "concepts": [["prime"], ["divisible", "factor", "divide"], ["two", "2"]],
    },
    {
        "prompt": "User: Give me a sensible way to prepare for an exam.\nBachi: ",
        "concepts": [["plan", "schedule"], ["practice", "practise", "questions", "revise", "review"]],
    },
    {
        "prompt": "User: Explain how a green plant makes its food.\nBachi: ",
        "concepts": [["plant", "plants"], ["light", "sunlight"], ["sugar", "glucose", "food"]],
    },
    {
        "prompt": "User: What should you say when you do not know something?\nBachi: ",
        "concepts": [["unsure", "uncertain", "know"], ["guess", "invent", "uncertainty", "verify"]],
    },
    {
        "prompt": "User: Why does the sky usually look blue in daytime?\nBachi: ",
        "concepts": [["scatter", "scattering"], ["blue"], ["light", "sunlight"]],
    },
    {
        "prompt": "User: What is the difference between mass and weight?\nBachi: ",
        "concepts": [["mass"], ["weight"], ["gravity", "force"]],
    },
    {
        "prompt": "User: I still do not understand. Can you explain more simply?\nBachi: ",
        "concepts": [["simple", "simpler", "means", "explain"]],
    },
]


def assess_response(response: str, concept_groups: list[list[str]],
                    min_chars: int = 28) -> list[str]:
    """Return quality-gate failures for one generated answer."""
    failures: list[str] = []
    clean = response.strip()
    if len(clean) < min_chars:
        failures.append(f"too_short<{min_chars}_chars")
    if not re.search(r"[A-Za-z]", clean):
        failures.append("no_readable_words")

    lowered = clean.lower()
    words = re.findall(r"[a-z0-9']+", lowered)
    if len(words) >= 12:
        trigrams = list(zip(words, words[1:], words[2:]))
        if len(set(trigrams)) / len(trigrams) < 0.72:
            failures.append("repetitive_3grams")

    for index, group in enumerate(concept_groups, start=1):
        if not any(term in lowered for term in group):
            failures.append(f"missing_concept_group_{index}")

    if re.search(r"\b(user|bachi)\s*:", lowered):
        failures.append("conversation_role_leak")
    return failures


def keep_first_assistant_turn(response: str) -> str:
    """Remove the next training-conversation turn from a generated answer."""
    return re.split(r"\nUser\s*:", response, maxsplit=1, flags=re.IGNORECASE)[0].strip()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--min-answer-chars", type=int, default=28)
    parser.add_argument("--enforce-quality", action="store_true",
                        help="exit non-zero if any held-out prompt fails")
    args = parser.parse_args()

    metadata = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    merges = metadata["merges"]
    vocab = int(metadata["metadata"]["actual_vocab_size"])
    if vocab != 512:
        raise ValueError(f"expected the current native-compatible vocabulary of 512, got {vocab}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BachiTransformer(vocab, 824, 3, 8, 128).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)

    report = []
    for case in CASES:
        prompt_ids = encode(case["prompt"], merges)
        result = generate(model, prompt_ids, args.max_new_tokens, 0.0, 0, device)
        response = keep_first_assistant_turn(decode(result, merges))
        failures = assess_response(response, case["concepts"], args.min_answer_chars)
        report.append({
            "prompt": case["prompt"],
            "response": response,
            "passed": not failures,
            "failures": failures,
        })

    passed = sum(item["passed"] for item in report)
    summary = {
        "evaluation": "held-out deterministic smoke test; human review still required",
        "quality_gate": "enabled" if args.enforce_quality else "report_only",
        "passed_cases": passed,
        "total_cases": len(report),
        "pass_fraction": passed / len(report),
        "architecture": {"vocab": vocab, "width": 824, "layers": 3,
                         "heads": 8, "context": 128},
        "results": report,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.enforce_quality and passed != len(report):
        print(f"QUALITY GATE FAILED: {len(report) - passed} of {len(report)} cases failed.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
