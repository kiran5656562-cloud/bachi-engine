#!/usr/bin/env python3
"""Generate a small fixed, human-reviewable conversation evaluation report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.transformer_train import BachiTransformer
from tools.transformer_generate import encode, decode, generate

PROMPTS = [
    "User: What is gravity?\nBachi:",
    "User: What is a prime number?\nBachi:",
    "User: How do I prepare for an exam?\nBachi:",
    "User: Explain photosynthesis in simple words.\nBachi:",
    "User: What should you do when you are unsure of an answer?\nBachi:",
    "User: Can you explain that more simply?\nBachi:",
]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()

    metadata = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    merges = metadata["merges"]
    vocab = int(metadata["metadata"]["actual_vocab_size"])
    if vocab != 512:
        raise ValueError(f"expected the compact model vocabulary of 512, got {vocab}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BachiTransformer(vocab, 824, 3, 8, 128).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    report = []
    for prompt in PROMPTS:
        prompt_ids = encode(prompt, merges)
        result = generate(model, prompt_ids, args.max_new_tokens, 0.0, 0, device)
        report.append({
            "prompt": prompt,
            "response": decode(result, merges),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "evaluation": "fixed greedy qualitative prompts; human review required",
        "architecture": {"vocab": vocab, "width": 824, "layers": 3,
                         "heads": 8, "context": 128},
        "results": report,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.output.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
