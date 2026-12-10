#!/usr/bin/env python3
"""Reference greedy/top-k inference for Bachi Transformer checkpoints."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.transformer_train import BachiTransformer


def encode(text: str, merges: list[list[int]]) -> list[int]:
    ids = list(text.encode("utf-8"))
    for new_id, pair in enumerate(merges, start=256):
        a, b = pair
        out, i = [], 0
        while i < len(ids):
            if i + 1 < len(ids) and ids[i] == a and ids[i + 1] == b:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def decode(ids: list[int], merges: list[list[int]]) -> str:
    pieces: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for token, (a, b) in enumerate(merges, start=256):
        pieces[token] = pieces[a] + pieces[b]
    return b"".join(pieces[i] for i in ids).decode("utf-8", errors="replace")


def generate(model, prompt: list[int], max_new: int, temperature: float,
             top_k: int, device: torch.device) -> list[int]:
    if not prompt:
        prompt = [ord(" ")]
    result = list(prompt)
    model.eval()
    with torch.no_grad():
        for _ in range(max_new):
            context = result[-model.context:]
            x = torch.tensor([context], dtype=torch.long, device=device)
            logits = model(x)[0, -1].float()
            if temperature <= 0:
                nxt = int(torch.argmax(logits))
            else:
                logits = logits / temperature
                if top_k > 0:
                    values, indices = torch.topk(logits, min(top_k, logits.numel()))
                    filtered = torch.full_like(logits, float("-inf"))
                    filtered.scatter_(0, indices, values)
                    logits = filtered
                nxt = int(torch.multinomial(torch.softmax(logits, dim=-1), 1))
            result.append(nxt)
    return result[len(prompt):]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--width", type=int, default=536)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()
    meta = json.loads(args.tokenizer.read_text(encoding="utf-8"))
    merges = meta["merges"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BachiTransformer(args.vocab, args.width, args.layers, args.heads, args.context).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    model.load_state_dict(state)
    prompt = encode(args.prompt, merges)
    generated = generate(model, prompt, args.max_new_tokens, args.temperature, args.top_k, device)
    print(decode(prompt + generated, merges))


if __name__ == "__main__":
    main()
