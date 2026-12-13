#!/usr/bin/env python3
"""Train Bachi's decoder-only Transformer from scratch.

Input files are little-endian uint16 token IDs, one ID per token. The tokenizer
must use the configured vocabulary (default 8192). Checkpoints are resumable;
the exported weights file contains model tensors only.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import random
import struct
import tempfile

import torch
from torch import nn


class CausalBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ff = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(),
            nn.Linear(4 * width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        mask = torch.ones(length, length, dtype=torch.bool, device=x.device).triu(1)
        y = self.norm1(x)
        x = x + self.attn(y, y, y, attn_mask=mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class BachiTransformer(nn.Module):
    """~100 MB FP32 decoder: vocab=8192, width=536, layers=6, heads=8."""
    def __init__(self, vocab: int = 8192, width: int = 536,
                 layers: int = 6, heads: int = 8, context: int = 128):
        super().__init__()
        if width % heads:
            raise ValueError("width must be divisible by heads")
        self.vocab, self.width, self.context = vocab, width, context
        self.token_embedding = nn.Embedding(vocab, width)
        self.position_embedding = nn.Embedding(context, width)
        self.blocks = nn.ModuleList(CausalBlock(width, heads) for _ in range(layers))
        self.final_norm = nn.LayerNorm(width)
        self.lm_bias = nn.Parameter(torch.zeros(vocab))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] > self.context:
            raise ValueError("tokens must be [batch, sequence] within context")
        pos = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.token_embedding(tokens) + self.position_embedding(pos)[None, :, :]
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        return torch.nn.functional.linear(x, self.token_embedding.weight, self.lm_bias)


def read_ids(path: Path, vocab: int) -> torch.Tensor:
    raw = path.read_bytes()
    if len(raw) < 4 or len(raw) % 2:
        raise ValueError(f"{path}: expected at least two uint16 token IDs")
    ids = torch.frombuffer(bytearray(raw), dtype=torch.uint16).to(torch.long)
    if int(ids.max()) >= vocab:
        raise ValueError(f"{path}: token ID exceeds vocabulary {vocab}")
    return ids


def atomic_torch_save(obj: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    os.close(fd)
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def tensor_bytes(model: nn.Module) -> int:
    # Count unique trainable storage once (the token embedding is tied to logits).
    seen: set[int] = set()
    total = 0
    for p in model.parameters():
        key = p.untyped_storage().data_ptr()
        if key not in seen:
            seen.add(key)
            total += p.numel() * p.element_size()
    return total


def batches(ids: torch.Tensor, context: int, batch_size: int, device: torch.device):
    usable = ((ids.numel() - 1) // context) * context
    if usable <= 0:
        raise ValueError("dataset must contain at least context+1 tokens")
    starts = torch.arange(0, usable, context)
    order = torch.randperm(starts.numel())
    for i in range(0, order.numel(), batch_size):
        s = starts[order[i:i + batch_size]]
        offsets = torch.arange(context + 1)
        chunk = ids[s[:, None] + offsets[None, :]].to(device)
        yield chunk[:, :-1], chunk[:, 1:]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-ids", type=Path, required=True)
    ap.add_argument("--validation-ids", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("bachi-transformer"))
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--width", type=int, default=536)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0, help="0 means one full epoch")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if min(args.vocab, args.width, args.layers, args.heads, args.context,
           args.epochs, args.batch_size) <= 0:
        ap.error("all dimensions and epoch/batch values must be positive")
    random.seed(20261211)
    torch.manual_seed(20261211)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = BachiTransformer(args.vocab, args.width, args.layers, args.heads, args.context).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.1)
    start_epoch = 0
    step = 0
    resume_path = args.output.with_suffix(".resume.pt")
    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, step = state["epoch"], state["step"]

    train = read_ids(args.train_ids, args.vocab)
    valid = read_ids(args.validation_ids, args.vocab)
    if train.numel() < args.context + 1 or valid.numel() < args.context + 1:
        ap.error("train and validation files each need at least context+1 tokens")
    print(json.dumps({
        "architecture": "decoder-only causal Transformer",
        "vocab": args.vocab, "width": args.width, "layers": args.layers,
        "heads": args.heads, "context": args.context,
        "parameters": sum(p.numel() for p in model.parameters()),
        "unique_fp32_weight_bytes": tensor_bytes(model),
        "device": str(device), "train_tokens": train.numel(),
        "validation_tokens": valid.numel()
    }, sort_keys=True), flush=True)

    best_validation = float("inf")
    best_state = None
    best_path = args.output.with_suffix(".best.weights.pt")
    if args.resume and best_path.exists():
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        best_validation = float(state.get("best_validation_loss", float("inf")))

    for epoch in range(start_epoch, args.epochs):
        model.train()
        total, count = 0.0, 0
        for x, y in batches(train, args.context, args.batch_size, device):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = nn.functional.cross_entropy(logits.reshape(-1, args.vocab), y.reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError("non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += float(loss.detach())
            count += 1
            step += 1
            if args.max_steps and count >= args.max_steps:
                break
        model.eval()
        with torch.no_grad():
            vtotal, vcount = 0.0, 0
            for x, y in batches(valid, args.context, args.batch_size, device):
                vtotal += float(nn.functional.cross_entropy(
                    model(x).reshape(-1, args.vocab), y.reshape(-1)))
                vcount += 1
        report = {"epoch": epoch + 1, "step": step,
                  "train_loss": total / max(count, 1),
                  "validation_loss": vtotal / max(vcount, 1)}
        print(json.dumps(report, sort_keys=True), flush=True)
        if report["validation_loss"] < best_validation:
            best_validation = report["validation_loss"]
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
            atomic_torch_save(best_state, best_path)
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "epoch": epoch + 1, "step": step,
                           "best_validation_loss": best_validation}, resume_path)

    weights_path = args.output.with_suffix(".weights.pt")
    if best_state is None:
        if not best_path.exists():
            raise RuntimeError("training produced no best-validation checkpoint")
        best_state = torch.load(best_path, map_location="cpu", weights_only=True)
    atomic_torch_save(best_state, weights_path)
    actual = weights_path.stat().st_size
    print(json.dumps({"weights_file": str(weights_path), "weights_file_bytes": actual,
                      "unique_fp32_weight_bytes": tensor_bytes(model),
                      "note": "file bytes include serialization metadata; tensor bytes count actual weights"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
