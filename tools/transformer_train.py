#!/usr/bin/env python3
"""Train Bachi's decoder-only Transformer from scratch.

Input files are little-endian uint16 token IDs, one ID per token. The tokenizer
must use the configured vocabulary (default 8192). Checkpoints are resumable;
the exported weights file contains model tensors only.
"""
from __future__ import annotations

import argparse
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
    # Map the uint16 stream instead of copying the entire corpus into RAM.
    # Token-range validation happens per batch in batches(), keeping startup
    # memory and I/O bounded for multi-gigabyte training streams.
    size = path.stat().st_size
    if size < 4 or size % 2:
        raise ValueError(f"{path}: expected at least two uint16 token IDs")
    if vocab < 1 or vocab > 65536:
        raise ValueError("vocabulary must fit the uint16 token format")
    return torch.from_file(str(path), shared=False, size=size // 2,
                           dtype=torch.uint16)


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


def batches(ids: torch.Tensor, context: int, batch_size: int,
           device: torch.device, vocab: int, block_sequences: int = 4096,
           shuffle: bool = True):
    """Yield bounded-memory contiguous next-token batches.

    Shuffle block order and then sequence order inside each block. Unlike a
    corpus-wide randperm, the temporary index tensor is capped by
    block_sequences, even for multi-billion-token streams.
    """
    usable = ((ids.numel() - 1) // context) * context
    if usable <= 0:
        raise ValueError("dataset must contain at least context+1 tokens")
    sequence_count = usable // context
    if block_sequences < batch_size:
        raise ValueError("block_sequences must be at least batch_size")
    block_count = (sequence_count + block_sequences - 1) // block_sequences
    block_order = list(range(block_count))
    if shuffle:
        random.shuffle(block_order)
    offsets = torch.arange(context + 1)
    for block_index in block_order:
        first = block_index * block_sequences
        count = min(block_sequences, sequence_count - first)
        local_order = torch.randperm(count) if shuffle else torch.arange(count)
        for i in range(0, count, batch_size):
            local = local_order[i:i + batch_size]
            starts = (local + first) * context
            chunk = ids[starts[:, None] + offsets[None, :]].to(torch.long)
            if int(chunk.min()) < 0 or int(chunk.max()) >= vocab:
                raise ValueError(f"token ID outside configured vocabulary 0..{vocab - 1}")
            chunk = chunk.to(device)
            yield chunk[:, :-1], chunk[:, 1:]


def read_examples(path: Path, context: int) -> list[dict]:
    examples = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError(f"{path}: expected a non-empty JSON list of examples")
    for index, item in enumerate(examples):
        tokens = item.get("tokens")
        answer_start = item.get("answer_start")
        if not isinstance(tokens, list) or not isinstance(answer_start, int):
            raise ValueError(f"{path}: malformed example {index}")
        if len(tokens) < 2 or len(tokens) > context + 1:
            raise ValueError(f"{path}: example {index} length must be 2..{context + 1}")
        if not 1 <= answer_start < len(tokens):
            raise ValueError(f"{path}: invalid answer_start in example {index}")
    return examples


def supervised_batches(examples: list[dict], context: int, batch_size: int,
                       device: torch.device, shuffle: bool = True):
    order = torch.randperm(len(examples)).tolist() if shuffle else list(range(len(examples)))
    for offset in range(0, len(order), batch_size):
        selected = [examples[i] for i in order[offset:offset + batch_size]]
        max_len = max(len(item["tokens"]) - 1 for item in selected)
        x = torch.zeros((len(selected), max_len), dtype=torch.long)
        y = torch.full((len(selected), max_len), -100, dtype=torch.long)
        for row, item in enumerate(selected):
            tokens = item["tokens"]
            answer_start = item["answer_start"]
            inputs = tokens[:-1]
            targets = tokens[1:]
            x[row, :len(inputs)] = torch.tensor(inputs, dtype=torch.long)
            masked = [token if position + 1 >= answer_start else -100
                      for position, token in enumerate(targets)]
            y[row, :len(masked)] = torch.tensor(masked, dtype=torch.long)
        yield x.to(device), y.to(device)


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-ids", type=Path)
    ap.add_argument("--validation-ids", type=Path)
    ap.add_argument("--train-examples", type=Path)
    ap.add_argument("--validation-examples", type=Path)
    ap.add_argument("--output", type=Path, default=Path("bachi-transformer"))
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--width", type=int, default=536)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--block-sequences", type=int, default=4096,
                    help="maximum sequences held in the shuffle index at once")
    ap.add_argument("--max-steps", type=int, default=0, help="0 means one full epoch")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if min(args.vocab, args.width, args.layers, args.heads, args.context,
           args.epochs, args.batch_size, args.block_sequences) <= 0:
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
        if "python_rng_state" in state:
            random.setstate(state["python_rng_state"])
        if "torch_rng_state" in state:
            torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])

    supervised = args.train_examples is not None or args.validation_examples is not None
    if supervised:
        if args.train_examples is None or args.validation_examples is None:
            ap.error("both --train-examples and --validation-examples are required together")
        train = read_examples(args.train_examples, args.context)
        valid = read_examples(args.validation_examples, args.context)
        train_count = sum(len(item["tokens"]) - item["answer_start"] for item in train)
        valid_count = sum(len(item["tokens"]) - item["answer_start"] for item in valid)
    else:
        if args.train_ids is None or args.validation_ids is None:
            ap.error("provide both token ID files or both supervised example files")
        train = read_ids(args.train_ids, args.vocab)
        valid = read_ids(args.validation_ids, args.vocab)
        if train.numel() < args.context + 1 or valid.numel() < args.context + 1:
            ap.error("train and validation files each need at least context+1 tokens")
        train_count, valid_count = train.numel(), valid.numel()
    print(json.dumps({
        "architecture": "decoder-only causal Transformer",
        "vocab": args.vocab, "width": args.width, "layers": args.layers,
        "heads": args.heads, "context": args.context,
        "parameters": sum(p.numel() for p in model.parameters()),
        "unique_fp32_weight_bytes": tensor_bytes(model),
        "device": str(device), "train_answer_tokens_or_tokens": train_count,
        "validation_answer_tokens_or_tokens": valid_count,
        "objective": "answer_only_supervised" if supervised else "next_token_stream"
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
        train_batches = (supervised_batches(train, args.context, args.batch_size, device, args.vocab)
                         if supervised else batches(train, args.context, args.batch_size, device, args.vocab, args.block_sequences))
        for x, y in train_batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = (masked_cross_entropy(logits, y) if supervised else
                    nn.functional.cross_entropy(logits.reshape(-1, args.vocab), y.reshape(-1)))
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
            valid_batches = (supervised_batches(valid, args.context, args.batch_size, device, shuffle=False)
                             if supervised else batches(valid, args.context, args.batch_size, device, args.vocab, args.block_sequences, shuffle=False))
            for x, y in valid_batches:
                value = (masked_cross_entropy(model(x), y) if supervised else
                         nn.functional.cross_entropy(model(x).reshape(-1, args.vocab), y.reshape(-1)))
                vtotal += float(value)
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
                           "best_validation_loss": best_validation,\n                           "python_rng_state": random.getstate(),\n                           "torch_rng_state": torch.get_rng_state(),\n                           "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, resume_path)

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
