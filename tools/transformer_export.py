#!/usr/bin/env python3
"""Export a trained Bachi Transformer checkpoint to a portable FP32 tensor bundle.

The format is: 8-byte magic (BACHIF01), uint32 LE JSON-header length,
UTF-8 JSON descriptor, then contiguous little-endian float32 tensor payloads.
No model is downloaded or created here; input must be a trained state_dict.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct
import tempfile
import os
import torch

MAGIC = b"BACHIF01"

def export_checkpoint(source: Path, destination: Path) -> dict:
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("checkpoint must contain a non-empty model state_dict")
    tensors = []
    payloads = []
    offset = 0
    for name in sorted(state):
        value = state[name]
        if not isinstance(value, torch.Tensor):
            raise ValueError(f"non-tensor state entry: {name}")
        tensor = value.detach().to(device="cpu", dtype=torch.float32).contiguous()
        # Explicit little-endian bytes, independent of host byte order.
        raw = tensor.numpy().astype("<f4", copy=False).tobytes(order="C")
        tensors.append({"name": name, "shape": list(tensor.shape),
                        "dtype": "float32-le", "offset": offset, "nbytes": len(raw)})
        payloads.append(raw)
        offset += len(raw)
    descriptor = {"format": "bachi-fp32-bundle-v1", "byte_order": "little",
                  "tensor_count": len(tensors), "payload_bytes": offset,
                  "tensors": tensors}
    header = json.dumps(descriptor, separators=(",", ":"), sort_keys=True).encode()
    if len(header) > 16 * 1024 * 1024:
        raise ValueError("descriptor unexpectedly large")
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=destination.name + ".", dir=destination.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(MAGIC)
            f.write(struct.pack("<I", len(header)))
            f.write(header)
            for raw in payloads:
                f.write(raw)
        os.replace(tmp, destination)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return descriptor

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = export_checkpoint(args.checkpoint, args.output)
    print(json.dumps({"output": str(args.output), "tensor_count": result["tensor_count"],
                      "payload_bytes": result["payload_bytes"],
                      "container_bytes": args.output.stat().st_size}, sort_keys=True))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
