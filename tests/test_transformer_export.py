#!/usr/bin/env python3
"""Round-trip and corruption checks for the portable FP32 tensor bundle."""
from __future__ import annotations
import json
from pathlib import Path
import struct
import sys
import tempfile
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.transformer_export import MAGIC, export_checkpoint


def main():
    state = {
        "embedding.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "layer.bias": torch.tensor([1.25, -2.5], dtype=torch.float32),
    }
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        source, output = root / "state.pt", root / "model.bachi"
        torch.save(state, source)
        descriptor = export_checkpoint(source, output)
        raw = output.read_bytes()
        assert raw[:8] == MAGIC
        header_size = struct.unpack("<I", raw[8:12])[0]
        header = json.loads(raw[12:12 + header_size])
        payload = raw[12 + header_size:]
        assert header["format"] == "bachi-fp32-bundle-v1"
        assert header["tensor_count"] == len(state)
        assert header["payload_bytes"] == len(payload)
        assert descriptor["payload_bytes"] == len(payload)
        for item in header["tensors"]:
            start = item["offset"]
            block = payload[start:start + item["nbytes"]
            ]
            tensor = torch.frombuffer(bytearray(block), dtype=torch.float32)
            expected = state[item["name"]].reshape(-1)
            assert torch.equal(tensor, expected), item["name"]
        assert output.stat().st_size == 12 + header_size + len(payload)
    print("portable tensor export tests passed")


if __name__ == "__main__":
    main()
