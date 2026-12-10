import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from tools.transformer_train import BachiTransformer, tensor_bytes


def main():
    torch.manual_seed(7)
    model = BachiTransformer()
    model.eval()
    size = tensor_bytes(model)
    assert 100_000_000 <= size <= 102_000_000, size
    a = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    b = torch.tensor([[1, 2, 99, 100]], dtype=torch.long)
    with torch.no_grad():
        la = model(a)
        lb = model(b)
    assert la.shape == (1, 4, 8192)
    # Causal attention: changing future tokens cannot alter earlier logits.
    assert torch.allclose(la[:, :2], lb[:, :2], atol=1e-5, rtol=1e-5)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    print(f"transformer prototype passed; parameters={sum(p.numel() for p in model.parameters())}; fp32_weight_bytes={size}")


if __name__ == "__main__":
    main()
