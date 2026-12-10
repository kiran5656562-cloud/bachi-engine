from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_transformer_data import train_bpe
from tools.transformer_generate import encode, decode, generate
from tools.transformer_train import BachiTransformer
import torch


def main():
    source = ["Bachi is learning from scratch. " * 8, "A second training document. " * 8]
    merges, _ = train_bpe(source, 300)
    sample = "Bachi AI: नमस्ते!"
    ids = encode(sample, merges)
    assert decode(ids, merges) == sample
    model = BachiTransformer(vocab=300, width=32, layers=2, heads=4, context=16)
    generated = generate(model, ids, 4, 0.0, 0, torch.device("cpu"))
    assert len(generated) == 4
    assert all(0 <= token < 300 for token in generated)
    print("inference/tokenizer round-trip tests passed")


if __name__ == "__main__":
    main()
