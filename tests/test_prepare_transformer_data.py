import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.prepare_transformer_data import encode, train_bpe


def main():
    train = ["the cat sat on the mat", "the cat ate the fish"]
    merges, vocab = train_bpe(train, 300)
    ids = encode(train[0], merges)
    assert ids and max(ids) < vocab <= 300
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        src, out = base / "src", base / "out"
        src.mkdir()
        (src / "a.txt").write_text("alpha beta gamma " * 30, encoding="utf-8")
        (src / "b.txt").write_text("delta epsilon zeta " * 30, encoding="utf-8")
        (src / "c.txt").write_text("eta theta iota " * 30, encoding="utf-8")
        subprocess.run([sys.executable, str(ROOT / "tools/prepare_transformer_data.py"),
                        "--input-dir", str(src), "--output-dir", str(out),
                        "--vocab-size", "300"], check=True, capture_output=True, text=True)
        meta = json.loads((out / "tokenizer.json").read_text())["metadata"]
        assert set(meta["training_documents"]).isdisjoint(meta["validation_documents"])
        assert (out / "train.ids").stat().st_size == meta["training_tokens"] * 2
        assert (out / "validation.ids").stat().st_size == meta["validation_tokens"] * 2
    print("BPE preparation tests passed")


if __name__ == "__main__":
    main()
