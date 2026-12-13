from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    with tempfile.TemporaryDirectory() as td:
        out = Path(td)
        subprocess.run([
            sys.executable, str(ROOT / "tools/build_dialogue_corpus.py"),
            "--output-dir", str(out)
        ], check=True, capture_output=True, text=True)
        files = sorted(out.glob("dialogue_*.txt"))
        assert len(files) >= 7
        merged = "\n".join(p.read_text(encoding="utf-8") for p in files)
        assert "User: What is photosynthesis?" in merged
        assert "Bachi: Photosynthesis is the process" in merged
        assert "User: Can you say that more simply?" in merged
        assert len(merged) > 15000
    print("dialogue corpus tests passed")


if __name__ == "__main__":
    main()
