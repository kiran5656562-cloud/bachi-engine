#!/usr/bin/env python3
"""Fetch a curated Project Gutenberg starter corpus from an approved rsync mirror.

The Project Gutenberg robot policy directs automated bulk retrieval to mirrors.
This script fetches only three named books; it does not crawl the catalogue or origin site.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

# Original English works by authors who died well over 60 years ago.
# Check each ebook's own notice and local copyright law before reuse.
BOOKS = [
    (1342, "Pride and Prejudice", "Jane Austen", 1817),
    (11, "Alice's Adventures in Wonderland", "Lewis Carroll", 1898),
    (84, "Frankenstein", "Mary Wollstonecraft Shelley", 1851),
    (98, "A Tale of Two Cities", "Charles Dickens", 1870),
    (1400, "Great Expectations", "Charles Dickens", 1870),
    (46, "A Christmas Carol", "Charles Dickens", 1870),
    (74, "The Adventures of Tom Sawyer", "Mark Twain", 1910),
    (76, "Adventures of Huckleberry Finn", "Mark Twain", 1910),
    (120, "Treasure Island", "Robert Louis Stevenson", 1894),
    (2701, "Moby-Dick", "Herman Melville", 1891),
    (2600, "War and Peace", "Leo Tolstoy", 1910),
    (55, "The Wonderful Wizard of Oz", "L. Frank Baum", 1919),
    (5140, "Little Women", "Louisa May Alcott", 1888),
]


def run(command: list[str]) -> str:
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return result.stdout


def book_directory(book_id: int) -> str:
    digits = str(book_id)
    return "/".join([*digits[:-1], digits])


def fetch_book(book_id: int, destination: Path) -> Path:
    remote = f"rsync://gutenberg.pglaf.org/gutenberg/{book_directory(book_id)}/"
    listing = run(["rsync", "--list-only", "--timeout=600", remote])
    candidates = []
    for line in listing.splitlines():
        fields = line.split(maxsplit=4)
        if len(fields) == 5:
            name = fields[4].strip()
            if name.startswith(str(book_id)) and name.lower().endswith(".txt"):
                candidates.append(name)
    if not candidates:
        raise RuntimeError(f"No plain-text file listed for ebook {book_id} at {remote}")
    candidates.sort(key=lambda name: (not name.endswith("-0.txt"), len(name), name))
    chosen = candidates[0]
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / chosen
    run(["rsync", "-av", "--timeout=600", remote + chosen, str(target)])
    if not target.is_file() or target.stat().st_size < 1000:
        raise RuntimeError(f"Downloaded text for ebook {book_id} is missing or unexpectedly small")
    return target


def clean_book(path: Path) -> str:
    text = path.read_text(encoding="utf-8-sig", errors="strict")
    text = re.sub(r"(?is)^.*?\*\*\*\s*START OF (?:THE |THIS )?PROJECT GUTENBERG.*?\*\*\*\s*", "", text)
    text = re.sub(r"(?is)\*\*\*\s*END OF (?:THE |THIS )?PROJECT GUTENBERG.*$", "", text)
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    seen: set[str] = set()
    unique = []
    for paragraph in paragraphs:
        key = paragraph.casefold()
        if key not in seen:
            seen.add(key)
            unique.append(paragraph)
    if len(unique) < 10:
        raise RuntimeError(f"{path.name}: fewer than ten unique paragraphs after cleaning")
    return "\n\n".join(unique)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        raw_dir = args.output_dir / "raw"
        corpus_dir = args.output_dir / "prepared"
        texts = []
        for book_id, title, author, death_year in BOOKS:
            source = fetch_book(book_id, raw_dir / str(book_id))
            text = clean_book(source)
            texts.append(f"{title} — {author} (died {death_year})\n\n{text}")
            documents_dir = corpus_dir / "documents"
            documents_dir.mkdir(parents=True, exist_ok=True)
            (documents_dir / f"{book_id}.txt").write_text(text + "\n", encoding="utf-8")
            print(f"Fetched and cleaned ebook {book_id}: {source.stat().st_size:,} bytes")
        corpus_dir.mkdir(parents=True, exist_ok=True)
        corpus_path = corpus_dir / "corpus.txt"
        corpus_path.write_text("\n\n".join(texts) + "\n", encoding="utf-8")
        metadata = {
            "title": "Bachi expanded English public-domain corpus",
            "source": "Project Gutenberg ebooks 1342, 11, 84, 98, 1400, 46, 74, 76, 120, 2701, 2600, 55, and 5140; retrieved from the Project Gutenberg-approved rsync mirror gutenberg.pglaf.org",
            "license": "The authors died more than 60 years ago; nevertheless verify each ebook's own notice and applicable Indian copyright law. Project Gutenberg terms and trademark rules apply while its name or licence is retained.",
            "attribution": "Selected public-domain English works from Jane Austen, Lewis Carroll, Mary Shelley, Charles Dickens, Mark Twain, Robert Louis Stevenson, Herman Melville, Leo Tolstoy, L. Frank Baum, and Louisa May Alcott. Project Gutenberg: https://www.gutenberg.org/",
        }
        (corpus_dir / "corpus-metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Corpus ready: {corpus_path} ({corpus_path.stat().st_size:,} bytes)")
    except (OSError, subprocess.CalledProcessError, RuntimeError, UnicodeError) as exc:
        print(f"Corpus preparation failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
