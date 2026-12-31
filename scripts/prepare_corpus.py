#!/usr/bin/env python3
"""Strip Project Gutenberg boilerplate from the raw corpus.

Input : <raw_dir>/pg*.txt  (downloaded from https://www.gutenberg.org/cache/epub/<id>/pg<id>.txt)
Output: data/corpus/<name>.txt  (plain UTF-8 text, header/footer removed)

This script is a development-time data preparation helper. It is not needed
to build or run the crate: every table/model derived from the corpus is
checked in and embedded into the binary at compile time.
"""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW_DIR = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "corpus_raw"
OUT_DIR = ROOT / "data" / "corpus"

START_RE = re.compile(
    r"^\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)
END_RE = re.compile(
    r"^\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*\s*$",
    re.IGNORECASE | re.MULTILINE,
)


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start = START_RE.search(text)
    if start:
        text = text[start.end():]
    end = END_RE.search(text)
    if end:
        text = text[:end.start()]
    text = text.replace("\ufeff", "")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    files = sorted(RAW_DIR.glob("pg*.txt"))
    if not files:
        print(f"no raw files in {RAW_DIR}", file=sys.stderr)
        sys.exit(1)
    total = 0
    for path in files:
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        cleaned = clean(text)
        if len(cleaned) < 20_000:
            continue
        out = OUT_DIR / path.name
        out.write_text(cleaned, encoding="utf-8")
        total += len(cleaned)
    print(f"wrote {len(list(OUT_DIR.glob('pg*.txt')))} books, {total/1e6:.1f} MB to {OUT_DIR}")


if __name__ == "__main__":
    main()
