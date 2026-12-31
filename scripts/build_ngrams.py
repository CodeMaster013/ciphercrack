#!/usr/bin/env python3
"""Build the embedded 4-gram and 5-gram frequency tables.

Outputs (binary, little-endian):
    data/quadgrams.bin
    data/quintgrams.bin

Header (24 bytes):
    magic        [u8; 4]  = b"NGM1"
    order        u32
    n            u32      = 26^order
    floor        f32      = log10(0.01 / total)
    english_ref  f32      = mean score of English 300-letter samples
    random_ref   f32      = mean score of uniform-random 300-letter samples
Body:
    n * f32               = log10(count / total), or `floor` when unseen

4-grams come from the canonical Practical Cryptography quadgram table
(data/english_quadgrams.txt, "QUADGRAM COUNT" per line, the format also
supported by `NgramTable::from_practical_cryptography_text`).
5-grams are counted from the cleaned Project Gutenberg corpus in data/corpus.
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import struct
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MAGIC = b"NGM1"


def write_table(path: pathlib.Path, order: int, scores: np.ndarray, floor: float,
                english_ref: float, random_ref: float) -> None:
    scores = np.ascontiguousarray(scores, dtype="<f4")
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<IIfff", order, len(scores), floor, english_ref, random_ref))
        f.write(scores.tobytes())


def score_letters(scores: np.ndarray, order: int, floor: float, letters: np.ndarray) -> float:
    if len(letters) < order:
        return floor
    idx = np.zeros(len(letters) - order + 1, dtype=np.int64)
    for j in range(order):
        idx = idx * 26 + letters[j:len(letters) - order + 1 + j]
    return float(scores[idx].mean())


def corpus_letters() -> list[np.ndarray]:
    books = sorted((DATA / "corpus").glob("pg*.txt"))
    out = []
    for p in books:
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        ups = text.upper()
        arr = np.frombuffer(ups.encode("ascii", "ignore"), dtype=np.uint8)
        mask = (arr >= ord("A")) & (arr <= ord("Z"))
        letters = (arr[mask] - ord("A")).astype(np.int64)
        if len(letters) >= 1000:
            out.append(letters)
    return out


def calibrate(scores: np.ndarray, order: int, floor: float, books: list[np.ndarray],
              seed: int = 12345) -> tuple[float, float]:
    rng = random.Random(seed)
    english = []
    big = np.concatenate(books)
    for _ in range(240):
        start = rng.randrange(0, len(big) - 300)
        english.append(score_letters(scores, order, floor, big[start:start + 300]))
    rnd = []
    for _ in range(240):
        letters = np.array([rng.randrange(26) for _ in range(300)], dtype=np.int64)
        rnd.append(score_letters(scores, order, floor, letters))
    return float(np.mean(english)), float(np.mean(rnd))


def build_quadgrams(books: list[np.ndarray]) -> dict:
    n = 26 ** 4
    counts = np.zeros(n, dtype=np.int64)
    path = DATA / "english_quadgrams.txt"
    seen = 0
    with open(path, "r", encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if len(parts) != 2:
                continue
            gram, cnt = parts
            if len(gram) != 4:
                continue
            idx = 0
            ok = True
            for ch in gram.upper():
                if "A" <= ch <= "Z":
                    idx = idx * 26 + (ord(ch) - ord("A"))
                else:
                    ok = False
                    break
            if not ok:
                continue
            counts[idx] = int(cnt)
            seen += 1
    total = int(counts.sum())
    floor = math.log10(0.01 / total)
    scores = np.full(n, floor, dtype=np.float64)
    nz = counts > 0
    scores[nz] = np.log10(counts[nz] / total)
    scores = scores.astype(np.float32)
    eng, rnd = calibrate(scores, 4, floor, books)
    write_table(DATA / "quadgrams.bin", 4, scores, floor, eng, rnd)
    sample = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG"
    arr = np.array([ord(c) - 65 for c in sample], dtype=np.int64)
    print(f"[quad] entries={n} seen={seen} total={total} floor={floor:.4f} "
          f"english_ref={eng:.4f} random_ref={rnd:.4f} sample={score_letters(scores,4,floor,arr):.4f}")
    return {"order": 4, "entries": n, "seen": seen, "total": total, "floor": floor,
            "english_ref": eng, "random_ref": rnd,
            "sample_score": score_letters(scores, 4, floor, arr)}


def build_quintgrams(books: list[np.ndarray]) -> dict:
    n = 26 ** 5
    counts = np.zeros(n, dtype=np.int64)
    total = 0
    for letters in books:
        if len(letters) < 5:
            continue
        idx = np.zeros(len(letters) - 4, dtype=np.int64)
        for j in range(5):
            idx = idx * 26 + letters[j:len(letters) - 4 + j]
        counts += np.bincount(idx, minlength=n)
        total += len(idx)
    floor = math.log10(0.01 / total)
    scores = np.full(n, floor, dtype=np.float64)
    nz = counts > 0
    scores[nz] = np.log10(counts[nz] / total)
    scores = scores.astype(np.float32)
    del counts
    eng, rnd = calibrate(scores, 5, floor, books)
    write_table(DATA / "quintgrams.bin", 5, scores, floor, eng, rnd)
    sample = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOG"
    arr = np.array([ord(c) - 65 for c in sample], dtype=np.int64)
    print(f"[quint] entries={n} total={total} floor={floor:.4f} "
          f"english_ref={eng:.4f} random_ref={rnd:.4f} sample={score_letters(scores,5,floor,arr):.4f}")
    return {"order": 5, "entries": n, "total": total, "floor": floor,
            "english_ref": eng, "random_ref": rnd,
            "sample_score": score_letters(scores, 5, floor, arr)}


def main() -> None:
    books = corpus_letters()
    letters = sum(len(b) for b in books)
    print(f"corpus: {len(books)} books, {letters} letters")
    meta = {"corpus_books": len(books), "corpus_letters": letters}
    meta["quadgrams"] = build_quadgrams(books)
    meta["quintgrams"] = build_quintgrams(books)
    (DATA / "ngram_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote data/quadgrams.bin, data/quintgrams.bin, data/ngram_meta.json")


if __name__ == "__main__":
    main()
