#!/usr/bin/env python3
"""Train the cipher-type classifier MLP and export it to ONNX.

Pipeline:
  1. Generate synthetic ciphertexts from the Project Gutenberg corpus using
     the same cipher conventions as the Rust solvers (10 classes).
  2. Extract the 48-dim raw feature vector (scripts/features.py).
  3. Train a 48 -> 64 -> 32 -> 10 ReLU MLP with Adam in pure NumPy.
  4. Fold input standardisation into the first layer and export to ONNX.

Outputs: models/cipher_classifier.onnx, models/classifier_meta.json
"""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from features import FEATURE_DIM, FEATURE_NAMES, extract_features  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

CLASSES = [
    "Plaintext", "Caesar", "Affine", "Substitution", "Vigenere",
    "RailFence", "Columnar", "Playfair", "Hill", "Xor",
]
NUM_CLASSES = len(CLASSES)

# --------------------------------------------------------------------------
# Cipher implementations used *only* for synthetic training data generation.
# They mirror the conventions documented in the Rust solver modules.
# --------------------------------------------------------------------------

AFFINE_A = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]


def map_letters(text: str, f) -> str:
    out = []
    for ch in text:
        o = ord(ch)
        if 65 <= o <= 90:
            out.append(chr(65 + f(o - 65) % 26))
        elif 97 <= o <= 122:
            out.append(chr(97 + f(o - 97) % 26))
        else:
            out.append(ch)
    return "".join(out)


def letters_only(text: str, j_to_i: bool = False) -> str:
    ups = "".join(ch.upper() for ch in text if ch.isascii() and ch.isalpha())
    return ups.replace("J", "I") if j_to_i else ups


def caesar_enc(text: str, shift: int) -> str:
    return map_letters(text, lambda c: c + shift)


def affine_enc(text: str, a: int, b: int) -> str:
    return map_letters(text, lambda c: a * c + b)


def substitution_enc(text: str, perm: list[int]) -> str:
    return map_letters(text, lambda c: perm[c])


def vigenere_enc(text: str, key: str) -> str:
    ks = [ord(k) - 65 for k in key]
    i = 0

    def f(c: int) -> int:
        nonlocal i
        k = ks[i % len(ks)]
        i += 1
        return c + k

    return map_letters(text, f)


def rail_fence_enc(text: str, rails: int) -> str:
    if rails <= 1 or len(text) <= rails:
        return text
    pattern = []
    r, step = 0, 1
    for _ in range(len(text)):
        pattern.append(r)
        if r == 0:
            step = 1
        elif r == rails - 1:
            step = -1
        r += step
    buckets = [[] for _ in range(rails)]
    for ch, rr in zip(text, pattern):
        buckets[rr].append(ch)
    return "".join("".join(b) for b in buckets)


def columnar_enc(text: str, order: list[int]) -> str:
    w = len(order)
    out = []
    for col in order:
        out.append(text[col::w])
    return "".join(out)


def playfair_square(letters: str) -> list[str]:
    return list(letters)


def playfair_enc(text: str, square: list[str]) -> str:
    pos = {ch: (i // 5, i % 5) for i, ch in enumerate(square)}
    norm = letters_only(text, j_to_i=True)
    digraphs = []
    i = 0
    while i < len(norm):
        a = norm[i]
        if i + 1 < len(norm):
            b = norm[i + 1]
            if a == b:
                digraphs.append((a, "X"))
                i += 1
            else:
                digraphs.append((a, b))
                i += 2
        else:
            digraphs.append((a, "X"))
            i += 1
    out = []
    for a, b in digraphs:
        ra, ca = pos[a]
        rb, cb = pos[b]
        if ra == rb:
            ca, cb = (ca + 1) % 5, (cb + 1) % 5
        elif ca == cb:
            ra, rb = (ra + 1) % 5, (rb + 1) % 5
        else:
            ca, cb = cb, ca
        out.append(square[ra * 5 + ca])
        out.append(square[rb * 5 + cb])
    return "".join(out)


def hill_enc(text: str, a: int, b: int, c: int, d: int) -> str:
    norm = letters_only(text)
    if len(norm) % 2 == 1:
        norm += "X"
    out = []
    for i in range(0, len(norm), 2):
        x = ord(norm[i]) - 65
        y = ord(norm[i + 1]) - 65
        out.append(chr(65 + (a * x + b * y) % 26))
        out.append(chr(65 + (c * x + d * y) % 26))
    return "".join(out)


def xor_enc(text: str, key: int) -> str:
    data = text.encode("ascii", "replace")
    return "".join(chr(b ^ key) for b in data)


# --------------------------------------------------------------------------
# Corpus loading and sample generation
# --------------------------------------------------------------------------

def load_books() -> list[str]:
    books = []
    for p in sorted((DATA / "corpus").glob("pg*.txt")):
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 5000:
            books.append(text)
    return books


def random_permutation(rng: random.Random, n: int) -> list[int]:
    p = list(range(n))
    rng.shuffle(p)
    return p


def random_square(rng: random.Random) -> list[str]:
    letters = [chr(65 + i) for i in range(26) if chr(65 + i) != "J"]
    rng.shuffle(letters)
    return letters


def random_invertible_matrix(rng: random.Random) -> tuple[int, int, int, int]:
    while True:
        a, b, c, d = (rng.randrange(26) for _ in range(4))
        det = (a * d - b * c) % 26
        if math.gcd(det, 26) == 1:
            return a, b, c, d


def slice_text(rng: random.Random, book: str, min_len: int = 100, max_len: int = 760) -> str:
    # bias toward shorter samples (classifier runs on 100..600 char inputs)
    r = rng.random()
    if r < 0.55:
        target = rng.randint(min_len, 280)
    elif r < 0.85:
        target = rng.randint(280, 480)
    else:
        target = rng.randint(480, max_len)
    if len(book) <= target + 40:
        return book[:target]
    start = rng.randint(0, len(book) - target - 30)
    end = start + target
    sp = book.find(" ", end, min(len(book), end + 25))
    if sp != -1:
        end = sp
    snippet = book[start:end].strip()
    # avoid starting/ending mid-word
    if start > 0 and book[start - 1] != " ":
        sp2 = snippet.find(" ")
        if sp2 != -1:
            snippet = snippet[sp2 + 1:]
    return snippet if len(snippet) >= min_len else book[start:start + target]


def make_sample(cls_idx: int, rng: random.Random, books: list[str]) -> str:
    book = rng.choice(books)
    if cls_idx == 5:  # RailFence
        # sensible rails count relative to length
        rails = rng.choice([2, 3, 4, 5, 6, 7, 8])
        if rng.random() < 0.35:
            # letters-only variant; ensure enough length
            for _ in range(6):
                text = letters_only(slice_text(rng, book, 140, 760))
                if len(text) >= 100:
                    return rail_fence_enc(text, rails)
        for _ in range(6):
            text = slice_text(rng, book)
            if len(text) >= 100:
                return rail_fence_enc(text, rails)
        return rail_fence_enc(book[:300], rails)
    if cls_idx in (7, 8):  # Playfair, Hill: letters only
        for _ in range(8):
            text = letters_only(slice_text(rng, book, 160, 800), j_to_i=(cls_idx == 7))
            if len(text) < 100:
                continue
            if cls_idx == 7:
                return playfair_enc(text, random_square(rng))
            a, b, c, d = random_invertible_matrix(rng)
            return hill_enc(text, a, b, c, d)
        # fallback using a long chunk of the book
        text = letters_only(book[:600], j_to_i=(cls_idx == 7))
        if cls_idx == 7:
            return playfair_enc(text, random_square(rng))
        a, b, c, d = random_invertible_matrix(rng)
        return hill_enc(text, a, b, c, d)
    if cls_idx == 9:  # Xor
        text = slice_text(rng, book)
        return xor_enc(text, rng.randint(1, 255))

    text = slice_text(rng, book)
    if cls_idx == 0:
        return text
    if cls_idx == 1:
        return caesar_enc(text, rng.randint(1, 25))
    if cls_idx == 2:
        return affine_enc(text, rng.choice(AFFINE_A), rng.randint(0, 25))
    if cls_idx == 3:
        return substitution_enc(text, random_permutation(rng, 26))
    if cls_idx == 4:
        klen = rng.randint(2, 16)
        key = "".join(chr(65 + rng.randrange(26)) for _ in range(klen))
        return vigenere_enc(text, key)
    if cls_idx == 6:  # Columnar
        w = rng.choice([3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        order = random_permutation(rng, w)
        if rng.random() < 0.35:
            lt = letters_only(text)
            if len(lt) >= 100:
                return columnar_enc(lt, order)
        return columnar_enc(text, order)
    raise ValueError(cls_idx)


# --------------------------------------------------------------------------
# NumPy MLP
# --------------------------------------------------------------------------

def init_mlp(rng: np.random.Generator, sizes: list[int]) -> list[np.ndarray]:
    params = []
    for fan_in, fan_out in zip(sizes[:-1], sizes[1:]):
        w = rng.normal(0.0, math.sqrt(2.0 / fan_in), size=(fan_in, fan_out)).astype(np.float32)
        b = np.zeros(fan_out, dtype=np.float32)
        params.append(w)
        params.append(b)
    return params


def forward(params: list[np.ndarray], x: np.ndarray):
    w1, b1, w2, b2, w3, b3 = params
    z1 = x @ w1 + b1
    h1 = np.maximum(z1, 0)
    z2 = h1 @ w2 + b2
    h2 = np.maximum(z2, 0)
    logits = h2 @ w3 + b3
    return z1, h1, z2, h2, logits


def softmax(logits: np.ndarray) -> np.ndarray:
    m = logits.max(axis=1, keepdims=True)
    e = np.exp(logits - m)
    return e / e.sum(axis=1, keepdims=True)


def train_mlp(x_train, y_train, x_val, y_val, seed: int = 20261229):
    rng = np.random.default_rng(seed)
    sizes = [FEATURE_DIM, 64, 32, NUM_CLASSES]
    params = init_mlp(rng, sizes)
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    lr0 = 2e-3
    batch = 128
    epochs = 36
    n = len(x_train)
    step = 0
    best_val = -1.0
    best_params = None

    for epoch in range(epochs):
        perm = rng.permutation(n)
        lr = lr0 * (0.5 * (1 + math.cos(math.pi * epoch / epochs)) * 0.9 + 0.1)
        total_loss = 0.0
        for start in range(0, n, batch):
            idx = perm[start:start + batch]
            xb = x_train[idx]
            yb = y_train[idx]
            z1, h1, z2, h2, logits = forward(params, xb)
            probs = softmax(logits)
            bs = len(idx)
            total_loss += float(-np.log(probs[np.arange(bs), yb] + 1e-9).sum())
            dlogits = probs.copy()
            dlogits[np.arange(bs), yb] -= 1.0
            dlogits /= bs
            w1, b1, w2, b2, w3, b3 = params
            gw3 = h2.T @ dlogits + 1e-4 * w3
            gb3 = dlogits.sum(axis=0)
            dh2 = dlogits @ w3.T
            dz2 = dh2 * (z2 > 0)
            gw2 = h1.T @ dz2 + 1e-4 * w2
            gb2 = dz2.sum(axis=0)
            dh1 = dz2 @ w2.T
            dz1 = dh1 * (z1 > 0)
            gw1 = xb.T @ dz1 + 1e-4 * w1
            gb1 = dz1.sum(axis=0)
            grads = [gw1, gb1, gw2, gb2, gw3, gb3]
            step += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                mhat = m[i] / (1 - beta1 ** step)
                vhat = v[i] / (1 - beta2 ** step)
                p -= lr * mhat / (np.sqrt(vhat) + eps)
        val_acc = float((forward(params, x_val)[-1].argmax(axis=1) == y_val).mean())
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
        if epoch % 4 == 0 or epoch == epochs - 1:
            print(f"  epoch {epoch:2d} loss={total_loss / n:.4f} val_acc={val_acc:.4f}")
    return best_params, best_val


def main() -> None:
    t0 = time.time()
    MODELS.mkdir(parents=True, exist_ok=True)
    books = load_books()
    print(f"loaded {len(books)} books")
    # Hold out the last 6 books for validation so metrics are not in-sample.
    val_books = books[-6:]
    train_books = books[:-6]

    rng = random.Random(1234567)
    train_per_class = 3000
    val_per_class = 500
    t_gen = time.time()
    x_train, y_train, x_val, y_val = [], [], [], []

    def add_samples(books_src, per_class, xs, ys):
        for cls in range(NUM_CLASSES):
            for _ in range(per_class):
                text = make_sample(cls, rng, books_src)
                xs.append(extract_features(text))
                ys.append(cls)
            if per_class >= 500:
                print(f"  class {cls:2d} {CLASSES[cls]:<12} done ({time.time() - t_gen:.1f}s)")

    add_samples(train_books, train_per_class, x_train, y_train)
    add_samples(val_books, val_per_class, x_val, y_val)
    x_train = np.asarray(x_train, dtype=np.float32)
    y_train = np.asarray(y_train, dtype=np.int64)
    x_val = np.asarray(x_val, dtype=np.float32)
    y_val = np.asarray(y_val, dtype=np.int64)
    print(f"generated {len(x_train)} train / {len(x_val)} val samples in {time.time() - t_gen:.1f}s")

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std < 1e-6] = 1.0
    xn_train = (x_train - mean) / std
    xn_val = (x_val - mean) / std
    params, best_val = train_mlp(xn_train, y_train, xn_val, y_val)
    w1, b1, w2, b2, w3, b3 = [p.astype(np.float64) for p in params]
    mean64, std64 = mean.astype(np.float64), std.astype(np.float64)

    # fold standardisation into the first layer
    w1f = (w1 / std64[:, None]).astype(np.float32)
    b1f = (b1 - (mean64 / std64) @ w1).astype(np.float32)
    w2f, b2f = w2.astype(np.float32), b2.astype(np.float32)
    w3f, b3f = w3.astype(np.float32), b3.astype(np.float32)

    # final metrics on the raw (unstandardised) ONNX path
    z1 = x_val @ w1f + b1f
    h1 = np.maximum(z1, 0)
    z2 = h1 @ w2f + b2f
    h2 = np.maximum(z2, 0)
    logits = h2 @ w3f + b3f
    pred = logits.argmax(axis=1)
    acc = float((pred == y_val).mean())
    cm = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]
    for t, p in zip(y_val, pred):
        cm[int(t)][int(p)] += 1
    print(f"validation accuracy (raw path): {acc:.4f}")
    for i, name in enumerate(CLASSES):
        print(f"  {name:<12} recall={cm[i][i] / max(1, sum(cm[i])):.3f}")

    # ---- export ONNX ------------------------------------------------------
    def const(name, arr):
        return numpy_helper.from_array(np.asarray(arr, dtype=np.float32), name=name)

    nodes = [
        helper.make_node("MatMul", ["features", "W1"], ["mm1"]),
        helper.make_node("Add", ["mm1", "B1"], ["z1"]),
        helper.make_node("Relu", ["z1"], ["h1"]),
        helper.make_node("MatMul", ["h1", "W2"], ["mm2"]),
        helper.make_node("Add", ["mm2", "B2"], ["z2"]),
        helper.make_node("Relu", ["z2"], ["h2"]),
        helper.make_node("MatMul", ["h2", "W3"], ["mm3"]),
        helper.make_node("Add", ["mm3", "B3"], ["logits"]),
    ]
    graph = helper.make_graph(
        nodes, "cipher_classifier_mlp",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, ["batch", FEATURE_DIM])],
        [helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["batch", NUM_CLASSES])],
        initializer=[const("W1", w1f), const("B1", b1f), const("W2", w2f),
                     const("B2", b2f), const("W3", w3f), const("B3", b3f)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    out_path = MODELS / "cipher_classifier.onnx"
    onnx.save(model, out_path)

    # verify parity with onnxruntime on the full validation set
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_logits = sess.run(None, {"features": x_val})[0]
    ort_pred = ort_logits.argmax(axis=1)
    par = float((ort_pred == pred).mean())
    ort_acc = float((ort_pred == y_val).mean())
    print(f"onnx parity with numpy: {par:.4f}; onnx val accuracy: {ort_acc:.4f}")

    meta = {
        "classes": CLASSES,
        "feature_dim": FEATURE_DIM,
        "feature_names": FEATURE_NAMES,
        "onnx_input": "features",
        "onnx_output": "logits",
        "architecture": [FEATURE_DIM, 64, 32, NUM_CLASSES],
        "val_accuracy": ort_acc,
        "train_samples": int(len(x_train)),
        "val_samples": int(len(x_val)),
        "confusion_matrix": cm,
        "val_books": [p.name for p in sorted((DATA / "corpus").glob("pg*.txt"))[-6:]],
        "model_bytes": out_path.stat().st_size,
    }
    (MODELS / "classifier_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes) in {time.time() - t0:.1f}s total")


if __name__ == "__main__":
    main()
