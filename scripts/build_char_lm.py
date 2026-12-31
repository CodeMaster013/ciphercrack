#!/usr/bin/env python3
"""Build the tiny character-level autoregressive language model (NLM).

The model is a 6-character-context neural language model with a single
embedding/lookup table per context position and a categorical output:

    logits(next | c0..c5) = sum_j  log P(next | c_j)
    log_probs             = log_softmax(logits)

Each table row is a smoothed conditional log-probability estimated from the
Project Gutenberg corpus.  The graph uses only Gather / Sum / LogSoftmax, so
inference on a whole candidate plaintext is a single batched ONNX Runtime
call (one row per character) that takes well under a millisecond.

Output: models/char_lm.onnx, models/char_lm_meta.json
"""
from __future__ import annotations

import json
import math
import pathlib
import random
from collections import Counter

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

V = 29          # 0-25 letters, 26 space, 27 other, 28 BOS/pad
BOS = 28
K = 6           # context length
ALPHA = 8.0     # Dirichlet smoothing strength toward the unigram distribution


def encode(text: str) -> list[int]:
    out = []
    for ch in text:
        o = ord(ch)
        if 65 <= o <= 90:
            out.append(o - 65)
        elif 97 <= o <= 122:
            out.append(o - 97)
        elif ch in " \t\n\r":
            out.append(26)
        else:
            out.append(27)
    return out


def load_books() -> list[list[int]]:
    books = []
    for p in sorted((DATA / "corpus").glob("pg*.txt")):
        raw = p.read_bytes()
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        seq = encode(text)
        if len(seq) > 1000:
            books.append(seq)
    return books


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    books = load_books()
    uni = np.zeros(V, dtype=np.float64)
    bi = np.zeros((V, V), dtype=np.float64)  # [prev, next]
    for seq in books:
        arr = np.asarray(seq, dtype=np.int64)
        uni += np.bincount(arr, minlength=V)
        prev = arr[:-1]
        nxt = arr[1:]
        np.add.at(bi, (prev, nxt), 1.0)
    uni_p = (uni + 1.0) / (uni.sum() + V)
    bi[BOS, :] = uni
    # interpolated conditional probabilities
    p = np.zeros((V, V), dtype=np.float64)
    for prev in range(V):
        denom = bi[prev].sum() + ALPHA
        p[prev] = (bi[prev] + ALPHA * uni_p) / denom
    p = np.clip(p, 1e-9, 1.0)
    table = np.log(p).astype(np.float32)  # [prev, next]

    nodes = []
    for j in range(K):
        nodes.append(helper.make_node("Gather", ["table", f"c{j}"], [f"g{j}"], axis=0))
    nodes.append(helper.make_node("Sum", [f"g{j}" for j in range(K)], ["sum_logits"]))
    nodes.append(helper.make_node(
        "Mul", ["sum_logits", "scale"], ["logits"]))
    nodes.append(helper.make_node("LogSoftmax", ["logits"], ["log_probs"], axis=1))
    scale = numpy_helper.from_array(np.array(1.0 / K, dtype=np.float32), name="scale")
    inputs = [helper.make_tensor_value_info(f"c{j}", TensorProto.INT64, ["T"]) for j in range(K)]
    outputs = [helper.make_tensor_value_info("log_probs", TensorProto.FLOAT, ["T", V])]
    graph = helper.make_graph(
        nodes, "char_context_lm", inputs, outputs,
        initializer=[numpy_helper.from_array(table, name="table"), scale],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    onnx.checker.check_model(model)
    onnx.save(model, MODELS / "char_lm.onnx")

    # ---- reference scores / validation with onnxruntime -------------------
    import onnxruntime as ort

    sess = ort.InferenceSession(str(MODELS / "char_lm.onnx"), providers=["CPUExecutionProvider"])

    def nlm_score(ids: list[int]) -> float:
        ids = [BOS] + ids
        t = len(ids)
        ctx = np.full((t, K), BOS, dtype=np.int64)
        for i in range(t):
            for j in range(K):
                k = i - (K - 1) + j
                ctx[i, j] = ids[k] if k >= 0 else BOS
        feeds = {f"c{j}": ctx[:, j].astype(np.int64) for j in range(K)}
        out = sess.run(None, feeds)[0]  # [t+? , V]
        # first row is context for BOS position, not needed; rows 1..t predict ids[1..t]
        total = 0.0
        for i in range(1, t):
            # context ending at position i-1 -> ctx[i-1]
            total += float(out[i - 1, ids[i]])
        return total / (t - 1)

    rng = random.Random(4242)
    eng_scores = []
    texts = []
    for seq in books:
        start = rng.randrange(0, max(1, len(seq) - 300))
        texts.append(seq[start:start + 300])
    for seq in texts[:80]:
        eng_scores.append(nlm_score(seq))
    rnd_scores = []
    for _ in range(80):
        seq = [rng.randrange(26) for _ in range(300)]
        rnd_scores.append(nlm_score(seq))
    eng_ref = float(np.mean(eng_scores))
    rnd_ref = float(np.mean(rnd_scores))
    meta = {
        "vocab_size": V, "bos_id": BOS, "context_len": K,
        "english_ref": eng_ref, "random_ref": rnd_ref,
        "english_std": float(np.std(eng_scores)), "random_std": float(np.std(rnd_scores)),
        "note": "mean natural-log probability per character",
    }
    (MODELS / "char_lm_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote models/char_lm.onnx ({len(model.SerializeToString())} bytes), "
          f"english_ref={eng_ref:.4f}, random_ref={rnd_ref:.4f}")


if __name__ == "__main__":
    main()
