#!/usr/bin/env python3
"""Feature extraction for the cipher-type classifier.

This is the reference implementation of the 48-dimensional raw feature
vector.  `src/fingerprint/features.rs` mirrors it exactly; the ONNX model
consumes the raw vector (input normalisation is folded into the first layer
at export time, see train_classifier.py).
"""
from __future__ import annotations

import math
from collections import Counter

import numpy as np

FEATURE_DIM = 48

ENGLISH_FREQ = np.array([
    0.08167, 0.01492, 0.02782, 0.04253, 0.12702, 0.02228, 0.02015, 0.06094,
    0.06966, 0.00153, 0.00772, 0.04025, 0.02406, 0.06749, 0.07507, 0.01929,
    0.00095, 0.05987, 0.06327, 0.09056, 0.02758, 0.00978, 0.02360, 0.00150,
    0.01974, 0.00074,
], dtype=np.float64)

KASISKI_MAX_LETTERS = 600
VOWELS = {0, 4, 8, 14, 20}


def extract_features_from_codepoints(cps: list[int]) -> list[float]:
    n = len(cps)
    counts = [0] * 26
    letters: list[int] = []
    L = 0
    upper = 0
    digits = 0
    spaces = 0
    punct = 0
    non_ascii = 0
    char_freq: Counter[int] = Counter()
    for cp in cps:
        char_freq[cp] += 1
        if 65 <= cp <= 90:
            L += 1
            upper += 1
            counts[cp - 65] += 1
            letters.append(cp - 65)
        elif 97 <= cp <= 122:
            L += 1
            counts[cp - 97] += 1
            letters.append(cp - 97)
        elif 48 <= cp <= 57:
            digits += 1
        elif cp in (32, 9, 10, 13, 11, 12):
            spaces += 1
        elif 33 <= cp <= 126:
            punct += 1
        else:
            non_ascii += 1
    fn = float(max(n, 1))

    # 0 IoC over letters
    if L > 1:
        ioc = sum(c * (c - 1) for c in counts) / (L * (L - 1))
    else:
        ioc = 0.0

    # 1 Shannon entropy (bits) over all characters
    entropy = 0.0
    if n > 0:
        for c in char_freq.values():
            p = c / n
            entropy -= p * math.log2(p)

    # 2 chi-squared distance of letter distribution from English
    chi2 = 0.0
    if L > 0:
        for i in range(26):
            e = ENGLISH_FREQ[i] * L
            chi2 += (counts[i] - e) ** 2 / e
    ln1p_chi2 = math.log1p(chi2)

    # 11 Friedman K
    if L > 1 and L != 26:
        friedman_k = (ioc - 1.0 / L) / (1.0 / 26.0 - 1.0 / L)
        friedman_k = min(50.0, max(-10.0, friedman_k))
    else:
        friedman_k = 0.0

    # 12 key length estimate from IoC mixture
    if L < 2:
        key_est = 1.0
    elif ioc <= 0.0400:
        key_est = 30.0
    elif ioc >= 0.0667:
        key_est = 1.0
    else:
        key_est = (0.0667 - 0.0385) / (ioc - 0.0385)
        key_est = min(30.0, max(1.0, key_est))

    # 13-15 Kasiski features (letters capped at KASISKI_MAX_LETTERS)
    lv = letters[:KASISKI_MAX_LETTERS]
    l2 = len(lv)
    k_max = 0
    k_best = 0
    k_peak = 0.0
    k_max_norm = 0.0
    if l2 >= 8:
        tri = np.empty(l2 - 2, dtype=np.int64)
        a = np.asarray(lv, dtype=np.int64)
        tri[:] = (a[:-2] * 26 + a[1:-1]) * 26 + a[2:]
        T = len(tri)
        total_counts = 0
        num_offsets = 0
        for d in range(2, l2 // 2 + 1):
            if T - d <= 0:
                continue
            c = int(np.count_nonzero(tri[:T - d] == tri[d:]))
            total_counts += c
            num_offsets += 1
            if c > k_max:
                k_max = c
                k_best = d
        if num_offsets > 0:
            mean = total_counts / num_offsets
            k_peak = min(100.0, k_max / (mean + 0.5))
            k_max_norm = k_max / float(l2)

    # 16 bigram IoC over the adjacent letter stream
    bigram_ioc = 0.0
    if len(letters) > 2:
        a = np.asarray(letters, dtype=np.int64)
        bg = a[:-1] * 26 + a[1:]
        bc = np.bincount(bg, minlength=676)
        M = int(len(bg))
        bigram_ioc = float(np.sum(bc * (bc - 1))) / (M * (M - 1))

    # 17 adjacent double letters
    double_ratio = 0.0
    if len(letters) > 1:
        a = np.asarray(letters, dtype=np.int64)
        double_ratio = float(np.count_nonzero(a[:-1] == a[1:])) / (len(letters) - 1)

    vowel_ratio = sum(counts[i] for i in VOWELS) / L if L > 0 else 0.0
    max_freq = max(counts) / L if L > 0 else 0.0
    distinct = sum(1 for c in counts if c > 0) / 26.0
    mean_word_len = L / (spaces + 1.0) if L > 0 else 0.0

    feats = [
        ioc,                                                   # 0
        entropy,                                               # 1
        ln1p_chi2,                                             # 2
        math.log1p(n),                                         # 3
        L / fn,                                                # 4
        digits / fn,                                           # 5
        spaces / fn,                                           # 6
        punct / fn,                                            # 7
        non_ascii / fn,                                        # 8
        (upper / L) if L > 0 else 0.0,                         # 9
        distinct,                                              # 10
        friedman_k,                                            # 11
        math.log1p(key_est),                                   # 12
        k_max_norm,                                            # 13
        math.log1p(k_best),                                    # 14
        k_peak,                                                # 15
        bigram_ioc,                                            # 16
        double_ratio,                                          # 17
        vowel_ratio,                                           # 18
        math.log1p(spaces),                                    # 19
        math.log1p(mean_word_len),                             # 20
        max_freq,                                              # 21
    ]
    for i in range(26):
        feats.append(counts[i] / L if L > 0 else 0.0)
    assert len(feats) == FEATURE_DIM
    return feats


def extract_features(text: str) -> list[float]:
    return extract_features_from_codepoints([ord(c) for c in text])


FEATURE_NAMES = [
    "ioc", "entropy", "ln1p_chi2", "ln1p_len", "alpha_ratio", "digit_ratio",
    "space_ratio", "punct_ratio", "non_ascii_ratio", "upper_ratio",
    "distinct_letter_ratio", "friedman_k", "ln1p_key_len_est",
    "kasiski_max_norm", "ln1p_kasiski_best_offset", "kasiski_peak_ratio",
    "bigram_ioc", "double_letter_ratio", "vowel_ratio", "ln1p_spaces",
    "ln1p_mean_word_len", "max_letter_freq",
] + [f"freq_{chr(65 + i)}" for i in range(26)]
