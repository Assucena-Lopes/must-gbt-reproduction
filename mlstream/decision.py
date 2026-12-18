from __future__ import annotations

import numpy as np

WINDOW, EVERY, WARMUP = 1000, 50, 100
QUANTILES = np.linspace(0.02, 0.98, 40)


def at_least_one(P, S):
    P = P.copy()
    none = P.sum(1) == 0
    P[np.flatnonzero(none), S[none].argmax(1)] = 1
    return P


def cardinality_threshold(Y, S, window=WINDOW, every=EVERY, warmup=WARMUP):
    n = len(Y)
    P = np.zeros(Y.shape, dtype=np.int8)
    t = 0.5
    for i in range(n):
        if i >= warmup and i % every == 0:
            a = max(0, i - window)
            sc = np.sort(S[a:i].ravel())[::-1]
            k = int(Y[a:i].sum())
            if k == 0:
                t = 1.0
            elif k >= sc.size:
                t = float(sc[-1])
            else:
                t = float((sc[k - 1] + sc[k]) / 2) if sc[k - 1] > sc[k] else float(sc[k - 1])
        P[i] = S[i] >= t
    return P


def _best(sc, yy):
    cand = np.unique(np.clip(np.quantile(sc, QUANTILES), 0.01, 0.99))
    pred = sc[None, :] >= cand[:, None]
    return cand[int(np.argmax(2 * (pred & yy).sum(1) / (pred.sum(1) + yy.sum())))]


def window_threshold(Y, S):
    P = np.zeros(Y.shape, dtype=np.int8)
    t = 0.5
    for i in range(len(Y)):
        if i >= WARMUP and i % EVERY == 0:
            a = max(0, i - WINDOW)
            sc, yy = S[a:i].ravel(), Y[a:i].ravel().astype(bool)
            if yy.sum() >= 5:
                t = float(_best(sc, yy))
        P[i] = S[i] >= t
    return P


def per_label_threshold(Y, S, window=500, min_pos=5):
    n, L = Y.shape
    P = np.zeros(Y.shape, dtype=np.int8)
    th = np.full(L, 0.5)
    for i in range(n):
        if i > 0 and i % EVERY == 0:
            a = max(0, i - window)
            for j in range(L):
                sc, yy = S[a:i, j], Y[a:i, j].astype(bool)
                if yy.sum() < min_pos:
                    continue
                th[j] = _best(sc, yy)
        P[i] = S[i] >= th
    return P


def apply(rule, Y, S, strict=False):
    P = ((S > 0.5) if strict else (S >= 0.5)).astype(np.int8)
    if rule == "cut":
        return P
    if rule == "one":
        return at_least_one(P, S)
    if rule == "pcut":
        return cardinality_threshold(Y, S)
    if rule == "gthr":
        return window_threshold(Y, S)
    if rule == "thr":
        return per_label_threshold(Y, S)
    raise ValueError(rule)
