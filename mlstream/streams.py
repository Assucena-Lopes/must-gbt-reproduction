from __future__ import annotations

from pathlib import Path

import numpy as np

from . import arxiv, data, moa_streams, pubmed

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "records" / "labels"


def load_stream(name: str, seed: int):
    if name.startswith("moa_"):
        return moa_streams.load(name, seed)
    if name.startswith("pubmed"):
        X, Y, _, ex = pubmed.load(name)
        return X, Y, sorted(ex["events"].values())
    if name.startswith("arxiv"):
        X, Y, _, ex = arxiv.load(name)
        return X, Y, sorted(ex["events"].values())
    if name.endswith("_ord"):
        X, Y, _ = data.load(name[:-len("_ord")])
        return X, Y, []
    X, Y, _ = data.load(name)
    if seed != 1:
        perm = np.random.default_rng(seed).permutation(len(X))
        X, Y = X[perm], Y[perm]
    return X, Y, []


def load_labels(name: str, seed: int):
    f = LABELS / f"{name}__s{seed}.npz"
    if f.exists():
        z = np.load(f)
        return z["Y"].astype(np.int8), [int(p) for p in z["drifts"]]
    _, Y, drifts = load_stream(name, seed)
    return Y.astype(np.int8), list(drifts)
