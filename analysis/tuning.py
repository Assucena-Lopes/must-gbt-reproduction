from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import config as C
from mlstream.streams import load_stream

from . import common as K


def draw():
    rng = np.random.default_rng(C.DRAW_SEED)
    out = {}
    for fam, grid in C.GRIDS.items():
        idx = sorted(rng.choice(len(grid), C.BUDGET, replace=False)) if len(grid) > C.BUDGET else range(len(grid))
        out[fam] = [grid[i] for i in idx]
    return out


def results(folder):
    rows = []
    for f in (K.RUNS / folder).glob("*.json"):
        r = K.read(f)
        row = {"stream": r["stream"], "model": r["model"], "seed": r["seed"]}
        row.update({k: r["overall"][k] for k in C.CRITERIA} if "overall" in r else {k: np.nan for k in C.CRITERIA})
        rows.append(row)
    return pd.DataFrame(rows)


def select(d, configs, streams):
    d = d[d.model.isin(configs) & d.stream.isin(streams)]
    m = d.groupby(["stream", "model"])[list(C.CRITERIA)].mean()
    s = 0
    for met, asc in C.CRITERIA.items():
        T = m[met].unstack().reindex(index=streams, columns=configs)
        s = s + T.rank(axis=1, ascending=asc, na_option="bottom").mean()
    s = (s / len(C.CRITERIA)).reindex(configs)
    return s[s == s.min()].index[0], s


def run(num):
    num.section("Tuning: configurations selected by the mean of the ranks (micro-F1, macro-F1, Hamming loss)")
    sample = draw()
    d = results("tuning")
    expected = {**C.SELECTED, "sGBDT-MO": C.TUNED}
    for fam in C.GRIDS:
        for reg in ("dense", "sparse"):
            best, _ = select(d, sample[fam], C.TUNE[reg])
            num.add(f"{fam}, {reg}", f"{best} ({'matches' if best == expected[fam][reg] else 'DIFFERS'})")
    t = results("sgbt_tuning")
    for reg in ("dense", "sparse"):
        best, _ = select(t, C.SGBT_GRID, C.TUNE[reg])
        num.add(f"BR-SGBT, {reg}", f"{best} ({'matches' if best == C.SELECTED['BR-SGBT'][reg] else 'DIFFERS'})")


def datasets(num):
    num.section("Datasets (n, features, labels, cardinality, fraction of non-zero feature values, regime; "
                "synthetic streams: seed 1, cardinality averaged over the seeds)")
    for s in C.STREAMS:
        if s.startswith("moa_"):
            z = [np.load(C.RECORDS / "labels" / f"{s}__s{seed}.npz") for seed in C.seeds(s)]
            Y, d, nz = z[0]["Y"], int(z[0]["n_features"]), float(z[0]["nonzero"])
            card = float(np.mean([v["Y"].sum(1).mean() for v in z]))
        else:
            X, Y, _ = load_stream(s, 1)
            d, nz, card = X.shape[1], float((X != 0).mean()), float(Y.sum(1).mean())
        rule = "sparse" if nz < C.SPARSE_MAX_NONZERO else "dense"
        num.add(C.DATASET_NAMES[s], f"{len(Y):,}, {d:,}, {Y.shape[1]}, {card:.2f}, {nz:.3f}, {C.regime(s)}"
                + ("" if rule == C.regime(s) else f" (density rule gives {rule})"))
