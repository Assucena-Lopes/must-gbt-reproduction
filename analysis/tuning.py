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


def nonzero(X):
    return float(X.nnz / np.prod(X.shape)) if hasattr(X, "nnz") else float((X != 0).mean())


def fixed_order(s):
    return s in C.TEMPORAL or s in C.TEXT or s.endswith("_ord")


def prefix(num):
    num.section(f"Regime on the first 200 and 1,000 instances seen by each run (cut at {C.SPARSE_MAX_NONZERO:.0%})")
    reals = [(s, C.seeds(s)) for s in C.REALS + C.TEXT] + [(s, C.TUNE_SEEDS) for s in C.DENSE_TUNE + C.SPARSE_TUNE
                                                            if not s.startswith("moa_")]
    flips = []
    for s, seeds in reals:
        whole = nonzero(load_stream(s, 1)[0])
        vals = []
        for seed in ((1,) if fixed_order(s) else seeds):
            X = load_stream(s, seed)[0]
            vals += [nonzero(X[:p]) for p in (200, 1000)]
        side = whole < C.SPARSE_MAX_NONZERO
        if any((v < C.SPARSE_MAX_NONZERO) != side for v in vals):
            flips.append(s)
        num.add(s, f"whole {whole:.3f}, prefixes {min(vals):.3f} to {max(vals):.3f}")
    num.add(f"Datasets ({len(reals)}) on which a prefix falls on the other side of the cut", ", ".join(flips) or "none")


def zero_edges(num):
    from mlstream import models

    num.section("Sparse regime: features with a single bin edge at zero, and the initial predictor against BR-LR")
    X, Y, _ = load_stream(C.SPARSE[0], 1)
    b = models.build(C.FROZEN["sparse"], Y.shape[1], X.shape[1], seed=1).binner
    qs = np.linspace(0, 1, b.n_bins + 1)[1:-1]
    init = C.ABLATION_SPARSE["init only"]
    lr_wins = []
    for s in C.SPARSE:
        fr = []
        for seed in ((1,) if fixed_order(s) else C.seeds(s)):
            Xw = load_stream(s, seed)[0][:b.warmup]
            Xw = np.asarray(Xw.todense() if hasattr(Xw, "todense") else Xw, dtype=float)
            E = np.quantile(Xw, qs, axis=0)
            fr.append(float(np.mean([np.array_equal(np.unique(E[:, f]), [0.0]) for f in range(E.shape[1])])))
        mac = {}
        for name, order, m in (("MuSt-GBT", K.MAIN, C.FROZEN["sparse"]), ("init", K.ABLATION_SPARSE, init),
                               ("BR-LR", K.MAIN, "BR-LR")):
            v = []
            for seed in C.seeds(s):
                f = K.find(order, s, m, seed)
                v.append(K.metrics(K.labels(s, seed), K.scores(f) >= 0.5)["macro_f1"])
            mac[name] = float(np.mean(v))
        if mac["BR-LR"] > mac["MuSt-GBT"] and mac["BR-LR"] > mac["init"]:
            lr_wins.append(s)
        num.add(s, f"single zero edge {min(fr):.0%} to {max(fr):.0%}; macro-F1 MuSt-GBT {mac['MuSt-GBT']:.3f}, "
                   f"initial predictor alone {mac['init']:.3f}, BR-LR {mac['BR-LR']:.3f}")
    num.add("Sparse datasets on which BR-LR beats both MuSt-GBT and the initial predictor alone",
            f"{len(lr_wins)} of {len(C.SPARSE)}: {', '.join(lr_wins)}")
