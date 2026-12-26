from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments import config as C

from . import common as K
from .drift import LABEL, MODELS as DRIFT_MODELS, SEEDS, affected, intervals, micro_f1

BANDS = (("below 5%", 0.0, 0.05), ("5% to 20%", 0.05, 0.20), ("20% or more", 0.20, 1.01))
SHARE = (C.ABLATION_DENSE["full"], C.ABLATION_DENSE["-shared"])


def counts(Y, P):
    Y, P = Y.astype(bool), P.astype(bool)
    return (Y & P).sum(0).astype(float), (~Y & P).sum(0).astype(float), (Y & ~P).sum(0).astype(float)


def per_label(tp, fp, fn):
    den = 2 * tp + fp + fn
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)
    pr = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    rc = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)
    return f1, pr, rc


def decisions(f, m):
    return K.raw_scores(f) > 0.5 if m.startswith("ML-BELS") else K.scores(f) >= 0.5


def band_of(prev, lo, hi):
    return np.flatnonzero((prev >= lo) & (prev < hi))


def _methods(args):
    s, seed, runs = args
    K.set_runs(runs)
    Y = K.labels(s, seed)
    out = {"stream": s, "seed": seed, "prev": Y.mean(0), "f1": {}}
    for fam in K.FAMILIES:
        m = C.SELECTED[fam][C.regime(s)]
        f = K.find(K.MAIN, s, m, seed)
        r = K.read(f) if f is not None else {"status": "missing"}
        out["f1"][C.SHORT[fam]] = None if r.get("status") else per_label(*counts(Y, decisions(f, m)))[0]
    return out


def prevalence_bands(num, workers):
    jobs = [(s, seed, str(K.RUNS)) for s in C.STREAMS for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=4) as pool:
        res = list(pool.imap(_methods, jobs))
    num.section("Macro-F1 by prevalence of the labels over the whole stream (0.5 threshold, protocol of the main ranks)")
    num.add("Labels without positives (summed over datasets and seeds)",
            str(sum(int((r["prev"] == 0).sum()) for r in res)))
    for band, lo, hi in BANDS:
        rows = {}
        for s in C.STREAMS:
            per, dnf, has = {m: [] for m in K.ORDER}, set(), False
            for r in (r for r in res if r["stream"] == s):
                idx = band_of(r["prev"], lo, hi)
                has = has or len(idx) > 0
                for m in K.ORDER:
                    if r["f1"][m] is None:
                        dnf.add(m)
                    elif len(idx):
                        per[m].append(float(r["f1"][m][idx].mean()))
            if has:
                rows[s] = {m: np.nan if m in dnf else float(np.mean(per[m])) for m in K.ORDER}
        A = pd.DataFrame(rows).T[K.ORDER]
        b = K.compare(A, False)
        rk = b["rank"]
        pos = int((rk < rk[K.CONTROL]).sum()) + 1
        marks = list(b["marks"].values())
        num.add(f"{band} ({len(A)} datasets): mean ranks (MuSt-GBT position; significantly better than, worse than)",
                ", ".join(f"{m} {rk[m]:.2f}" for m in rk.sort_values().index)
                + f" ({pos}; {marks.count('+')}, {marks.count('-')})")


def _stable(args):
    seed, runs = args
    K.set_runs(runs)
    Yst = K.labels("moa_part_stationary", seed)
    rows = []
    for s in [x for x in C.DRIFT_STREAMS if x.startswith("moa_part_")]:
        Y, drifts = K.load_labels_and_drifts(s, seed)
        aff = affected(s, Y.shape[1])
        non = [j for j in range(Y.shape[1]) if j not in aff]
        for m in DRIFT_MODELS:
            P = decisions(K.find(K.MAIN, s, m, seed), m)
            Pst = decisions(K.find(K.MAIN, "moa_part_stationary", m, seed), m)
            for k, (a, b, _) in enumerate(intervals(s, drifts, len(Y))):
                for name, YY, PP in (("drifting", Y[:, aff], P[:, aff]), ("not drifting", Y[:, non], P[:, non]),
                                     ("stationary", Yst[:, non], Pst[:, non])):
                    YY, PP = YY.astype(bool), PP.astype(bool)
                    rows.append({"set": name, "stream": s, "seed": seed, "model": LABEL[m], "drift": k,
                                 "drop": micro_f1(YY[a - 2000:a], PP[a - 2000:a]) - micro_f1(YY[b:b + 1000], PP[b:b + 1000])})
    return rows


def stable_labels(num, workers):
    with Pool(min(workers, len(SEEDS))) as pool:
        d = pd.DataFrame([r for rows in pool.imap(_stable, [(seed, str(K.RUNS)) for seed in SEEDS]) for r in rows])
    per = d.groupby(["set", "stream", "model"])["drop"].mean()
    inter = (per.loc["not drifting"] - per.loc["stationary"]).groupby("model").mean()
    drop = per.loc["drifting"].groupby("model").mean()
    others = inter.drop(K.CONTROL)
    num.section("Labels that do not drift on the Part streams with drift (0.5 threshold, first 1,000 instances)")
    num.add("Streams; interference (drop of the labels that do not drift minus the drop on the stationary stream): "
            "MuSt-GBT; range of the other methods",
            f"{d.stream.nunique()}; {inter[K.CONTROL]:+.3f}; {others.min():+.3f} to {others.max():+.3f}")
    num.add("Interference by method", ", ".join(f"{m} {inter[m]:+.3f}" for m in K.ORDER))
    num.add("Drop of the drifting labels, MuSt-GBT", f"{drop[K.CONTROL]:.3f}")


def _share(args):
    s, seed, runs = args
    K.set_runs(runs)
    Y = K.labels(s, seed)
    out = {}
    for name, m in zip(("full", "pl"), SHARE):
        out[name] = per_label(*counts(Y, K.scores(K.find(K.ABLATION, s, m, seed)) >= 0.5))
    return [{"stream": s, "seed": seed, "prev": float(p), "f1": out["full"][0][j] - out["pl"][0][j],
             "pr": out["full"][1][j] - out["pl"][1][j], "rc": out["full"][2][j] - out["pl"][2][j]}
            for j, p in enumerate(Y.mean(0))]


def sharing_bands(num, workers):
    jobs = [(s, seed, str(K.RUNS)) for s in C.ABLATION_DENSE_STREAMS for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=4) as pool:
        d = pd.DataFrame([r for rows in pool.imap(_share, jobs) for r in rows])
    num.section(f"Full method minus one booster per label by prevalence band ({d.stream.nunique()} dense datasets, "
                "0.5 threshold; per dataset the mean over seeds of the mean over the labels of the band)")
    num.add("Labels without positives", str(int((d.prev == 0).sum())))
    for band, lo, hi in BANDS:
        x = d[(d.prev >= lo) & (d.prev < hi)]
        pb = x.groupby(["stream", "seed"])[["f1", "pr", "rc"]].mean().groupby("stream").mean()
        cells = []
        for k in ("f1", "pr", "rc"):
            v = pb[k].dropna()
            cells.append(f"{k} {v.mean():+.3f} (p {wilcoxon(v).pvalue:.3f})")
        num.add(f"{band} ({len(pb)} datasets)", ", ".join(cells))


def run(num, workers=4):
    prevalence_bands(num, workers)
    sharing_bands(num, workers)
    stable_labels(num, workers)
