from __future__ import annotations

from multiprocessing import Pool

import numpy as np
from scipy.stats import wilcoxon

from experiments import config as C
from mlstream import decision

from . import common as K

INIT = {"dense": C.ABLATION_DENSE["init only"], "sparse": C.ABLATION_SPARSE["init only"]}
ORDER = {"A": K.ABLATION_SPARSE, "B": ["roots_only"], "C": K.MAIN}
GROUPS = {"dense real": [s for s in C.REALS + C.TEXT if C.regime(s) == "dense"],
          "sparse real": [s for s in C.REALS + C.TEXT if C.regime(s) == "sparse"], "RBF": C.RBF, "Part": C.PART}


def model(v, s):
    reg = C.regime(s)
    return {"A": INIT[reg], "B": C.ROOTS_ONLY[reg], "C": C.FROZEN[reg]}[v]


def _one(args):
    s, seed, runs, real = args
    K.set_runs(runs)
    Y = K.labels(s, seed)
    out, S = {"stream": s, "seed": seed}, {}
    for v in "ABC":
        f = K.find(ORDER[v], s, model(v, s), seed)
        S[v] = K.scores(f)
        out[v] = K.metrics(Y, S[v] >= 0.5)["macro_f1"]
        if real and v in "AC":
            out[v + "_thr"] = K.metrics(Y, decision.apply("thr", Y, S[v]))["macro_f1"]
    diff = np.flatnonzero((S["B"] != S["C"]).any(1))
    out["first_split"] = int(diff[0]) - 1 if len(diff) else None
    return out


def run(num, workers=4):
    real = set(GROUPS["dense real"] + GROUPS["sparse real"])
    jobs = [(s, seed, str(K.RUNS), s in real) for g in GROUPS.values() for s in g for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=4) as pool:
        rows = list(pool.imap(_one, jobs))
    per = {}
    for r in rows:
        per.setdefault(r["stream"], []).append(r)
    mean = {s: {k: float(np.mean([r[k] for r in rs])) for k in rs[0] if k in ("A", "B", "C", "A_thr", "C_thr")}
            for s, rs in per.items()}

    num.section("Initial predictor alone (A), roots only (B) and the full method (C), macro-F1 at 0.5")
    for g, ss in GROUPS.items():
        num.add(f"{g} ({len(ss)}): mean C - A, B - A, C - B (datasets with C above B)",
                ", ".join(f"{np.mean([mean[s][a] - mean[s][b] for s in ss]):+.3f}" for a, b in (("C", "A"), ("B", "A"),
                                                                                              ("C", "B")))
                + f" ({sum(mean[s]['C'] > mean[s]['B'] for s in ss)})")
    dense = GROUPS["dense real"]
    num.add("dense real, C - A by dataset (instances)",
            ", ".join(f"{s} {mean[s]['C'] - mean[s]['A']:+.3f}" for s in dense))
    reals = GROUPS["dense real"] + GROUPS["sparse real"]
    ca = [mean[s]["C"] - mean[s]["A"] for s in reals]
    cb = [mean[s]["C"] - mean[s]["B"] for s in dense]
    p = [wilcoxon(ca).pvalue, wilcoxon([x for x in cb if x != 0]).pvalue]
    h = K.holm(p)
    num.add("C - B on the dense real datasets: datasets with a difference, all positive, p, Holm p (over C - A on the "
            "17 real and C - B on the 7 dense real)",
            f"{sum(x != 0 for x in cb)}, {all(x > 0 for x in cb if x != 0)}, {p[1]:.4f}, {h[1]:.4f}")
    splits = [r["first_split"] for r in rows if r["first_split"] is not None]
    num.add("First split of the full method (instance; runs without a split)",
            f"{min(splits)} to {max(splits)}; {sum(r['first_split'] is None for r in rows)} "
            f"({', '.join(sorted({r['stream'] for r in rows if r['first_split'] is None}))})")
    thr = {s: mean[s]["C_thr"] - mean[s]["A_thr"] for s in reals}
    sp = GROUPS["sparse real"]
    num.add("Per-label threshold, C - A: mean on the sparse real (and at 0.5), mean on the 17 real, datasets above",
            f"{np.mean([thr[s] for s in sp]):+.3f} ({np.mean([mean[s]['C'] - mean[s]['A'] for s in sp]):+.3f}), "
            f"{np.mean(list(thr.values())):+.3f}, {sum(x > 0 for x in thr.values())} of {len(thr)}")
