from __future__ import annotations

import json
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments import config as C
from experiments import decomposition as E
from mlstream import decision
from mlstream.mo_tree import _sigmoid

from . import common as K

FOLDER = "decomposition"
LOW = {"hamming_cut", "rl"}
MEASURES = ["macro_cut", "micro_cut", "hamming_cut", "exf1_cut", "macro_gthr", "macro_thr", "ap", "rl"]
COLS = ["micro_cut", "macro_gthr", "macro_thr", "ap", "rl"]
ROWS = [("in sequence", "A", "B"), ("sum, not mean", "B", "C"), ("unit weights", "C", "D")]
GROUPS = {"All": C.ABLATION_DENSE_STREAMS, "RBF": C.RBF, "Part": C.PART,
          "Real": [s for s in C.ABLATION_DENSE_STREAMS if s not in C.RBF + C.PART]}


def tuning():
    return json.loads((K.RUNS / "decomposition_tuning" / "alpha.json").read_text())


def logits(s, seed, a):
    d = K.RUNS / FOLDER / "comps"
    F0 = np.load(d / f"{E.stem(s, 'A', seed)}.npz")["F0"].astype(float)
    R = {t: np.load(d / f"{E.stem(s, t, seed)}.npz")["R"].astype(float) for t in E.TRAININGS}
    n = E.N_TREES
    return {"A": F0 + E.LR * R["A"], "A(1/40)": F0 + R["A"] / n, "B": F0 + E.LR * R["BC"], "C": F0 + R["BC"] / n,
            "B(alpha)": F0 + a * R["BC"], "D": F0 + R["D"] / n}


def measures(Y, p):
    P = p >= 0.5
    c = K.metrics(Y, P)
    g, t = K.metrics(Y, decision.apply("gthr", Y, p)), K.metrics(Y, decision.apply("thr", Y, p))
    rk = K.ranking(Y, p)
    return {"macro_cut": c["macro_f1"], "micro_cut": c["micro_f1"], "hamming_cut": c["hamming_loss"],
            "exf1_cut": c["example_f1"], "macro_gthr": g["macro_f1"], "macro_thr": t["macro_f1"],
            "ap": rk["avg_precision"], "rl": rk["ranking_loss"], "pos": float(P.mean()), "prev": float(Y.mean())}


def _one(args):
    s, seed, a, runs = args
    K.set_runs(runs)
    Y = K.labels(s, seed)
    z = logits(s, seed, a)
    rows = [{"stream": s, "seed": seed, "variant": v, **measures(Y, _sigmoid(zz))} for v, zz in z.items()]
    same = {}
    for v, name in (("A", "full"), ("D", "bagging")):
        S = K.scores(K.find(K.ABLATION, s, C.ABLATION_DENSE[name], seed))
        same[v] = bool(np.array_equal(K.scores(K.RUNS / FOLDER / f"{E.stem(s, v, seed)}.json"), S))
        rows.append({"stream": s, "seed": seed, "variant": f"{v} saved", **measures(Y, S)})
    return rows, same


def gain(A, first, second, met):
    g = A[first][met] - A[second][met]
    return -g if met in LOW else g


def test(g):
    return wilcoxon(g).pvalue if (g != 0).any() else 1.0


def cell(v, sig=None):
    return "$" + f"{v:+.3f}" + "$" + (r"\sig" if sig is not None and sig < 0.05 else "")


def run(num, workers=4):
    tu = tuning()
    a = tu["alpha"]
    jobs = [(s, seed, a, str(K.RUNS)) for s in C.ABLATION_DENSE_STREAMS for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=4) as pool:
        out = list(pool.imap(_one, jobs))
    d = pd.DataFrame([r for rows, _ in out for r in rows])
    A = {v: x.groupby("stream")[MEASURES + ["pos", "prev"]].mean().reindex(C.ABLATION_DENSE_STREAMS)
         for v, x in d.groupby("variant")}
    holm = {}
    for met in MEASURES:
        ps = [test(gain(A, f, s, met)) for _, f, s in ROWS]
        holm[met] = dict(zip([r[0] for r in ROWS], K.holm(ps)))
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{ma-F1 at 0.5} & mi-F1 & \multicolumn{2}{c}{ma-F1, threshold} & "
             r"\multicolumn{2}{c}{No threshold} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-6}\cmidrule(lr){7-8}\cmidrule(l){9-10}",
             r"Difference & All & RBF & Part & Real & at 0.5 & Window & Per label & AP & RL \\", r"\midrule"]
    for name, f, s in ROWS:
        g = gain(A, f, s, "macro_cut")
        cells = [cell(g.mean(), holm["macro_cut"][name])] + [cell(g[GROUPS[k]].mean()) for k in ("RBF", "Part", "Real")]
        cells += [cell(gain(A, f, s, met).mean(), holm[met][name]) for met in COLS]
        lines.append(name + " & " + " & ".join(cells) + r" \\")
    g = gain(A, "A", "D", "macro_cut")
    lines += [r"\midrule", "total & " + " & ".join([cell(g.mean())] + [cell(g[GROUPS[k]].mean()) for k in ("RBF", "Part", "Real")]
                                                    + [cell(gain(A, "A", "D", met).mean()) for met in COLS]) + r" \\",
              r"\midrule"]
    cells = [cell(gain(A, "A", "B(alpha)", "macro_cut").mean(), test(gain(A, "A", "B(alpha)", "macro_cut"))), "", "", ""]
    cells += [cell(gain(A, "A", "B(alpha)", met).mean(), test(gain(A, "A", "B(alpha)", met))) for met in COLS]
    lines += [r"in sequence\textsuperscript{a} & " + " & ".join(cells) + r" \\", r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_seqabl.tex", "\n".join(lines))

    num.section("Boosting against bagging, step by step (21 dense datasets; gain = first minus second, losses with "
                "the sign changed)")
    for name, f, s in ROWS + [("total", "A", "D"), ("in sequence, selected scale", "A", "B(alpha)"),
                              ("in sequence, scale of the mean", "A(1/40)", "C")]:
        cells = []
        for met in MEASURES:
            g = gain(A, f, s, met)
            p = holm[met][name] if name in holm[met] else test(g)
            cells.append(f"{met} {g.mean():+.3f} ({int((g > 0).sum())}/{int((g == 0).sum())}/{int((g < 0).sum())}; "
                         f"p {p:.2g})")
        num.add(f"{name} ({f} - {s}); Holm over the first three rows of each measure", "; ".join(cells))
    g = gain(A, "A", "B", "macro_cut")
    u = [g[C.RBF].mean(), g[C.PART].mean()] + list(g[GROUPS["Real"]])
    num.add("in sequence, macro-F1 at 0.5 by group (datasets ahead): RBF, Part, real; 9 units (units ahead, p)",
            f"{g[C.RBF].mean():+.3f} ({int((g[C.RBF] > 0).sum())}), {g[C.PART].mean():+.3f} "
            f"({int((g[C.PART] > 0).sum())}), {g[GROUPS['Real']].mean():+.3f} ({int((g[GROUPS['Real']] > 0).sum())}); "
            f"{np.mean(u):+.3f} ({sum(x > 0 for x in u)} of 9, p {wilcoxon(u).pvalue:.3f})")
    num.add("Fraction of pairs predicted positive at 0.5: parallel trees averaged (C), added (B); prevalence",
            f"{A['C']['pos'].mean():.3f}, {A['B']['pos'].mean():.3f}; {A['B']['prev'].mean():.3f}")
    num.add("Scale of the parallel trees on the tuning streams (mean macro-F1 at 0.5): selected; by value",
            f"{a:g}; " + ", ".join(f"{float(k):g} {v:.4f}" for k, v in tu["macro_f1"].items()))
    eq = [v for _, same in out for v in same.values()]
    num.add("Runs of the full method and of bagging that repeat the saved scores of the ablation", f"{sum(eq)} of {len(eq)}")
    num.add("Total, from the saved scores of the ablation / from these runs",
            ", ".join(f"{met} {gain(A, 'A saved', 'D saved', met).mean():+.3f} / {gain(A, 'A', 'D', met).mean():+.3f}"
                      for met in ["macro_cut", "micro_cut", "macro_gthr", "macro_thr", "ap", "rl"]))
