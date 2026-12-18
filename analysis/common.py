from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import wilcoxon

from experiments import config as C
from mlstream import evaluate
from mlstream.streams import load_labels

RUNS = C.RECORDS / "runs"
OUT = C.ROOT / "outputs"

MAIN = ["rerun", "frozen", "sketch_budget", "evaluation", "review", "review_text", "reuse_scope", "reuse_large",
        "ablation"]
EARLIER = MAIN[3:]
ABLATION = ["per_label_server", "rerun", "frozen", "sketch_budget", "ablation", "evaluation"]
ABLATION_SPARSE = ["ablation_sparse", *MAIN]

FAMILIES = [f for f in C.SELECTED if f != "BR-SGBT"]
CONTROL = C.CONTROL
ORDER = C.METHODS
THR = {"macro_f1": False, "micro_f1": False, "example_f1": False, "example_acc": False, "hamming_loss": True}
RANK = {"ranking_loss": True, "avg_precision": False}
HEAD = "ma-F1 & mi-F1 & ex-F1 & ex-acc & Ham."
TRIVIAL_SETS = ["all", "none", "top_k", "top_labelset"]
Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def set_runs(path):
    global RUNS
    RUNS = Path(path).resolve()


def find(order, stream, model, seed):
    for e in order:
        f = RUNS / e / f"{stream}__{model}__s{seed}.json"
        if f.exists():
            return f
    return None


def read(f):
    return json.loads(Path(f).read_text())


def scores(f, key="S"):
    return np.load(f.parent / "scores" / (f.stem + ".npz"))[key].astype(np.float32)


def raw_scores(f):
    z = np.load(f.parent / "scores" / (f.stem + ".npz"))
    if "S_raw" in z.files:
        return z["S_raw"].astype(np.float32)
    return np.load(RUNS / "mlbels_raw" / (f.stem + ".npz"))["S_raw"].astype(np.float32)


def labels(stream, seed):
    return load_labels(stream, seed)[0]


def load_labels_and_drifts(stream, seed):
    return load_labels(stream, seed)


def holm(ps):
    ps = np.asarray(ps, dtype=float)
    order = np.argsort(ps)
    out, prev = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        prev = max(prev, min(1.0, (len(ps) - k) * ps[i]))
        out[i] = prev
    return out


def used(d, rule, streams):
    x = d[(d.rule == rule) & d.stream.isin(streams)]
    return x[~x.stream.isin(C.PERMUTED) | (x.seed > 1)]


def per_dataset(d, rule, met, streams, models=None):
    models = models or ORDER
    x = used(d, rule, streams)
    x = x[x.model.isin(models)]
    A = x.groupby(["stream", "model"])[met].mean().unstack()
    dnf = x.groupby(["stream", "model"]).status.apply(lambda v: v.notna().any()).unstack().fillna(False)
    A = A.mask(dnf.reindex_like(A).fillna(False).astype(bool))
    return A.reindex(index=[s for s in streams if s in A.index], columns=[m for m in models if m in A.columns])


def compare(A, low, control=CONTROL):
    R = A.rank(axis=1, ascending=low, na_option="bottom")
    k, N = R.shape[1], R.shape[0]
    fried = stats.friedmanchisquare(*[R[c] for c in R.columns]).pvalue if N >= 3 and k >= 3 else np.nan
    cd = Q05.get(k, np.nan) * np.sqrt(k * (k + 1) / (6 * N))
    others = [m for m in A.columns if m != control]
    ps, ns, sign = [], [], []
    for m in others:
        both = A[[control, m]].dropna()
        diff = (both[control] - both[m]) * (-1 if low else 1)
        ns.append(len(both))
        sign.append(diff.median() if len(diff) else 0.0)
        ps.append(wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else 1.0)
    h = holm(ps) if ps else []
    marks = {m: ("=" if hh >= 0.05 else ("+" if sg > 0 else "-")) for m, hh, sg in zip(others, h, sign)}
    marks[control] = ""
    wins = (R.values == R.min(axis=1).values[:, None]).sum(0)
    return {"rank": R.mean(), "wins": dict(zip(R.columns, wins)), "friedman": fried, "cd": cd, "marks": marks,
            "n": dict(zip(others, ns)), "holm": dict(zip(others, h)), "N": N, "k": k}


def rank_block(As, measures, control=CONTROL):
    return {met: compare(As[met], low, control) for met, low in measures.items()}


def r2(x):
    return float(f"{x:.2f}")


def fmt_rank(rank, mark, best):
    s = f"{rank:.2f}"
    if abs(r2(rank) - best) < 1e-9:
        s = r"\textbf{" + s + "}"
    return s + {"+": r"\sig", "-": r"\wor"}.get(mark, "")


def name(m):
    return r"\must{}" if m == CONTROL else m


def rank_table(blocks, titles, order, measures=THR):
    cols = [(b, met) for b in blocks for met in measures]
    best = [min(r2(b[met]["rank"][m]) for m in order) for b, met in cols]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule"]
    if titles:
        lines += [" & " + " & ".join(r"\multicolumn{5}{c}{" + t + "}" for t in titles) + r" \\",
                  "".join(r"\cmidrule(l" + ("r" if k < len(titles) - 1 else "") + "){" + f"{2 + 5 * k}-{6 + 5 * k}" + "}"
                          for k in range(len(titles)))]
    lines += ["Method & " + " & ".join([HEAD] * len(blocks)) + r" \\", r"\midrule"]
    for m in order:
        cells = [fmt_rank(b[met]["rank"][m], b[met]["marks"][m], bb) for (b, met), bb in zip(cols, best)]
        lines.append(name(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def write_table(name_, body):
    p = OUT / "tables" / name_
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(body.rstrip() + "\n")
    print("wrote", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p, flush=True)


def geomean(x):
    x = np.asarray(list(x), dtype=float)
    return float(np.exp(np.mean(np.log(x)))) if len(x) else float("nan")


def metrics(Y, P):
    return evaluate.metrics(Y, P)


def ranking(Y, S):
    return evaluate.ranking(Y, S)


class Numbers:
    def __init__(self):
        self.lines = []

    def section(self, title):
        self.lines += ["", f"[{title}]"]

    def add(self, key, value):
        self.lines.append(f"{key}: {value}")

    def write(self):
        p = OUT / "numbers.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(self.lines).lstrip() + "\n")
        print("wrote", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p, flush=True)
