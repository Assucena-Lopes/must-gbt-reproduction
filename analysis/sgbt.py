from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments import config as C
from mlstream import decision

from . import common as K

SG = "BR-SGBT"
FOLDER = "sgbt_evaluation"


def collect():
    rows = []
    for s in C.STREAMS:
        for seed in (1, 2, 3, 4):
            f = K.find([FOLDER], s, C.SELECTED[SG][C.regime(s)], seed)
            if f is None:
                continue
            base = {"stream": s, "seed": seed, "model": SG}
            r = K.read(f)
            if r.get("status"):
                rows.append({**base, "rule": "cut", "status": r["status"]})
                continue
            Y = K.labels(s, seed)
            S = K.scores(f)
            assert S.shape == Y.shape, (f.name, S.shape, Y.shape)
            rows.append({**base, "rule": "cut", "status": None, "cpu_s": r.get("cpu_time_s"), **K.metrics(Y, S >= 0.5)})
    return pd.DataFrame(rows)


def finished_all_seeds(ds):
    ok = ds.groupby("stream").apply(lambda v: len(v) == 4 and v.status.isna().all())
    return [s for s in C.STREAMS if ok.get(s, False)]


def run(num, d, order):
    ds = collect()
    dd = pd.concat([d, ds], ignore_index=True)
    As = {met: K.per_dataset(dd, "cut", met, C.STREAMS, [K.CONTROL, SG]) for met in K.THR}
    streams = [s for s in C.STREAMS if all(s in A.index and A.loc[s].notna().all() for A in As.values())]
    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{ma-F1} & \multicolumn{2}{c}{mi-F1} & \multicolumn{2}{c}{Ham.} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(l){6-7}",
             r"Dataset & \must{} & SGBT & \must{} & SGBT & \must{} & SGBT \\", r"\midrule"]
    for s in streams:
        row = []
        for met in ("macro_f1", "micro_f1", "hamming_loss"):
            a, b = float(f"{As[met].at[s, K.CONTROL]:.3f}"), float(f"{As[met].at[s, SG]:.3f}")
            wa, wb = (a < b, b < a) if K.THR[met] else (a > b, b > a)
            row += [(r"\textbf{%.3f}" if wa else "%.3f") % a, (r"\textbf{%.3f}" if wb else "%.3f") % b]
        lines.append(C.DATASET_NAMES[s] + " & " + " & ".join(row) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_sgbt.tex", "\n".join(lines))
    order10 = K.ORDER + [SG]
    b10 = K.rank_block({met: K.per_dataset(dd, "cut", met, C.STREAMS, order10) for met in K.THR}, K.THR)
    K.write_table("tab_app_k10.tex", K.rank_table([b10], None, order + [SG]))

    num.section("BR-SGBT")
    f4 = finished_all_seeds(ds)
    num.add("Datasets on which BR-SGBT finishes the four seeds", f"{len(f4)}: {', '.join(f4)}")
    num.add("Datasets of the pairwise table (all seeds of the main tables)", len(streams))
    for met, low in K.THR.items():
        A = As[met].loc[streams]
        diff = (A[SG] - A[K.CONTROL]) if low else (A[K.CONTROL] - A[SG])
        w, t, l_ = int((diff > 0).sum()), int((diff == 0).sum()), int((diff < 0).sum())
        p = wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else float("nan")
        lost = [s for s in streams if diff[s] < 0]
        num.add(f"{met}: MuSt-GBT wins/ties/losses, Wilcoxon p, datasets where BR-SGBT is better",
                f"{w}/{t}/{l_}, p = {p:.3g}, {', '.join(lost)}")
    pcut(num, streams)
    from . import reference
    for line in reference.lines(reference.REF / "mac"):
        num.add("Reference run, evaluation machine against the server", line)
    num.add("Ten methods, 31 datasets: Nemenyi CD", f"{b10['macro_f1']['cd']:.2f}")
    num.add("Ten methods: MuSt-GBT has the best mean rank on every measure",
            all(K.r2(b10[m]["rank"][K.CONTROL]) == min(K.r2(v) for v in b10[m]["rank"]) for m in K.THR))
    return ds


def pcut(num, streams):
    rows = []
    for s in streams:
        for seed in (1, 2, 3, 4) if s not in C.PERMUTED else (2, 3, 4):
            Y = K.labels(s, seed).astype(np.int8)
            for name, order, m in ((K.CONTROL, K.MAIN, C.model_of("sGBDT-MO", s)), (SG, [FOLDER], C.SELECTED[SG][C.regime(s)])):
                f = K.find(order, s, m, seed)
                rows.append({"stream": s, "seed": seed, "model": name,
                             **K.metrics(Y, decision.cardinality_threshold(Y, K.scores(f)))})
    d = pd.DataFrame(rows).groupby(["stream", "model"]).mean(numeric_only=True)
    cells = []
    for met in ("macro_f1", "micro_f1", "example_f1", "example_acc"):
        A = d[met].unstack()
        diff = A[K.CONTROL] - A[SG]
        cells.append(f"{met} {int((diff > 0).sum())}/{int((diff < 0).sum())}, p = {wilcoxon(diff).pvalue:.2g}")
    num.add(f"Cardinality threshold, {len(streams)} datasets: MuSt-GBT wins/losses, Wilcoxon p", "; ".join(cells))
    num.add("Cardinality threshold, medical: micro-F1 of BR-SGBT / MuSt-GBT",
            f"{d.at[('medical_ord', SG), 'micro_f1']:.3f} / {d.at[('medical_ord', K.CONTROL), 'micro_f1']:.3f}")
