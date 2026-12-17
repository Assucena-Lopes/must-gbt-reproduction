from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

from experiments import config as C
from mlstream import moa_streams

from . import common as K

SEEDS = (1, 2, 3, 4)
GRADUAL_WIDTH = 2000
STEP, WIN = 250, 500
MODELS = [C.SELECTED[f]["dense"] for f in K.FAMILIES]
OURS = MODELS[0]
LABEL = {C.SELECTED[f]["dense"]: C.SHORT[f] for f in K.FAMILIES}
MEASURES = (("before", False), ("after", False), ("drop", True), ("recovery", True), ("final", False))


def micro_f1(Y, P):
    tp = int((Y & P).sum())
    den = 2 * tp + int((~Y & P).sum()) + int((Y & ~P).sum())
    return 2 * tp / den if den else 1.0


def macro_auc(Y, S):
    vals = []
    for j in range(Y.shape[1]):
        y = Y[:, j]
        npos = int(y.sum())
        nneg = len(y) - npos
        if npos == 0 or nneg == 0:
            continue
        r = rankdata(S[:, j])
        vals.append((r[y].sum() - npos * (npos + 1) / 2) / (npos * nneg))
    return float(np.mean(vals)) if vals else float("nan")


def affected(stream, n_labels):
    if stream.startswith("moa_part_"):
        return moa_streams.drift_info(stream)[0]["labels"]
    return list(range(n_labels))


def intervals(stream, drifts, n):
    width = GRADUAL_WIDTH if "gradual" in stream else 0
    out = []
    for i, p in enumerate(drifts):
        a, b = p - width // 2, p + width // 2
        end = drifts[i + 1] - (GRADUAL_WIDTH // 2 if "gradual" in stream else 0) if i + 1 < len(drifts) else n
        out.append((a, b, end))
    return out


def measures(f, a, b, end):
    final = f(end - 2000, end)
    rec = next((t - b for t in range(b, end - WIN + 1, STEP) if f(t, t + WIN) >= final - 0.02), end - b)
    before = f(a - 2000, a)
    return {"before": before, "after": f(b, b + 3000), "drop": before - f(b, b + 1000), "final": final,
            "recovery": rec, "censored": rec == end - b}


def curve(Y, P):
    return [micro_f1(Y[i:i + STEP], P[i:i + STEP]) for i in range(0, len(Y) - STEP + 1, STEP)]


def collect():
    rows, curves, missing = [], {}, []
    for s in C.DRIFT_STREAMS:
        for seed in SEEDS:
            Y, drifts = K.load_labels_and_drifts(s, seed)
            labs = affected(s, Y.shape[1])
            Ya = Y[:, labs].astype(bool)
            for m in MODELS:
                f = K.find(K.MAIN, s, m, seed)
                if f is None or K.read(f).get("status"):
                    missing.append(f"{s} {m} s{seed}")
                    continue
                S = K.scores(f)
                P = K.raw_scores(f) > 0.5 if m.startswith("ML-BELS") else S >= 0.5
                Pa, Sa = P[:, labs], S[:, labs]
                for k, (a, b, end) in enumerate(intervals(s, drifts, len(Y))):
                    base = {"stream": s, "seed": seed, "model": m, "drift": k}
                    rows.append({**base, "rule": "cut", **measures(lambda lo, hi: micro_f1(Ya[lo:hi], Pa[lo:hi]), a, b, end)})
                    rows.append({**base, "rule": "auc", **measures(lambda lo, hi: macro_auc(Ya[lo:hi], Sa[lo:hi]), a, b, end)})
                curves.setdefault(s, {}).setdefault(m, []).append(curve(Ya, Pa))
    return pd.DataFrame(rows), curves, missing


def compare(d, rule, measure, low=False):
    A = d[d.rule == rule].groupby(["stream", "model"])[measure].mean().unstack()[MODELS].dropna()
    R = (A if low else -A).rank(axis=1).mean()
    others = [m for m in MODELS if m != OURS]
    ps = [wilcoxon(A[OURS] - A[m]).pvalue if (A[OURS] != A[m]).any() else 1.0 for m in others]
    return A, R, dict(zip(others, K.holm(ps)))


def figure(curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .cost import AXIS, BLUE, GREY, GREY2, GRID, INK, INK2, ORANGE

    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.labelcolor": INK2, "axes.labelsize": 7, "pdf.fonttype": 42, "axes.titlesize": 7.2})
    panels = [("moa_rbf_abrupt", "(a) RBF-abrupt: all 10 labels drift"),
              ("moa_part_abrupt_q10", "(b) Part-abrupt-q10: 10 of 20 labels drift")]
    series = [("MuSt-GBT", C.SELECTED["sGBDT-MO"]["dense"], BLUE, "-", 1.7),
              ("BR-LevBag", C.SELECTED["BR-LevBag"]["dense"], ORANGE, "-", 1.0),
              ("MLSAMPkNN", C.SELECTED["MOA-MLSAMPkNN"]["dense"], GREY, (0, (4, 1.6)), 1.0),
              ("ML-BELS", C.SELECTED["ML-BELS"]["dense"], GREY2, (0, (1, 1.3)), 1.2)]
    fig, axes = plt.subplots(1, 2, figsize=(5.17, 1.95), sharey=True)
    for ax, (stream, title) in zip(axes, panels):
        for p in K.load_labels_and_drifts(stream, 1)[1]:
            ax.axvline(p / 1000, color=AXIS, linewidth=0.8, zorder=1)
        for nm, m, col, dash, lw in series:
            c = np.mean(np.array(curves[stream][m], dtype=float), axis=0)
            c = np.convolve(c, np.ones(2) / 2, mode="valid")
            x = (np.arange(len(c)) * STEP + 2 * STEP) / 1000
            ax.plot(x, c, color=col, linestyle=dash, linewidth=lw, zorder=4 if nm == "MuSt-GBT" else 3)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Instances (thousands)")
        ax.set_xlim(0, 20.2)
        ax.set_xticks([0, 5, 10, 15, 20])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=2.5, width=0.6)
        ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Micro-F1, drifting labels")
    handles = [plt.Line2D([], [], color=col, lw=lw, linestyle=dash, label=nm) for nm, _, col, dash, lw in series]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=6.5, handlelength=2.2,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=1.0)
    p = K.OUT / "figures" / "fig_drift.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p, flush=True)


def run(num, order):
    d, curves, missing = collect()
    cols = {meas: compare(d, "cut", meas, low) for meas, low in MEASURES}
    by_name = {LABEL[m]: m for m in MODELS}
    lines = [r"\begin{tabular}{@{}lrrrrr@{}}", r"\toprule", r"Method & Before & After & Drop & Recovery & Final \\", r"\midrule"]
    for nm in order:
        m = by_name[nm]
        cells = []
        for meas, _ in MEASURES:
            A, R, h = cols[meas]
            v = A[m].mean()
            star = "" if m == OURS or h[m] >= 0.05 else r"\sig"
            cells.append((f"{v:,.0f}" if meas == "recovery" else f"{v:.3f}") + star)
        lines.append(K.name(nm) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_drift.tex", "\n".join(lines))
    figure(curves)

    num.section("Behaviour after a drift (drifting labels, 0.5 threshold)")
    num.add("Streams in the comparison", f"{len(cols['after'][0])}; missing or DNF runs: {len(missing)}")
    for meas, _ in MEASURES:
        A, R, h = cols[meas]
        num.add(meas, ", ".join(f"{LABEL[m]} {A[m].mean():.3f} (rank {R[m]:.2f}"
                                + ("" if m == OURS else f", Holm p {h[m]:.3g}") + ")" for m in MODELS))
    A, R, h = compare(d, "auc", "after")
    num.add("AUC of the drifting labels in the first 3,000 instances after the drift",
            ", ".join(f"{LABEL[m]} {A[m].mean():.3f}" + ("" if m == OURS else f" (Holm p {h[m]:.3g})")
                      for m in sorted(MODELS, key=lambda m: R[m])))
    Ar, _, _ = compare(d, "auc", "recovery", low=True)
    num.add("MuSt-GBT, recovery in AUC (instances, mean over the streams)", f"{Ar[OURS].mean():,.0f}")
