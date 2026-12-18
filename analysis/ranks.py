from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments import config as C
from mlstream import evaluate

from . import common as K

RULES = ("cut", "native", "ranking", "ranking_json")


def _one(args):
    stream, seed, order, selection, runs = args
    K.set_runs(runs)
    rows, Y = [], None
    for fam in K.FAMILIES:
        m = selection[fam][C.regime(stream)]
        f = K.find(order, stream, m, seed)
        base = {"stream": stream, "seed": seed, "model": C.SHORT[fam]}
        if f is None:
            continue
        r = K.read(f)
        if r.get("status"):
            rows += [{**base, "rule": rule, "status": r["status"]} for rule in RULES]
            continue
        if Y is None:
            Y = K.labels(stream, seed)
        S = K.scores(f)
        assert S.shape == Y.shape, (f.name, S.shape, Y.shape)
        if fam == "ML-BELS":
            Srank = K.raw_scores(f)
            strict = Srank > 0.5
        else:
            Srank, strict = S, S >= 0.5
        cut, native, rk = K.metrics(Y, strict), K.metrics(Y, S >= 0.5), K.ranking(Y, Srank)
        ov = r.get("overall", {})
        b = {**base, "status": None, "cpu_s": r.get("cpu_time_s")}
        rows += [{**b, "rule": "cut", **cut}, {**b, "rule": "native", **native},
                 {**b, "rule": "ranking", **{k: rk[k] for k in K.RANK}},
                 {**b, "rule": "ranking_json", **{k: ov.get(k) for k in K.RANK}}]
    if Y is None:
        Y = K.labels(stream, seed)
    tb = evaluate.trivial_baselines(Y)
    P, F = tb["prior"]
    b = {"stream": stream, "seed": seed, "model": "trivial", "status": None}
    cut, rk = K.metrics(Y, P), K.ranking(Y, F)
    rows += [{**b, "rule": "cut", **cut}, {**b, "rule": "native", **cut}, {**b, "rule": "ranking", **{k: rk[k] for k in K.RANK}}]
    for t in K.TRIVIAL_SETS:
        mm = K.metrics(Y, tb[t][0])
        rows += [{**b, "model": f"trivial:{t}", "rule": rule, **mm} for rule in ("cut", "native")]
    return rows


def collect(order=K.MAIN, selection=C.SELECTED, workers=4):
    jobs = [(s, seed, order, selection, str(K.RUNS)) for s in C.STREAMS for seed in C.seeds(s)]
    with Pool(workers) as pool:
        rows = [r for rs in pool.imap(_one, jobs) for r in rs]
    return pd.DataFrame(rows)


def matrices(d, rule, measures, streams=None, models=None):
    streams = streams or C.STREAMS
    return {met: K.per_dataset(d, rule, met, streams, models) for met in measures}


def families(A):
    rest = A.drop(index=C.RBF + C.PART)
    u = pd.DataFrame([A.loc[C.RBF].mean(skipna=False), A.loc[C.PART].mean(skipna=False)], index=["RBF", "Part"])
    return pd.concat([u, rest])


def complete_streams(d):
    full = {**matrices(d, "cut", K.THR), **matrices(d, "ranking", K.RANK)}
    return [s for s in C.STREAMS if all(A.loc[s].notna().all() for A in full.values())]


def method_order(all31):
    return sorted(K.ORDER, key=lambda m: (m != K.CONTROL, K.r2(all31["macro_f1"]["rank"][m])))


def group_table(blocks, measures, titles, order):
    groups = list(C.GROUPS)
    cols = [(blocks[g], met) for met in measures for g in groups]
    best = [min(K.r2(b[met]["rank"][m]) for m in order) for b, met in cols]
    sizes = [f"({len(C.GROUPS[g])})" for g in groups]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}", r"\toprule",
             " & " + " & ".join(r"\multicolumn{5}{c}{" + t + "}" for t in titles) + r" \\",
             "".join(r"\cmidrule(l" + ("r" if k < len(titles) - 1 else "") + "){" + f"{2 + 5 * k}-{6 + 5 * k}" + "}"
                     for k in range(len(titles))),
             "Method & " + " & ".join(groups * len(measures)) + r" \\",
             " & " + " & ".join(sizes * len(measures)) + r" \\", r"\midrule"]
    for m in order:
        lines.append(K.name(m) + " & " + " & ".join(K.fmt_rank(b[met]["rank"][m], b[met]["marks"][m], bb)
                                                    for (b, met), bb in zip(cols, best)) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


ABBR = [r"\must{}", "SAMP", "ARkNN", "BELS", "ARF", "MLHAT", "SRP", "LB", "LR"]
BREAK_AFTER = {C.PART[-1], C.PERMUTED[-1], C.TEMPORAL[-1]}


def best_trivial(d, met, low):
    allt = K.per_dataset(d, "cut", met, C.STREAMS, models=["trivial"] + [f"trivial:{t}" for t in K.TRIVIAL_SETS])
    return allt.min(axis=1) if low else allt.max(axis=1), allt


def per_dataset_table(d, met, low, trivial=False):
    A = K.per_dataset(d, "cut", met, C.STREAMS)
    T = best_trivial(d, met, low)[0] if trivial else None
    x = K.used(d, "cut", C.STREAMS)
    x = x[x.model.isin(K.ORDER)]
    sd = x.groupby(["stream", "model"])[met].std(ddof=1).unstack().reindex_like(A)
    nd = x.groupby(["stream", "model"]).status.agg(lambda v: f"{v.notna().sum()}/{len(v)}").unstack()
    head = ABBR + (["Triv."] if trivial else [])
    lines = [r"\begin{tabular}{@{}l" + "r" * len(head) + "@{}}", r"\toprule", "Dataset & " + " & ".join(head) + r" \\",
             r"\midrule"]
    for s, row in A.iterrows():
        best = row.min() if low else row.max()
        cells = []
        for m, v in row.items():
            if pd.isna(v):
                cells.append(r"\dnf{" + nd.at[s, m] + "}")
                continue
            txt = f"{v:.3f}"
            cells.append((r"\textbf{" + txt + "}" if v == best else txt) + r"\sd{" + f"{sd.at[s, m]:.3f}"[1:] + "}")
        if trivial:
            cells.append(f"{T[s]:.3f}")
        lines.append(C.DATASET_NAMES[s] + " & " + " & ".join(cells) + r" \\")
        if s in BREAK_AFTER:
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def beats(A, ref, low):
    B = A.lt(ref, axis=0) if low else A.gt(ref, axis=0)
    return B & A.notna()


def trivial_counts(d, met, low):
    A = K.per_dataset(d, "cut", met, C.STREAMS)
    T = K.per_dataset(d, "cut", met, C.STREAMS, models=["trivial"])["trivial"]
    best = best_trivial(d, met, low)[0]
    return beats(A, T, low).sum(), beats(A, best, low).sum()


def trivial_numbers(num, d, all31):
    A = K.per_dataset(d, "cut", "macro_f1", C.STREAMS)
    best, allt = best_trivial(d, "macro_f1", False)
    which = allt.apply(lambda r: " = ".join(c.replace("trivial:", "") for c in r.index if r[c] == r.max()), axis=1)
    num.add("macro_f1: best trivial predictor per dataset (datasets)",
            ", ".join(f"{w} {n}" for w, n in which.value_counts().items())
            + "; " + ", ".join(f"{s} {w}" for s, w in which.items() if w != which.value_counts().index[0]))
    none = [s for s in C.STREAMS if not beats(A.loc[[s]], best.loc[[s]], False).any(axis=None)]
    num.add("macro_f1: datasets on which no method beats the best trivial predictor", f"{len(none)}: {', '.join(none)}")
    top = A.max(axis=1)
    won = [s for s in C.STREAMS if A.at[s, K.CONTROL] == top[s]]
    num.add("macro_f1: datasets on which MuSt-GBT has the best value (synthetic, real); of them, above the best trivial",
            f"{len(won)} ({sum(s in C.RBF + C.PART for s in won)}, {sum(s not in C.RBF + C.PART for s in won)}); "
            f"{sum(A.at[s, K.CONTROL] > best[s] for s in won)}")
    num.add("Part streams, mean macro-F1: predicting all labels / MuSt-GBT",
            f"{allt.loc[C.PART, 'trivial:all'].mean():.3f} / {A.loc[C.PART, K.CONTROL].mean():.3f}")


def unit_numbers(num, d, complete):
    rk = matrices(d, "ranking", K.RANK, complete)
    for met in K.RANK:
        b = K.compare(rk[met], K.RANK[met])
        num.add(f"{len(complete)} complete datasets, {met}: mean ranks",
                ", ".join(f"{m} {b['rank'][m]:.2f} ({b['marks'][m]})" for m in K.ORDER))
    cuts = {"11 units": {m: families(A.loc[complete]) for m, A in matrices(d, "cut", K.THR).items()},
            f"{len(C.REALS + C.TEXT)} real datasets": matrices(d, "cut", K.THR, C.REALS + C.TEXT)}
    for name, As in cuts.items():
        for met, low in K.THR.items():
            A = As[met]
            b = K.compare(A, low)
            r = b["rank"]
            pos = int((r < r[K.CONTROL]).sum()) + 1
            lr = A[[K.CONTROL, "BR-LR"]].dropna()
            dl = (lr["BR-LR"] - lr[K.CONTROL]) if low else (lr[K.CONTROL] - lr["BR-LR"])
            num.add(f"{name} ({len(A)}), {met}: MuSt-GBT rank (position), Friedman p, significantly better than, "
                    f"against BR-LR wins/losses (Holm p)",
                    f"{r[K.CONTROL]:.2f} ({pos}), {b['friedman']:.2g}, "
                    f"{[m for m, v in b['marks'].items() if v == '+']}, {int((dl > 0).sum())}/{int((dl < 0).sum())} "
                    f"({b['holm']['BR-LR']:.3g}); ahead: "
                    + ", ".join(f"{m} {r[m]:.2f}" for m in r.index if r[m] < r[K.CONTROL]))


def cd_plot(ranks, cd, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, axis = "#1f1f1f", "#5c5c5c", "#8a8a8a"
    r = ranks.sort_values()
    k = len(r)

    def groups(r):
        vals, out = list(r.values), []
        for i in range(len(vals)):
            j = max(jj for jj in range(i, len(vals)) if vals[jj] - vals[i] < cd)
            if j > i and not any(a <= i and j <= b for a, b in out):
                out.append((i, j))
        return out

    plt.rcParams.update({"font.family": "Helvetica", "font.size": 8})
    nl = (k + 1) // 2
    gs = groups(r)
    fig, ax = plt.subplots(figsize=(372 / 72.27, 0.42 + 0.17 * nl + 0.12 * len(gs)))
    lo, hi = 1, k
    ax.set_xlim(lo - 2.6, hi + 2.6)
    top = 0.0
    ax.hlines(top, lo, hi, color=ink, lw=0.8)
    for i in range(lo, hi + 1):
        ax.vlines(i, top, top + 0.06, color=ink, lw=0.8)
        ax.text(i, top + 0.1, str(i), ha="center", va="bottom", fontsize=7, color=muted)
    ax.plot([lo, lo + cd], [top + 0.42, top + 0.42], color=ink, lw=1.2)
    for x in (lo, lo + cd):
        ax.vlines(x, top + 0.38, top + 0.46, color=ink, lw=0.8)
    ax.text(lo + cd / 2, top + 0.5, f"CD = {cd:.2f}", ha="center", va="bottom", fontsize=7, color=ink)
    gy = [top - 0.12 - 0.1 * g for g in range(len(gs))]
    for (i, j), y in zip(gs, gy):
        ax.plot([r.iloc[i] - 0.04, r.iloc[j] + 0.04], [y, y], color=ink, lw=1.8, solid_capstyle="round")
    base = (gy[-1] if gy else top) - 0.16
    for i, (nm, rank) in enumerate(r.items()):
        left = i < nl
        y = base - (i if left else k - 1 - i) * 0.17
        xt = lo - 0.25 if left else hi + 0.25
        ax.plot([rank, rank, xt], [top, y, y], color=axis, lw=0.7)
        ax.text(xt + (-0.06 if left else 0.06), y, f"{nm} ({rank:.2f})", ha="right" if left else "left", va="center",
                fontsize=8, color=ink, fontweight="bold" if nm == K.CONTROL else "normal")
    ax.set_ylim(base - (nl - 1) * 0.17 - 0.12, top + 0.68)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("wrote", path.relative_to(C.ROOT) if path.is_relative_to(C.ROOT) else path, flush=True)


def run(num, d=None):
    d = collect() if d is None else d
    all31 = K.rank_block(matrices(d, "cut", K.THR), K.THR)
    complete = complete_streams(d)
    comp = K.rank_block(matrices(d, "cut", K.THR, complete), K.THR)
    fam = K.rank_block({m: families(A) for m, A in matrices(d, "cut", K.THR).items()}, K.THR)
    order = method_order(all31)
    K.write_table("tab_main.tex", K.rank_table([all31, comp], [f"All {len(C.STREAMS)} datasets",
                                                               f"{len(complete)} complete datasets"], order))
    K.write_table("tab_app_families.tex", K.rank_table([fam], None, order))
    by_group = {g: K.rank_block(matrices(d, "cut", K.THR, ss), K.THR) for g, ss in C.GROUPS.items()}
    K.write_table("tab_groups.tex", group_table(by_group, ["macro_f1", "micro_f1"], ["Macro-F1", "Micro-F1"], order))
    K.write_table("tab_app_groups_ex.tex", group_table(by_group, ["example_f1", "example_acc"],
                                                       ["Example-based F1", "Example-based accuracy"], order))
    K.write_table("tab_app_groups_ham.tex", group_table(by_group, ["hamming_loss"], ["Hamming loss"], order))
    for met, fname in (("macro_f1", "tab_app_macro.tex"), ("micro_f1", "tab_app_micro.tex"),
                       ("hamming_loss", "tab_app_hamming.tex")):
        K.write_table(fname, per_dataset_table(d, met, K.THR[met], met == "macro_f1"))
    for met, tag in (("macro_f1", "macro"), ("micro_f1", "micro")):
        b = all31[met]
        cd_plot(b["rank"], b["cd"], K.OUT / "figures" / f"fig_cd_cut_{tag}.pdf")

    num.section("Main comparison, 0.5 threshold, 31 datasets")
    for met in K.THR:
        b = all31[met]
        num.add(f"{met}: mean ranks", ", ".join(f"{m} {b['rank'][m]:.2f}" for m in order))
        num.add(f"{met}: wins of MuSt-GBT", b["wins"][K.CONTROL])
        num.add(f"{met}: Friedman p, Nemenyi CD", f"{b['friedman']:.1e}, {b['cd']:.2f} (N = {b['N']}, k = {b['k']})")
        num.add(f"{met}: Holm-adjusted Wilcoxon p of MuSt-GBT against each method",
                ", ".join(f"{m} {b['holm'][m]:.3g} ({b['marks'][m]})" for m in order if m != K.CONTROL))
    nat = K.rank_block(matrices(d, "native", K.THR), K.THR)
    num.add("ML-BELS with its forced label (native rule): ranks of ML-BELS / MuSt-GBT",
            ", ".join(f"{met} {nat[met]['rank']['ML-BELS']:.2f} / {nat[met]['rank'][K.CONTROL]:.2f} "
                      f"({nat[met]['marks']['ML-BELS']})" for met in K.THR))
    rk = K.rank_block(matrices(d, "ranking", K.RANK), K.RANK)
    for met in K.RANK:
        num.add(f"{met} (scores, no threshold): mean ranks",
                ", ".join(f"{m} {rk[met]['rank'][m]:.2f} ({rk[met]['marks'][m]})" for m in order))
    rj = K.rank_block(matrices(d, "ranking_json", K.RANK), K.RANK)
    for met in K.RANK:
        num.add(f"{met} (float32 values recorded at run time): mean ranks",
                ", ".join(f"{m} {rj[met]['rank'][m]:.2f}" for m in order))
    num.add("Datasets on which the nine methods finish every seed", f"{len(complete)}: {', '.join(complete)}")
    num.add("Datasets with a DNF of some method", ", ".join(s for s in C.STREAMS if s not in complete))
    for met in ("macro_f1", "example_acc", "micro_f1", "hamming_loss"):
        b = comp[met]
        num.add(f"{len(complete)} complete datasets, {met}: mean ranks",
                ", ".join(f"{m} {b['rank'][m]:.2f} ({b['marks'][m]})" for m in order))
    for met in K.THR:
        b = fam[met]
        num.add(f"Families as units ({b['N']} units), {met}: mean ranks",
                ", ".join(f"{m} {b['rank'][m]:.2f} ({b['marks'][m]})" for m in order))
    for g, blk in by_group.items():
        num.add(f"Group {g}, Friedman p (macro-F1, micro-F1)",
                f"{blk['macro_f1']['friedman']:.2g}, {blk['micro_f1']['friedman']:.2g}")
    for met in ("macro_f1", "micro_f1"):
        prior, best = trivial_counts(d, met, False)
        num.add(f"{met}: datasets on which each method beats the trivial prior (the best of five trivial predictors)",
                ", ".join(f"{m} {prior[m]} ({best[m]})" for m in order))
    trivial_numbers(num, d, all31)
    unit_numbers(num, d, complete)
    return d, all31, order


def earlier_round(num, now=None):
    sel = {**C.SELECTED, "sGBDT-MO": {"dense": C.EARLIER_DENSE, "sparse": C.FROZEN["sparse"]}}
    d = collect(K.EARLIER, sel)
    b = K.rank_block(matrices(d, "cut", K.THR), K.THR)
    num.section("Earlier round (sketch from the first instance in the dense regime)")
    for met in ("macro_f1", "micro_f1"):
        r = b[met]["rank"].sort_values()
        num.add(f"{met}: MuSt-GBT mean rank (position)", f"{r[K.CONTROL]:.2f} ({list(r.index).index(K.CONTROL) + 1})")
    if now is None:
        return
    diff = set()
    for rule, meas in (("cut", K.THR), ("ranking", K.RANK)):
        for met in meas:
            a = K.per_dataset(d, rule, met, C.STREAMS, [K.CONTROL])[K.CONTROL]
            c = K.per_dataset(now, rule, met, C.STREAMS, [K.CONTROL])[K.CONTROL]
            diff |= set((a - c).abs()[lambda x: x >= 1e-12].index)
    labels = {s: K.labels(s, C.seeds(s)[0]).shape[1] for s in diff}
    num.add("Datasets on which the two versions give the same values on the seven measures", len(C.STREAMS) - len(diff))
    num.add("Datasets on which they differ (labels; regime)",
            ", ".join(f"{s} ({labels[s]}; {C.regime(s)})" for s in C.STREAMS if s in diff))
    same = [s for s in C.STREAMS if s not in diff]
    aff = [s for s in C.STREAMS if s in diff]
    meas = {**K.THR, **K.RANK}
    rule = {met: "cut" if met in K.THR else "ranking" for met in meas}
    b = {met: K.compare(K.per_dataset(now, rule[met], met, same), low) for met, low in meas.items()}
    num.add(f"On the {len(same)} datasets where they agree: MuSt-GBT mean rank (position)",
            ", ".join(f"{met} {b[met]['rank'][K.CONTROL]:.2f} ({int((b[met]['rank'] < b[met]['rank'][K.CONTROL]).sum()) + 1})"
                      for met in meas))
    num.add(f"On the {len(same)} datasets, macro-F1: methods to which MuSt-GBT is significantly better (of 8)",
            sum(v == "+" for v in b["macro_f1"]["marks"].values()))
    mixed = pd.concat([now[now.model != K.CONTROL], d[d.model == K.CONTROL]])
    rk = {v: {met: K.compare(K.per_dataset(x, rule[met], met, aff), low)["rank"][K.CONTROL] for met, low in meas.items()}
          for v, x in (("first", mixed), ("budget", now))}
    num.add(f"On the {len(aff)} datasets where they differ (other methods from the frozen round): MuSt-GBT mean rank, "
            "sketch from the first instance / memory budget",
            ", ".join(f"{met} {rk['first'][met]:.2f}/{rk['budget'][met]:.2f}" for met in meas))
    num.add("Largest difference of these mean ranks in Hamming loss, ranking loss and average precision",
            f"{max(abs(rk['first'][m] - rk['budget'][m]) for m in ('hamming_loss', 'ranking_loss', 'avg_precision')):.2f}")
    sketch_table(d, now, aff, labels)
    num.add("Memory budget: mean instance of the switch to the sketch (runs that switched of runs; share of the stream after it)", "")
    for s in aff:
        rs = [K.read(f) for seed in C.seeds(s) for f in [K.find(K.MAIN, s, C.model_of("sGBDT-MO", s), seed)] if f is not None]
        x = [r["sketch_switched_at"] for r in rs if r.get("sketch_switched_at") is not None]
        num.add(f"  {s}", "never" if not x else
                f"{np.mean(x):,.0f} ({len(x)} of {len(rs)}; {1 - np.mean(x) / rs[0]['n']:.0%})")


def sketch_table(d, now, aff, labels):
    cols = ["macro_f1", "micro_f1", "hamming_loss", "avg_precision"]
    v = {(name_, met): K.per_dataset(x, "ranking" if met in K.RANK else "cut", met, aff, [K.CONTROL])[K.CONTROL]
         for name_, x in (("first", d), ("budget", now)) for met in cols}
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{ma-F1} & \multicolumn{2}{c}{mi-F1} & \multicolumn{2}{c}{Ham.} & \multicolumn{2}{c}{AP} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}",
             r"Dataset & $L$ & first & budget & first & budget & first & budget & first & budget \\", r"\midrule"]
    for s in aff:
        cells = [f"{v[name_, met][s]:.3f}" for met in cols for name_ in ("first", "budget")]
        lines.append(f"{C.DATASET_NAMES[s]} & {labels[s]} & " + " & ".join(cells) + r" \\")
        if s == C.PART[-1]:
            lines.append(r"\midrule")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_sketch.tex", "\n".join(lines))
