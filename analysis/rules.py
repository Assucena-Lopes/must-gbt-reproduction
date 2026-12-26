from __future__ import annotations

from multiprocessing import Pool

import numpy as np
import pandas as pd

from experiments import config as C
from mlstream import decision

from . import common as K

TS = [round(k / 10, 1) for k in range(1, 10)]
FIXED = [f"t{t:.1f}" for t in TS]
ONLINE = ["one", "pcut", "gthr"]
PER_MEASURE = {"micro_f1": "gthr", "macro_f1": "thr", "example_f1": "gthr", "example_acc": "gthr",
               "hamming_loss": "t0.5"}
ART = ["macro_f1", "micro_f1", "example_f1", "example_acc", "hamming_loss"]
RULE_ROWS = [("threshold of 0.5", "t0.5"), ("at least one label", "one"), ("cardinality threshold", "pcut"),
             ("window threshold", "gthr"), ("one rule per measure", "per")]
XGB = "Batch reference"
BATCH_FOLDER = "batch"


def fixed_data(stream):
    return stream in C.TEMPORAL or stream in C.TEXT


def rule_rows(Y, S, base, strict):
    rows = []
    for t, name in zip(TS, FIXED):
        P = (S > t) if strict else (S >= t)
        rows.append({**base, "rule": name, **K.metrics(Y, P.astype(np.int8))})
    rows.append({**base, "rule": "one", **K.metrics(Y, decision.apply("one", Y, S, strict))})
    for rule in ("pcut", "gthr", "thr"):
        rows.append({**base, "rule": rule, **K.metrics(Y, decision.apply(rule, Y, S))})
    rk = K.ranking(Y, S)
    rows.append({**base, "rule": "ranking", **{k: rk[k] for k in K.RANK}})
    by = {r["rule"]: r for r in rows}
    rows.append({**base, "rule": "per", **{met: by[rule][met] for met, rule in PER_MEASURE.items()}})
    return rows


def batch_file(stream, seed):
    m = C.BATCH_SELECTED[C.regime(stream)]
    return K.RUNS / BATCH_FOLDER / f"{stream}__{m}__s{1 if fixed_data(stream) else seed}.json"


def _one(args):
    stream, seed, runs = args
    K.set_runs(runs)
    Y = K.labels(stream, seed).astype(np.int8)
    rules = [*FIXED, *ONLINE, "thr", "ranking", "per"]
    rows = []
    for fam in K.FAMILIES:
        f = K.find(K.MAIN, stream, C.model_of(fam, stream), seed)
        if f is None:
            continue
        base = {"stream": stream, "seed": seed, "model": C.SHORT[fam]}
        r = K.read(f)
        if r.get("status"):
            rows += [{**base, "rule": rule, "status": r["status"]} for rule in rules]
            continue
        S = K.raw_scores(f) if fam == "ML-BELS" else K.scores(f)
        rows += rule_rows(Y, S, {**base, "status": None, "cpu_s": r.get("cpu_time_s")}, fam == "ML-BELS")
    f = batch_file(stream, seed)
    if f.exists():
        base = {"stream": stream, "seed": seed, "model": XGB}
        r = K.read(f)
        if r.get("status"):
            rows += [{**base, "rule": rule, "status": r["status"]} for rule in rules]
        else:
            S = K.scores(f)
            assert S.shape == Y.shape, (f.name, S.shape, Y.shape)
            rows += rule_rows(Y, S, {**base, "status": None, "cpu_s": r.get("cpu_time_s"), "n_fits": r.get("n_fits")},
                              False)
    return rows


def collect(workers=4):
    jobs = [(s, seed, str(K.RUNS)) for s in C.STREAMS for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=4) as pool:
        rows = [r for rs in pool.imap(_one, jobs) for r in rs]
    return pd.DataFrame(rows)


def matrix(d, rule, met, streams, models):
    return K.per_dataset(d, rule, met, streams, models)


def control_cell(A, low):
    b = K.compare(A, low)
    rank = b["rank"]
    worse = [m for m, v in b["marks"].items() if v == "+"]
    better = [m for m, v in b["marks"].items() if v == "-"]
    pos = int((rank < rank[K.CONTROL]).sum()) + 1
    return pos, float(rank[K.CONTROL]), worse, better, rank


def cell_text(c):
    return f"{c[1]:.2f} ({c[0]}) {len(c[2])}/{len(c[3])}"


def rules_table(d, complete, models):
    def row(label, rule, streams):
        return label + " & " + " & ".join(cell_text(control_cell(matrix(d, rule, met, streams, models), K.THR[met]))
                                          for met in ART) + r" \\"

    lines = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule", r"Rule & ma-F1 & mi-F1 & ex-F1 & ex-acc & Ham. \\", r"\midrule",
             r"\multicolumn{6}{@{}l}{\emph{Decision rules, " + str(len(C.STREAMS)) + r" datasets}} \\"]
    lines += [row(lab, rule, C.STREAMS) for lab, rule in RULE_ROWS]
    lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Decision rules, " + str(len(complete))
              + r" datasets on which all methods finish}} \\"]
    lines += [row(lab, rule, complete) for lab, rule in RULE_ROWS]
    lines += [r"\midrule", r"\multicolumn{6}{@{}l}{\emph{Same fixed threshold for all methods, " + str(len(C.STREAMS))
              + r" datasets (sensitivity analysis)}} \\"]
    lines += [row(f"$t = {t}$", f"t{t:.1f}", C.STREAMS) for t in TS]
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def best_thresholds(d, complete, models):
    out = {}
    for met in ART:
        low = K.THR[met]
        M = pd.DataFrame({t: matrix(d, f"t{t:.1f}", met, complete, models).mean() for t in TS})
        for m in models:
            row = M.loc[m]
            t = row.idxmin() if low else row.idxmax()
            out[m, met] = (float(row[t]), t, float(row[0.5]))
    return out


def bestt_table(best, order):
    lines = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule", r"Method & ma-F1 & mi-F1 & ex-F1 & ex-acc & Ham. \\", r"\midrule"]
    for m in order:
        cells = []
        for met in ART:
            col = [round(best[o, met][0], 3) for o in order]
            top = min(col) if K.THR[met] else max(col)
            v, t, _ = best[m, met]
            s = f"{v:.3f}"
            cells.append((r"\textbf{" + s + "}" if round(v, 3) == top else s) + f" ({t})")
        lines.append(K.name(m) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def run(num, d, order):
    models = list(order)
    complete = [s for s in C.STREAMS if matrix(d, "t0.5", "micro_f1", C.STREAMS, models).loc[s].notna().all()]
    K.write_table("tab_app_rules.tex", rules_table(d, complete, models))
    best = best_thresholds(d, complete, models)
    K.write_table("tab_app_bestt.tex", bestt_table(best, order))

    num.section("Robustness to the decision rule (nine methods)")
    for label, rule in RULE_ROWS[1:]:
        for name, streams in ((f"{len(C.STREAMS)} datasets", C.STREAMS), (f"{len(complete)} complete datasets", complete)):
            for met in ART:
                c = control_cell(matrix(d, rule, met, streams, models), K.THR[met])
                ahead = ", ".join(f"{m} {c[4][m]:.2f}" for m in c[4].index if c[4][m] < c[1])
                num.add(f"{label}, {name}, {met}: MuSt-GBT rank (position), worse/better",
                        f"{c[1]:.2f} ({c[0]}), {len(c[2])}/{len(c[3])}"
                        + (f"; ahead: {ahead}" if ahead else "") + (f"; better: {', '.join(c[3])}" if c[3] else ""))
    first, worse = {}, []
    for t in TS:
        for met in ART:
            c = control_cell(matrix(d, f"t{t:.1f}", met, C.STREAMS, models), K.THR[met])
            if c[0] == 1 and not c[3]:
                first.setdefault(met, []).append(t)
            if c[3]:
                worse.append(f"t = {t} {met} ({', '.join(c[3])})")
    num.add("Fixed t, 31 datasets: t with MuSt-GBT first and no method significantly better",
            "; ".join(f"{met} {', '.join(str(t) for t in first.get(met, []))}" for met in ART))
    num.add("Fixed t, 31 datasets: cells with a method significantly better than MuSt-GBT", "; ".join(worse))
    num.add(f"Best fixed threshold of each method ({len(complete)} complete datasets), set of t per measure",
            "; ".join(f"{met} {sorted({best[m, met][1] for m in models})}" for met in ART))
    for met in ART:
        top = (min if K.THR[met] else max)(models, key=lambda m: best[m, met][0])
        num.add(f"{met}: mean at own best t (t), mean at 0.5",
                ", ".join(f"{m} {best[m, met][0]:.3f} ({best[m, met][1]}), {best[m, met][2]:.3f}" for m in models)
                + f"; highest: {top}")
    return complete


def batch_run(num, d, order, complete):
    models = list(order) + [XGB]
    lines = [r"\begin{tabular}{@{}llllll@{}}", r"\toprule", r"Rule & ma-F1 & mi-F1 & ex-F1 & ex-acc & Ham. \\", r"\midrule"]
    pairs = {(rule, met): pair(d, rule, met) for _, rule in RULE_ROWS for met in ART}
    pairs.update({("ranking", met): pair(d, "ranking", met) for met in K.RANK})
    for label, rule in RULE_ROWS:
        if rule != "per":
            lines.append(label + " & " + " & ".join(f"{pairs[rule, m]['w']}/{pairs[rule, m]['l']} ({pfmt(pairs[rule, m]['p'])})"
                                                    for m in ART) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_batch.tex", "\n".join(lines))
    b10 = K.rank_block({met: matrix(d, "t0.5", met, C.STREAMS, models) for met in K.THR}, K.THR)
    table = K.rank_table([b10], None, models).split("\n")
    i = next(k for k, ln in enumerate(table) if ln.startswith(XGB))
    K.write_table("tab_app_batchk10.tex", "\n".join(table[:i] + [r"\midrule"] + table[i:]))

    num.section("Batch reference (multi-output XGBoost retrained on a window)")
    tune = batch_tuning()
    for k, v in tune.items():
        num.add(k, v)
    A = matrix(d, "t0.5", "micro_f1", C.STREAMS, [XGB])[XGB]
    num.add("Datasets on which the reference finishes all seeds", f"{int(A.notna().sum())} of {len(A)}; DNF: "
            + ", ".join(A.index[A.isna()]))
    for label, rule in RULE_ROWS:
        num.add(f"{label}: MuSt-GBT wins/ties/losses, median difference, Wilcoxon p",
                "; ".join(f"{m} {pairs[rule, m]['w']}/{pairs[rule, m]['t']}/{pairs[rule, m]['l']}, "
                          f"{pairs[rule, m]['med']:+.3f}, {pairs[rule, m]['p']:.3g}" for m in ART))
    num.add("Without a threshold: MuSt-GBT wins/ties/losses, median difference, Wilcoxon p",
            "; ".join(f"{m} {pairs['ranking', m]['w']}/{pairs['ranking', m]['t']}/{pairs['ranking', m]['l']}, "
                      f"{pairs['ranking', m]['med']:+.3f}, {pairs['ranking', m]['p']:.3g}" for m in K.RANK))
    num.add("Ten methods at 0.5: marks of MuSt-GBT against the reference",
            ", ".join(f"{m} {b10[m]['marks'][XGB]}" for m in ART))
    best = best_thresholds(d, complete, models)
    num.add(f"Own best fixed threshold ({len(complete)} complete datasets): reference / MuSt-GBT",
            "; ".join(f"{m} {best[XGB, m][0]:.3f} / {best[K.CONTROL, m][0]:.3f}" for m in ART))
    for met in ART:
        top = (min if K.THR[met] else max)(models, key=lambda m: best[m, met][0])
        num.add(f"{met}: highest mean at own best t among the ten", top)
    num.add("micro-F1: loss from the own best t to 0.5, MuSt-GBT / reference",
            f"{best[K.CONTROL, 'micro_f1'][0] - best[K.CONTROL, 'micro_f1'][2]:.3f} / "
            f"{best[XGB, 'micro_f1'][0] - best[XGB, 'micro_f1'][2]:.3f}")
    isolated_cost(num)
    x = K.used(d, "t0.5", C.STREAMS)
    x = x[x.status.isna() & (x.model == XGB)]
    nf = x.groupby("stream").n_fits.max()
    num.add("Trainings of the reference on the smallest datasets",
            ", ".join(f"{s} {int(nf[s])}" for s in ("flags", "emotions", "cal500", "birds")))


def isolated_cost(num):
    from .cost import mem, runs

    ratio, peak = {}, {XGB: [], K.CONTROL: []}
    for s, seed in C.COST_STREAMS:
        ref = [K.read(f) for rep in C.COST_REPS
               if (f := K.find([f"batch_cost_r{rep}"], s, C.BATCH_SELECTED[C.regime(s)], seed)) is not None]
        ours = runs(s, "sGBDT-MO", seed)
        ratio[s] = float(np.median([r["cpu_time_s"] for r in ref]) / np.median([r["cpu_time_s"] for r in ours]))
        peak[XGB].append(float(np.median([mem(r) for r in ref])) / 1000)
        peak[K.CONTROL].append(float(np.median([mem(r) for r in ours])) / 1000)
    lo, hi = min(ratio, key=ratio.get), max(ratio, key=ratio.get)
    num.add("Isolated runs (cost datasets), CPU of the reference / MuSt-GBT: geometric mean (datasets); lowest; highest",
            f"{K.geomean(list(ratio.values())):.2f} ({len(ratio)}); {lo} {ratio[lo]:.2f}; {hi} {ratio[hi]:.2f}")
    num.add("Isolated runs, peak memory (GB): reference; MuSt-GBT",
            "; ".join(f"{min(v):.1f} to {max(v):.1f}" for v in peak.values()))


def pair(d, rule, met):
    from scipy.stats import wilcoxon

    low = K.THR.get(met, K.RANK.get(met))
    A = matrix(d, rule, met, C.STREAMS, [K.CONTROL, XGB]).dropna()
    diff = (A[XGB] - A[K.CONTROL]) if low else (A[K.CONTROL] - A[XGB])
    p = wilcoxon(diff).pvalue if len(diff) >= 6 and (diff != 0).any() else float("nan")
    return {"w": int((diff > 0).sum()), "t": int((diff == 0).sum()), "l": int((diff < 0).sum()), "p": p,
            "med": float(diff.median()), "n": len(diff)}


def pfmt(p):
    if p < 0.001:
        return "$<$0.001"
    s = f"{p:.2g}"
    if "e" in s:
        s = f"{p:.4f}"
    if p >= 0.1 and len(s) < 4:
        s += "0"
    return s


def batch_tuning():
    from . import tuning

    rng = np.random.default_rng(C.BATCH_DRAW_SEED)
    draw = [C.BATCH_GRID[i] for i in sorted(rng.choice(len(C.BATCH_GRID), C.BUDGET, replace=False))]
    d = tuning.results("batch_tuning")
    out = {"Configurations drawn (8 of 48)": ", ".join(draw)}
    for reg in ("dense", "sparse"):
        best, _ = tuning.select(d, draw, C.TUNE[reg])
        out[f"Selected, {reg}"] = f"{best} ({'matches' if best == C.BATCH_SELECTED[reg] else 'DIFFERS'})"
    same = []
    for m in draw:
        z = [K.RUNS / "batch_tuning" / "scores" / f"langlog_ord__{m}__s{seed}.npz" for seed in C.TUNE_SEEDS]
        same.append(all(f.exists() for f in z) and np.array_equal(*(np.load(f)["S"] for f in z)))
    out["Seeds 101 and 102 give identical scores on langlog_ord (fixed order), all drawn configurations"] = all(same)
    return out
