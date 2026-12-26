from __future__ import annotations

import re
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments import config as C
from mlstream import decision

from . import common as K

MEASURES = {"micro_f1": False, "macro_f1": False, "example_f1": False, "hamming_loss": True}
EXTRA = {"rl": True, "ap": False, "micro_gthr": False, "macro_gthr": False, "macro_thr": False}
NAMES = {"bagging": "bagging of the same trees (no boosting)", "-NBinit": "label-frequency prior instead of naive Bayes",
         "-Platt": "without Platt calibration", "-sketch": "exact histograms throughout (no sketch)",
         "-shared": "one booster per label (no sharing)", "init only": "initial predictor only (no trees)",
         "-STinit": "label-frequency prior instead of stacking"}
SHORT = {"bagging": "bagging (no boosting)", "-NBinit": "label-frequency prior", "-Platt": "without Platt",
         "-sketch": "exact histograms (no sketch)", "-shared": "one booster per label"}
SERVER = "per_label_server"
MAC = "ablation"


def _run(args):
    s, seed, variants, order, runs, extra = args
    K.set_runs(runs)
    Y = None
    rows, P = [], {}
    for v, m in variants.items():
        f = K.find(order, s, m, seed)
        if f is None:
            continue
        r = K.read(f)
        row = {"stream": s, "variant": v, "seed": seed, "status": r.get("status"), "cpu_s": r.get("cpu_time_s"),
               "switch": r.get("sketch_switched_at")}
        if not r.get("status"):
            if Y is None:
                Y = K.labels(s, seed).astype(np.int8)
            S = K.scores(f)
            res = K.metrics(Y, (S >= 0.5).astype(np.int8))
            row.update({k: res[k] for k in MEASURES})
            if extra:
                rk = K.ranking(Y, S)
                g = K.metrics(Y, decision.apply("gthr", Y, S))
                P[v] = decision.apply("thr", Y, S)
                t = K.metrics(Y, P[v])
                row.update(rl=rk["ranking_loss"], ap=rk["avg_precision"], micro_gthr=g["micro_f1"],
                           macro_gthr=g["macro_f1"], macro_thr=t["macro_f1"], micro_thr=t["micro_f1"],
                           ham_thr=t["hamming_loss"], card=float((S >= 0.5).sum(1).mean()),
                           cells_thr=float(P[v].mean()), prev=float(Y.mean()))
        rows.append(row)
    part = None
    if extra and s in C.PART and Y is not None:
        part = {"stream": s, "seed": seed, "card_true": float(Y.sum(1).mean()), "prevalence": float(Y.mean(0).mean()),
                "all_macro": K.metrics(Y, np.ones_like(Y))["macro_f1"]}
        if "full" in P and "-shared" in P:
            part["agree"] = float((P["full"] == P["-shared"]).mean())
    return rows, part


def collect(variants, streams, order, extra=False, workers=4):
    jobs = [(s, seed, variants, order, str(K.RUNS), extra) for s in streams for seed in C.seeds(s)]
    with Pool(workers, maxtasksperchild=8) as pool:
        out = list(pool.imap(_run, jobs))
    return pd.DataFrame([r for rows, _ in out for r in rows]), pd.DataFrame([p for _, p in out if p])


def complete_matrix(d, variants, streams, met):
    order = list(variants)
    done = d.groupby(["stream", "variant"]).size().unstack().reindex(index=streams, columns=order)
    expected = pd.Series({s: len(C.seeds(s)) for s in streams})
    dnf = d.groupby(["stream", "variant"]).status.apply(lambda v: v.notna().any()).unstack().reindex(index=streams,
                                                                                                     columns=order)
    complete = done.eq(expected, axis=0) & ~dnf.fillna(True).astype(bool)
    A = d[d.status.isna()].groupby(["stream", "variant"])[met].mean().unstack().reindex(index=streams, columns=order)
    return A.where(complete), complete, dnf


def gains(A, v, low):
    both = A[["full", v]].dropna()
    return (both[v] - both["full"]) if low else (both["full"] - both[v])


def section(d, variants, streams, measures=MEASURES):
    order = list(variants)
    out = {}
    for met, low in measures.items():
        A, complete, dnf = complete_matrix(d, variants, streams, met)
        ps, gs = [], []
        for v in order[1:]:
            g = gains(A, v, low)
            gs.append((g.mean(), len(g)))
            ps.append(wilcoxon(g).pvalue if len(g) >= 6 and (g != 0).any() else 1.0)
        h = K.holm(ps)
        out[met] = {v: (gs[i][0], gs[i][1], h[i]) for i, v in enumerate(order[1:])}
    n_ok = {v: int(complete[v].sum()) for v in order}
    n_dnf = {v: int(dnf[v].fillna(False).astype(bool).sum()) for v in order}
    return out, n_ok, n_dnf


def units(A, v, low):
    g = gains(A, v, low)
    rbf, part = [g[s] for s in C.RBF if s in g], [g[s] for s in C.PART if s in g]
    u = ([np.mean(rbf)] if rbf else []) + ([np.mean(part)] if part else []) + [g[s] for s in g.index if s not in C.RBF + C.PART]
    p = wilcoxon(u).pvalue if len(u) >= 6 and any(x != 0 for x in u) else float("nan")
    return float(np.mean(u)), p, len(u), {"RBF": rbf, "Part": part, "real": [g[s] for s in g.index if s not in C.RBF + C.PART]}


def isolated_cpu(order):
    Cpu = pd.DataFrame(index=[s for s, _ in C.TIMING_STREAMS], columns=order, dtype=float)
    for s, seed in C.TIMING_STREAMS:
        for v in order:
            f = K.find(["timing_frozen", "timing"], s, C.ABLATION_DENSE[v], seed)
            r = K.read(f) if f else {}
            if r.get("cpu_time_s") and not r.get("status"):
                Cpu.at[s, v] = r["cpu_time_s"]
    return Cpu


def gain(g, h):
    return "$" + f"{g:+.3f}" + "$" + (r"\sig" if h < 0.05 else "")


def row(v, stats, cpu, n):
    cells = [gain(stats[met][v][0], stats[met][v][2]) for met in ("macro_f1", "micro_f1", "example_f1", "hamming_loss")]
    return NAMES[v] + " & " + " & ".join(cells) + f" & {cpu} & {n} \\\\"


def nothr_table(st, ok):
    cols = ["rl", "ap", "micro_gthr", "macro_gthr", "macro_thr", "macro_f1"]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"& \multicolumn{2}{c}{No threshold} & \multicolumn{2}{c}{Window threshold} & Per label & 0.5 & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(lr){7-7}",
             r"Variant & RL & AP & mi-F1 & ma-F1 & ma-F1 & ma-F1 & $n$ \\", r"\midrule"]
    for v in ["bagging", "-NBinit", "-Platt", "-sketch", "-shared"]:
        lines.append(SHORT[v] + " & " + " & ".join(gain(st[c][v][0], st[c][v][2]) for c in cols) + f" & {ok[v]} \\\\")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def server_check(num):
    m = C.ABLATION_DENSE["-shared"]
    mac, srv, same = [], [], []
    for s in C.PART:
        for seed in C.seeds(s):
            a, b = K.find([MAC], s, m, seed), K.find([SERVER], s, m, seed)
            ra, rb = K.read(a), K.read(b)
            mac.append(ra)
            srv.append(rb)
            if not ra.get("status") and not rb.get("status"):
                same.append(np.array_equal(np.load(a.parent / "scores" / (a.stem + ".npz"))["S"],
                                           np.load(b.parent / "scores" / (b.stem + ".npz"))["S"]))
    at = [int(re.search(r"instance (\d+)", r["detail"]).group(1)) for r in mac if r.get("status") == "memory_limit"]
    num.add("One booster per label on the Part streams, evaluation machine: runs over the limit (instances)",
            f"{len(at)} of {len(mac)} ({min(at):,} to {max(at):,})")
    fp = [r["peak_footprint_mb"] for r in srv if not r.get("status")]
    num.add("Same runs on the Linux server (8 GB limit): finished, peak resident set size during the stream (MiB)",
            f"{len(fp)} of {len(srv)}, {min(fp):,.0f} to {max(fp):,.0f}")
    num.add("Runs finished on both machines: identical scores", f"{sum(same)} of {len(same)}")


def run(num):
    dense_v = {k: v for k, v in C.ABLATION_DENSE.items() if k != "init only"}
    dd, part = collect(dense_v, C.ABLATION_DENSE_STREAMS, K.ABLATION, extra=True)
    st_d, ok_d, dnf_d = section(dd, dense_v, C.ABLATION_DENSE_STREAMS, {**MEASURES, **EXTRA})
    Cpu = isolated_cpu(list(dense_v))
    ratio = {}
    for v in list(dense_v)[1:]:
        both = Cpu[["full", v]].dropna()
        ratio[v] = (np.exp(np.log(both[v] / both["full"]).mean()) if len(both) else np.nan, len(both))
    init_v = {"full": C.ABLATION_DENSE["full"], "init only": C.ABLATION_DENSE["init only"]}
    di, _ = collect(init_v, C.ABLATION_DENSE_STREAMS, K.ABLATION_SPARSE)
    st_i, ok_i, dnf_i = section(di, init_v, C.ABLATION_DENSE_STREAMS)
    ds, _ = collect(C.ABLATION_SPARSE, C.ABLATION_SPARSE_STREAMS, K.ABLATION_SPARSE)
    st_s, ok_s, dnf_s = section(ds, C.ABLATION_SPARSE, C.ABLATION_SPARSE_STREAMS)

    lines = [r"\begin{tabular}{@{}lrrrrrr@{}}", r"\toprule", r"Variant & ma-F1 & mi-F1 & ex-F1 & Ham. & CPU & $n$ \\",
             r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Dense regime (" + str(len(C.ABLATION_DENSE_STREAMS)) + r" datasets)}} \\"]
    for v in ["bagging", "-NBinit", "-Platt", "-sketch", "-shared"]:
        lines.append(row(v, st_d, f"{ratio[v][0]:.2g}" + r"$\times$", ok_d[v]))
    lines += [row("init only", st_i, "--", ok_i["init only"]), r"\midrule",
              r"\multicolumn{7}{@{}l}{\emph{Sparse regime (" + str(len(C.ABLATION_SPARSE_STREAMS)) + r" datasets)}} \\"]
    for v in ["bagging", "-STinit", "-sketch", "-shared", "init only"]:
        lines.append(row(v, st_s, "--", ok_s[v]))
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_ablation.tex", "\n".join(lines))
    K.write_table("tab_app_ablnothr.tex", nothr_table(st_d, ok_d))

    num.section("Ablation, 0.5 threshold (one booster per label on the Part streams: runs of the Linux server)")
    for name, st, ok, dnf, meas in (("dense", st_d, ok_d, dnf_d, {**MEASURES, **EXTRA}),
                                    ("dense, initial predictor only", st_i, ok_i, dnf_i, MEASURES),
                                    ("sparse", st_s, ok_s, dnf_s, MEASURES)):
        for v in list(st["macro_f1"]):
            cells = ", ".join(f"{met} {st[met][v][0]:+.3f} (Holm p {st[met][v][2]:.3g}, n {st[met][v][1]})"
                              for met in meas)
            num.add(f"{name}, {v}", f"{cells}; complete {ok[v]}, DNF {dnf[v]}")
    num.add("dense: CPU ratio to the full method, isolated runs (streams)",
            ", ".join(f"{v} {r:.2g} ({n})" for v, (r, n) in ratio.items()))
    micro = complete_matrix(dd, dense_v, C.ABLATION_DENSE_STREAMS, "micro_f1")[0]
    better = [s for s in micro.index if pd.notna(micro.at[s, "bagging"]) and micro.at[s, "bagging"] > micro.at[s, "full"]]
    num.add("dense: datasets where bagging beats boosting in micro-F1", ", ".join(better))
    sw = dd[(dd.variant == "full") & dd.status.isna()]
    num.add("Sketch budget, frozen dense configuration: mean instance of the switch (runs that switched of runs)", "")
    for s in C.ABLATION_DENSE_STREAMS:
        x = sw[sw.stream == s]["switch"].dropna()
        num.add(f"  {s}", "never" if x.empty else f"{x.mean():,.0f} ({len(x)} of {int((sw.stream == s).sum())})")

    num.section("Ablation without a threshold and with the online rules (dense regime)")
    for v in ["bagging", "-shared", "-NBinit", "-Platt", "-sketch"]:
        cells = []
        for met, low in {**MEASURES, **EXTRA}.items():
            A = complete_matrix(dd, dense_v, C.ABLATION_DENSE_STREAMS, met)[0]
            mean, p, n, grp = units(A, v, low)
            g = "/".join(f"{np.mean(x):+.3f}" if x else "-" for x in grp.values())
            cells.append(f"{met} {mean:+.3f} (p {p:.3g}; RBF/Part/real {g})")
        num.add(f"{v}: families as units ({n} units), uncorrected Wilcoxon", "; ".join(cells))
    A = complete_matrix(dd, dense_v, C.PART, "macro_f1")[0]
    diff = (A["full"] - A["-shared"]).dropna()
    num.add("Part streams: macro-F1 of the full method minus one booster per label (min-max over the streams)",
            f"{diff.min():+.3f} to {diff.max():+.3f}")
    card = dd[dd.stream.isin(C.PART) & dd.status.isna()].groupby("variant").card.mean()
    num.add("Part streams, labels per instance at 0.5: shared, one booster per label, true",
            f"{card['full']:.2f}, {card['-shared']:.2f}, {part.card_true.mean():.2f}")
    thr = dd[dd.stream.isin(C.PART) & dd.status.isna()].groupby("variant")[["cells_thr", "macro_thr"]].mean()
    num.add("Part streams, per-label threshold: fraction of pairs marked, macro-F1 (full, one booster per label, "
            "exact histograms)", ", ".join(f"{v} {thr.at[v, 'cells_thr']:.1%} {thr.at[v, 'macro_thr']:.3f}"
                                           for v in ("full", "-shared", "-sketch")))
    rest = [s for s in C.ABLATION_DENSE_STREAMS if s not in C.PART]
    cells = []
    for met, low in (("micro_thr", False), ("macro_thr", False), ("ham_thr", True)):
        g = gains(complete_matrix(dd, dense_v, rest, met)[0], "-shared", low)
        cells.append(f"{met} {g.mean():+.3f} ({int((g > 0).sum())}/{int((g == 0).sum())}/{int((g < 0).sum())}; "
                     f"p {wilcoxon(g).pvalue:.3f})")
    num.add(f"Dense datasets without the Part streams ({len(rest)}), per-label threshold: full minus one booster per label "
            "(gain of sharing; datasets ahead/level/behind; uncorrected Wilcoxon)", "; ".join(cells))
    x = dd[dd.stream.isin(rest) & dd.status.isna() & (dd.variant == "full")].groupby("stream")[["cells_thr", "prev"]].mean()
    num.add(f"Same {len(rest)} datasets: fraction of pairs marked by the per-label threshold (full method), true fraction",
            f"{x.cells_thr.mean():.1%}, {x.prev.mean():.1%}")
    num.add("Part streams: label prevalence, macro-F1 of predicting all labels, agreement of the full method and one "
            "booster per label under the per-label threshold",
            f"{part.prevalence.mean():.1%}, {part.all_macro.mean():.3f}, {part.agree.mean():.1%}")
    server_check(num)
