from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from experiments import config as C

from . import common as K

MEASURES = {"micro_f1": False, "macro_f1": False, "example_f1": False, "hamming_loss": True}
NAMES = {"bagging": "bagging of the same trees (no boosting)", "-NBinit": "label-frequency prior instead of naive Bayes",
         "-Platt": "without Platt calibration", "-sketch": "exact histograms throughout (no sketch)",
         "-shared": "one booster per label (no sharing)", "init only": "initial predictor only (no trees)",
         "-STinit": "label-frequency prior instead of stacking"}


def collect(variants, streams, order):
    rows, Ys = [], {}
    for s in streams:
        for v, m in variants.items():
            for seed in C.seeds(s):
                f = K.find(order, s, m, seed)
                if f is None:
                    continue
                r = K.read(f)
                row = {"stream": s, "variant": v, "seed": seed, "status": r.get("status"), "cpu_s": r.get("cpu_time_s"),
                       "switch": r.get("sketch_switched_at")}
                if not r.get("status"):
                    if (s, seed) not in Ys:
                        Ys[(s, seed)] = K.labels(s, seed)
                    S = K.scores(f)
                    res = K.metrics(Ys[(s, seed)], S >= 0.5)
                    row.update({k: res[k] for k in MEASURES})
                rows.append(row)
    return pd.DataFrame(rows)


def section(d, variants, streams):
    order = list(variants)
    done = d.groupby(["stream", "variant"]).size().unstack().reindex(index=streams, columns=order)
    expected = pd.Series({s: len(C.seeds(s)) for s in streams})
    dnf = d.groupby(["stream", "variant"]).status.apply(lambda v: v.notna().any()).unstack().reindex(index=streams,
                                                                                                     columns=order)
    complete = done.eq(expected, axis=0) & ~dnf.fillna(True).astype(bool)
    out = {}
    for met, low in MEASURES.items():
        A = d[d.status.isna()].groupby(["stream", "variant"])[met].mean().unstack().reindex(index=streams, columns=order)
        A = A.where(complete)
        ps, gains = [], []
        for v in order[1:]:
            both = A[["full", v]].dropna()
            g = (both[v] - both["full"]) if low else (both["full"] - both[v])
            gains.append((g.mean(), len(g)))
            ps.append(wilcoxon(g).pvalue if len(g) >= 6 and (g != 0).any() else 1.0)
        h = K.holm(ps)
        out[met] = {v: (gains[i][0], gains[i][1], h[i]) for i, v in enumerate(order[1:])}
    n_ok = {v: int(complete[v].sum()) for v in order}
    n_dnf = {v: int(dnf[v].fillna(False).astype(bool).sum()) for v in order}
    micro = d[d.status.isna()].groupby(["stream", "variant"])["micro_f1"].mean().unstack().reindex(index=streams,
                                                                                                    columns=order)
    return out, n_ok, n_dnf, micro.where(complete)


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


def run(num):
    dense_v = {k: v for k, v in C.ABLATION_DENSE.items() if k != "init only"}
    dd = collect(dense_v, C.ABLATION_DENSE_STREAMS, K.ABLATION)
    st_d, ok_d, dnf_d, micro_d = section(dd, dense_v, C.ABLATION_DENSE_STREAMS)
    Cpu = isolated_cpu(list(dense_v))
    ratio = {}
    for v in list(dense_v)[1:]:
        both = Cpu[["full", v]].dropna()
        ratio[v] = (np.exp(np.log(both[v] / both["full"]).mean()) if len(both) else np.nan, len(both))
    init_v = {"full": C.ABLATION_DENSE["full"], "init only": C.ABLATION_DENSE["init only"]}
    di = collect(init_v, C.ABLATION_DENSE_STREAMS, K.ABLATION_SPARSE)
    st_i, ok_i, dnf_i, _ = section(di, init_v, C.ABLATION_DENSE_STREAMS)
    ds = collect(C.ABLATION_SPARSE, C.ABLATION_SPARSE_STREAMS, K.ABLATION_SPARSE)
    st_s, ok_s, dnf_s, _ = section(ds, C.ABLATION_SPARSE, C.ABLATION_SPARSE_STREAMS)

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

    num.section("Ablation, 0.5 threshold")
    for name, st, ok, dnf in (("dense", st_d, ok_d, dnf_d), ("dense, initial predictor only", st_i, ok_i, dnf_i),
                              ("sparse", st_s, ok_s, dnf_s)):
        for v in list(st["macro_f1"]):
            cells = ", ".join(f"{met} {st[met][v][0]:+.3f} (Holm p {st[met][v][2]:.3g}, n {st[met][v][1]})"
                              for met in MEASURES)
            num.add(f"{name}, {v}", f"{cells}; complete {ok[v]}, DNF {dnf[v]}")
    num.add("dense: CPU ratio to the full method, isolated runs (streams)",
            ", ".join(f"{v} {r:.2g} ({n})" for v, (r, n) in ratio.items()))
    better = [s for s in micro_d.index if pd.notna(micro_d.at[s, "bagging"]) and micro_d.at[s, "bagging"] > micro_d.at[s, "full"]]
    num.add("dense: datasets where bagging beats boosting in micro-F1", ", ".join(better))
    sw = dd[(dd.variant == "full") & dd.status.isna()]
    num.add("Sketch budget, frozen dense configuration: mean instance of the switch (runs that switched of runs)", "")
    for s in C.ABLATION_DENSE_STREAMS:
        x = sw[sw.stream == s]["switch"].dropna()
        num.add(f"  {s}", "never" if x.empty else f"{x.mean():,.0f} ({len(x)} of {int((sw.stream == s).sum())})")
