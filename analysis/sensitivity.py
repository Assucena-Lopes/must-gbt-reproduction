from __future__ import annotations

import numpy as np
import pandas as pd

from experiments import config as C

from . import common as K

MEAS = {"micro_f1": False, "macro_f1": False, "hamming_loss": True}


def collect():
    rows, Ys = [], {}
    for reg in ("dense", "sparse"):
        for _, _, m in C.sensitivity_configs(reg):
            for s in C.TUNE[reg]:
                for seed in C.TUNE_SEEDS:
                    f = K.find(["sensitivity"], s, m, seed)
                    r = K.read(f)
                    b = {"stream": s, "model": m, "seed": seed, "status": r.get("status"), "cpu_s": r.get("cpu_time_s")}
                    if r.get("status"):
                        rows.append(b)
                        continue
                    if (s, seed) not in Ys:
                        Ys[(s, seed)] = K.labels(s, seed)
                    cut = K.metrics(Ys[(s, seed)], K.scores(f) >= 0.5)
                    rows.append({**b, **{k: cut[k] for k in MEAS}})
    return pd.DataFrame(rows)


def summarize(d, reg):
    x = d[d.stream.isin(C.TUNE[reg])]
    dnf = x.groupby(["model", "stream"]).status.apply(lambda v: v.notna().any())
    per = x[x.status.isna()].groupby(["model", "stream"])[[*MEAS, "cpu_s"]].mean()
    base = per.loc[C.FROZEN[reg]]
    out = []
    for hp, val, m in C.sensitivity_configs(reg):
        P = per.loc[m] if m in per.index.get_level_values(0) else pd.DataFrame(columns=per.columns)
        ok = [s for s in C.TUNE[reg] if not dnf.get((m, s), True)]
        row = {"hp": hp, "val": val, "model": m, "n_dnf": len(C.TUNE[reg]) - len(ok)}
        for met in MEAS:
            row[f"d_{met}"] = float((P.loc[ok, met] - base.loc[ok, met]).mean()) if ok else np.nan
        row["cpu_ratio"] = K.geomean(P.loc[ok, "cpu_s"] / base.loc[ok, "cpu_s"]) if ok else np.nan
        out.append(row)
    return pd.DataFrame(out)


def table(t, reg):
    lines = [r"\begin{tabular}{@{}llrrrr@{}}", r"\toprule",
             r"Hyperparameter [frozen value] & Value & $\Delta$ma-F1 & $\Delta$mi-F1 & $\Delta$Ham. & CPU \\", r"\midrule"]
    last = None
    for _, x in t[t.hp.notna()].iterrows():
        label = f"{C.SENSITIVITY[x.hp][0]} [{C.frozen_value(reg, x.hp)}]"
        lines.append((label if x.hp != last else "") + f" & {x.val} & ${x.d_macro_f1:+.3f}$ & ${x.d_micro_f1:+.3f}$ & "
                     f"${x.d_hamming_loss:+.3f}$ & {x.cpu_ratio:.2f}" + r"$\times$ \\")
        last = x.hp
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def run(num):
    d = collect()
    num.section("Sensitivity (tuning streams, 0.5 threshold)")
    deltas = []
    for reg, fname in (("dense", "tab_app_sens_dense.tex"), ("sparse", "tab_app_sens_sparse.tex")):
        t = summarize(d, reg)
        K.write_table(fname, table(t, reg))
        v = t[t.hp.notna()]
        deltas += list(v.d_macro_f1) + list(v.d_micro_f1)
        num.add(f"{reg}: configurations with a DNF on some stream", int((v.n_dnf > 0).sum()))
    num.add("Largest improvement and largest loss in macro- or micro-F1", f"{max(deltas):+.3f}, {min(deltas):+.3f}")
