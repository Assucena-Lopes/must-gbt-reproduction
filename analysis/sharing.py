from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from experiments import config as C

from . import common as K

FULL, PER_LABEL = C.ABLATION_DENSE["full"], C.ABLATION_DENSE["-shared"]


def median_run(folders, stream, model, seed):
    rs = [K.read(f) for f in (K.find([x], stream, model, seed) for x in folders) if f is not None]
    rs = [r for r in rs if not r.get("status")]
    if len(rs) < len(folders):
        return None
    return (float(np.median([r["cpu_time_s"] for r in rs])),
            float(np.median([r.get("peak_footprint_mb") or r.get("peak_rss_mb") for r in rs])),
            [r.get("sketch_switched_at") for r in rs])


def macro_diff(stream):
    out = []
    for seed in C.seeds(stream):
        v = [K.read(K.find(K.ABLATION, stream, m, seed))["overall"]["macro_f1"] for m in (FULL, PER_LABEL)]
        out.append(v[0] - v[1])
    return float(np.mean(out))


def counts(stream, model, seed):
    return K.read(K.RUNS / "per_label_counts" / f"{stream}__{model}__s{seed}.json")


def server_ratio(stream):
    cpu = {}
    for m in (FULL, PER_LABEL):
        v = [K.read(f)["cpu_time_s"] for f in (K.find(["per_label_cost_server"], stream, m, seed)
                                              for seed in C.seeds(stream)) if f is not None]
        cpu[m] = float(np.median(v))
    return cpu[PER_LABEL] / cpu[FULL]


def run(num):
    reps = [f"per_label_cost_r{r}" for r in C.COST_REPS]
    rows, data = [], {}
    for s, seed in C.SHARE_COST_STREAMS:
        a, b = median_run(reps, s, FULL, seed), median_run(reps, s, PER_LABEL, seed)
        ca, cb = counts(s, FULL, seed), counts(s, PER_LABEL, seed)
        data[s] = {"L": ca["L"], "cpu": (a[0], b[0]), "mem": (a[1], b[1]), "switch": a[2],
                   "ratio": b[0] / a[0], "mem_ratio": b[1] / a[1], "nodes": (ca["nodes"], cb["nodes"]),
                   "node_ratio": cb["nodes"] / ca["nodes"],
                   "cell_ratio": cb["hist_cells"] / ca["hist_cells"] if ca["hist_cells"] else None,
                   "split_ratio": cb["split_cells"] / ca["split_cells"] if ca["split_cells"] else None,
                   "equal": ca["scores_equal_record"] and cb["scores_equal_record"], "diff": macro_diff(s)}
    order = sorted(data, key=lambda s: data[s]["L"])
    for s in order:
        d = data[s]
        rows.append(f"{C.DATASET_NAMES[s]} & {d['L']} & {d['cpu'][0]:.1f} & {d['cpu'][1]:.1f} & {d['ratio']:.1f} & "
                    f"{d['nodes'][0]:,.0f} & {d['nodes'][1]:,.0f} & {d['node_ratio']:.1f} & "
                    + (f"{d['cell_ratio']:.2f}" if d["cell_ratio"] else "--") + f" & ${d['diff']:+.3f}$" + r" \\")
    cpu_r = [data[s]["ratio"] for s in order]
    node_r = [data[s]["node_ratio"] for s in order]
    cell_r = [data[s]["cell_ratio"] for s in order if data[s]["cell_ratio"]]
    split_r = [data[s]["split_ratio"] for s in order if data[s]["split_ratio"]]
    diffs = [data[s]["diff"] for s in order]
    lines = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{3}{c}{CPU time (s)} & \multicolumn{3}{c}{Tree nodes per instance} & Cells & ma-F1 \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(l){10-10}",
             r"Dataset & Labels & Full & Per label & Ratio & Full & Per label & Ratio & Ratio & Diff. \\", r"\midrule"]
    lines += rows + [r"\midrule", f"Mean & & & & {K.geomean(cpu_r):.1f} & & & {K.geomean(node_r):.1f} & "
                                  f"{K.geomean(cell_r):.2f} & ${np.mean(diffs):+.3f}$ \\\\", r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_sharecost.tex", "\n".join(lines))

    num.section("One booster per label against the full method on 11 dense datasets (Table 16)")
    rbf = [data[s]["ratio"] for s in order if s in C.RBF]
    real = [data[s]["ratio"] for s in order if s not in C.RBF]
    lo, hi = min(order, key=lambda s: data[s]["ratio"]), max(order, key=lambda s: data[s]["ratio"])
    num.add("CPU ratio, median of three isolated runs: min, max, geometric mean (all, RBF, real)",
            f"{data[lo]['ratio']:.2f} ({lo}), {data[hi]['ratio']:.2f} ({hi}), {K.geomean(cpu_r):.2f}, "
            f"{K.geomean(rbf):.2f}, {K.geomean(real):.2f}")
    mr = [data[s]["mem_ratio"] for s in order]
    num.add("Peak memory ratio (min-max)", f"{min(mr):.2f} to {max(mr):.2f}")
    rho, p = spearmanr([data[s]["L"] for s in order], cpu_r)
    num.add("Spearman correlation between the CPU ratio and the number of labels", f"{rho:.2f} (p {p:.3f})")
    num.add("Sketch switched on in the isolated runs of the full method",
            f"{sum(x is not None for s in order for x in data[s]['switch'])} of "
            f"{sum(len(data[s]['switch']) for s in order)}")
    num.add("Nodes ratio: min, max, geometric mean", f"{min(node_r):.1f}, {max(node_r):.1f}, {K.geomean(node_r):.2f}")
    num.add("Histogram cells updated, ratio (min-max); read in the split search (min-max)",
            f"{min(cell_r):.2f} to {max(cell_r):.2f}; {min(split_r):.2f} to {max(split_r):.2f}")
    num.add("Datasets where the CPU ratio is not below the nodes ratio",
            ", ".join(f"{s} ({data[s]['ratio']:.2f} and {data[s]['node_ratio']:.2f})" for s in order
                      if data[s]["ratio"] >= data[s]["node_ratio"]) or "none")
    num.add("Datasets with no histogram filled", ", ".join(s for s in order if data[s]["cell_ratio"] is None) or "none")
    num.add("Counting runs with scores identical to the saved runs", f"{sum(data[s]['equal'] for s in order)} of {len(order)}")
    num.add("Macro-F1 at 0.5, full minus one booster per label on these datasets: mean, behind, ahead, level, largest loss",
            f"{np.mean(diffs):+.3f}, {sum(x < -0.0005 for x in diffs)}, {sum(x > 0.0005 for x in diffs)}, "
            f"{sum(abs(x) <= 0.0005 for x in diffs)}, {min(diffs):+.3f} ({min(order, key=lambda s: data[s]['diff'])})")
    sv = [server_ratio(s) for s in order]
    num.add("Linux server: geometric mean of the CPU ratio (median over the seeds), against the Mac",
            f"{K.geomean(sv):.2f} against {K.geomean(cpu_r):.2f}")
