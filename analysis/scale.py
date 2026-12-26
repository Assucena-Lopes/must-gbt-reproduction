from __future__ import annotations

from experiments import config as C
from mlstream import evaluate

from . import common as K

FOLDER = "scale_learnable"
LS = [int(s.split("L")[-1]) for s in C.SCALE_LABELS]
DS = [int(s.split("d")[-1]) for s in C.SCALE_FEATURES]
FAMS = ["sGBDT-MO", "BR-LR", "ML-BELS", "MOA-ARkNN", "MOA-MLSAMPkNN", "MLHAT", "BR-ARF", "BR-LevBag", "BR-SRP"]
MOA = ["BR-ARF", "BR-LevBag", "BR-SRP"]
ROWS = [C.SHORT[f] for f in FAMS] + [C.MOA_COST_SHORT[f] for f in MOA] + ["BR-SGBT"]
RSS = {"ML-BELS", "ARkNN", "MLSAMPkNN", "BR-SGBT"} | {C.MOA_COST_SHORT[f] for f in MOA}
TABLE_NAME = {"MuSt-GBT": r"\must{}"}


def model(row):
    for f in MOA:
        if row == C.MOA_COST_SHORT[f]:
            return C.MOA_BR[f]["dense"]
    fam = next(f for f in C.SELECTED if C.SHORT[f] == row)
    return C.SELECTED[fam]["dense"]


def learnability():
    out = {}
    for f in sorted((K.RUNS / "learnability").glob("*.json")):
        r = K.read(f)
        out[r["stream"], r["seed"]] = r
    calib = [out[s, seed]["micro_f1"] for s in C.LEARNABILITY_CALIBRATION for seed in C.TUNE_SEEDS]
    return min(calib), {s: out[s, 1] for s in C.LEARNABILITY_TESTED}


def stream_data(stream):
    Y = K.labels(stream, 1)
    out = {}
    for row in ROWS:
        f = K.find([FOLDER], stream, model(row), 1)
        if f is None:
            continue
        r = K.read(f)
        if r.get("status"):
            out[row] = {"status": r["status"], "inferred": r.get("inferred", False), "detail": r.get("detail", "")}
            continue
        S = K.scores(f)
        c = K.metrics(Y, S >= 0.5)
        out[row] = {"cpu": r["cpu_time_s"], "mem": r.get("peak_footprint_mb") or r.get("peak_rss_mb"),
                    "heap": r.get("heap_used_peak_mb"), "micro": c["micro_f1"], "macro": c["macro_f1"],
                    "rl": K.ranking(Y, S)["ranking_loss"], "sketch": r.get("sketch_switched_at")}
    tb = evaluate.trivial_baselines(Y)
    cut = {nm: K.metrics(Y, tb[nm][0]) for nm in tb}
    triv = {"prior_rl": K.ranking(Y, tb["prior"][1])["ranking_loss"],
            "best_micro": max(v["micro_f1"] for v in cut.values()),
            "best_macro": max(v["macro_f1"] for v in cut.values())}
    return out, triv


def fsec(x):
    return f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def table(data):
    cols = C.SCALE_LABELS + C.SCALE_FEATURES

    def cells(row, key, fmt):
        out = []
        for s in cols:
            v = data[s].get(row)
            if v is None:
                out.append("")
            else:
                out.append("--" if "status" in v else fmt(v[key]))
        return out

    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & \multicolumn{4}{c}{Labels (two features per label)} & \multicolumn{3}{c}{Features (10 labels)} \\",
             r"\cmidrule(lr){2-5}\cmidrule(l){6-8}",
             "Method & " + " & ".join(str(x) for x in LS + DS) + r" \\", r"\midrule"]
    for row in ROWS:
        lines.append(TABLE_NAME.get(row, row) + " & " + " & ".join(cells(row, "cpu", fsec)) + r" \\")
    lines += [r"\midrule", r"\multicolumn{8}{@{}l}{Peak memory (MB)} \\", r"\midrule"]
    for row in ROWS:
        lines.append(TABLE_NAME.get(row, row) + (r"\textsuperscript{r}" if row in RSS else "") + " & "
                     + " & ".join(cells(row, "mem", lambda x: f"{x:,.0f}")) + r" \\")
    lines += [r"\botrule", r"\end{tabular}"]
    K.write_table("tab_app_scale.tex", "\n".join(lines))


def finished(data, row, streams):
    return all("cpu" in data[s].get(row, {}) for s in streams)


def run(num):
    threshold, tested = learnability()
    streams = list(dict.fromkeys(C.SCALE_LABELS + C.SCALE_FEATURES + C.SCALE_FIXED))
    data, triv = {}, {}
    for s in streams:
        data[s], triv[s] = stream_data(s)
    table(data)
    a0, a1 = C.SCALE_LABELS[0], C.SCALE_LABELS[-1]
    must = K.CONTROL

    num.section("Cost against the number of labels on learnable streams (Table 15, Fig. 2b)")
    num.add("Learnability threshold: lowest micro-F1 of the forest per label on the synthetic tuning streams",
            f"{threshold:.4f}")
    num.add("Learnability (micro-F1, passes)", "; ".join(f"{s} {r['micro_f1']:.3f} {r['micro_f1'] >= threshold}"
                                                       for s, r in tested.items()))
    num.add("MuSt-GBT CPU time (s), 10 to 100 labels", ", ".join(f"{data[s][must]['cpu']:.1f}" for s in C.SCALE_LABELS))
    num.add("MuSt-GBT CPU growth from 10 to 100 labels", f"{data[a1][must]['cpu'] / data[a0][must]['cpu']:.2f}")
    num.add("MuSt-GBT peak memory (MB), 10 to 100 labels",
            ", ".join(f"{data[s][must]['mem']:,.0f}" for s in C.SCALE_LABELS))
    num.add("CPU growth from 10 to 100 labels, by method",
            ", ".join(f"{row} {data[a1][row]['cpu'] / data[a0][row]['cpu']:.1f}" for row in ROWS
                      if finished(data, row, [a0, a1])))
    num.add("CPU relative to MuSt-GBT with 10 and with 100 labels",
            "; ".join(f"{row} " + "/".join(f"{data[s][row]['cpu'] / data[s][must]['cpu']:.1f}"
                                            if "cpu" in data[s].get(row, {}) else "DNF" for s in (a0, a1))
                      for row in ROWS))
    num.add("Methods that exceed 3 GB (first size)",
            ", ".join(f"{row} at {next(s for s in C.SCALE_LABELS if 'status' in data[s].get(row, {}))}" for row in ROWS
                      if any("status" in data[s].get(row, {}) for s in C.SCALE_LABELS)))
    num.add("Instance at which the sketch of MuSt-GBT is switched on",
            ", ".join(f"{L} labels: {data[s][must]['sketch'] or 'never'}" for L, s in zip(LS, C.SCALE_LABELS)))
    for key, best in (("macro", "best_macro"), ("micro", "best_micro")):
        for L, s in zip(LS, C.SCALE_LABELS):
            above = [row for row in ROWS if "cpu" in data[s].get(row, {}) and data[s][row][key] > triv[s][best]
                     and row not in {C.MOA_COST_SHORT[f] for f in MOA}]
            top = max((row for row in ROWS if "cpu" in data[s].get(row, {}) and row not in
                       {C.MOA_COST_SHORT[f] for f in MOA}), key=lambda r: data[s][r][key])
            num.add(f"{L} labels, {key}-F1 at 0.5: MuSt-GBT, best method, best trivial, methods above it",
                    f"{data[s][must][key]:.3f}, {top} {data[s][top][key]:.3f}, {triv[s][best]:.3f}, "
                    f"{', '.join(above) or 'none'}")
    num.add("Ranking loss of MuSt-GBT and of the prior, 10 to 100 labels",
            "; ".join(f"{data[s][must]['rl']:.3f}/{triv[s]['prior_rl']:.3f}" for s in C.SCALE_LABELS))

    b = C.SCALE_LABELS[:1] + C.SCALE_FEATURES
    num.add("Control with 10 labels: MuSt-GBT CPU (s) and peak memory (MB), 20 to 200 features",
            "; ".join(f"{data[s][must]['cpu']:.1f} s {data[s][must]['mem']:,.0f} MB" if "cpu" in data[s][must]
                      else f"{data[s][must]['status']} ({data[s][must]['detail']})" for s in b))
    grow = {row: data[b[-1]][row]["cpu"] / data[b[0]][row]["cpu"] for row in ROWS if finished(data, row, [b[0], b[-1]])}
    num.add(f"Control with 10 labels: CPU growth from 20 to 200 features of the {len(grow)} methods that finish",
            ", ".join(f"{row} {g:.2f}" for row, g in grow.items()) + f" (min {min(grow.values()):.1f}, "
            f"max {max(grow.values()):.1f})")

    moa = [C.MOA_COST_SHORT[f] for f in MOA]
    num.add("BR ensembles of MOA: growth from 10 to 100 labels",
            ", ".join(f"{row} {data[a1][row]['cpu'] / data[a0][row]['cpu']:.0f}" for row in moa))
    num.add("BR ensembles of MOA: largest resident set size and heap (MB, stream)",
            "; ".join(f"{row} {max(data[s][row]['mem'] for s in C.SCALE_LABELS):,.0f} "
                      f"({max(C.SCALE_LABELS, key=lambda s: data[s][row]['mem'])}) heap "
                      f"{max(data[s][row]['heap'] for s in C.SCALE_LABELS):,.0f}" for row in moa))
    for key in ("macro", "micro"):
        num.add(f"{key}-F1 at 0.5, MuSt-GBT against the BR ensembles of MOA (10 to 100 labels)",
                "; ".join(f"{row} " + "/".join(f"{data[s][row][key]:.3f}" for s in C.SCALE_LABELS) for row in [must] + moa))
    num.add("Ranking loss of MuSt-GBT minus that of each BR ensemble of MOA, 10 to 100 labels",
            "; ".join(f"{row} " + "/".join(f"{data[s][must]['rl'] - data[s][row]['rl']:+.3f}" for s in C.SCALE_LABELS)
                      for row in moa))

    c50, c100 = C.SCALE_FIXED[0], a1
    num.add("Control with 200 features: MuSt-GBT CPU (s) and peak memory (MB) with 50 and 100 labels",
            f"{data[c50][must]['cpu']:.1f} s {data[c50][must]['mem']:,.0f} MB; "
            f"{data[c100][must]['cpu']:.1f} s {data[c100][must]['mem']:,.0f} MB; "
            f"growth {data[c100][must]['cpu'] / data[c50][must]['cpu']:.2f}")
    for row in ("BR-SRP", "BR-LevBag", "BR-SRP (MOA)", "BR-LevBag (MOA)"):
        num.add(f"Control with 200 features: {row}, CPU growth from 50 to 100 labels and ratio to MuSt-GBT with 100",
                f"{data[c100][row]['cpu'] / data[c50][row]['cpu']:.2f}, {data[c100][row]['cpu'] / data[c100][must]['cpu']:.0f}")
    for s in (c50, c100):
        above = [row for row in ROWS if "cpu" in data[s].get(row, {}) and data[s][row]["macro"] >= triv[s]["best_macro"]]
        num.add(f"{s}: methods with macro-F1 at 0.5 at least that of the best trivial predictor ({triv[s]['best_macro']:.3f})",
                ", ".join(above) or "none")
    return data


def figure_series(data=None):
    if data is None:
        data = {s: stream_data(s)[0] for s in C.SCALE_LABELS}
    out = {}
    for row in [C.SHORT[f] for f in C.SELECTED]:
        vals = [data[s][row]["cpu"] if "cpu" in data[s].get(row, {}) else None for s in C.SCALE_LABELS]
        out[row] = vals
    return LS, out

