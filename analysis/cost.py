from __future__ import annotations

import numpy as np

from experiments import config as C
from mlstream import evaluate

from . import common as K

FAMS = [f for f in C.SELECTED if f not in ("BR-LR", "BR-SGBT")] + ["BR-LR", "BR-SGBT"]
ONE_RUN_MEDIAMILL = {"BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"}
MOA_ROWS = {C.MOA_COST_SHORT[f]: f for f in ("BR-ARF", "BR-LevBag", "BR-SRP")}
COST_ROWS = ["MuSt-GBT", "BR-LR", "ML-BELS", "ARkNN", "MLSAMPkNN", "MLHAT", "BR-ARF", "BR-LevBag", "BR-SRP", *MOA_ROWS,
             "BR-SGBT"]
BLUE, ORANGE, GREY, GREY2 = "#257de0", "#f47230", "#6f6e6a", "#a3a29c"
INK, INK2, GRID, AXIS = "#191919", "#52514e", "#e6e5df", "#b9b8b0"
BR = {"BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"}


def short(fam):
    return C.SHORT[fam]


def mem(r):
    return r.get("peak_footprint_mb") or r.get("peak_rss_mb")


def runs(stream, fam, seed, moa=False):
    m = (C.MOA_BR if moa else C.SELECTED)[fam][C.regime(stream)]
    out = []
    for rep in C.COST_REPS:
        f = K.find([f"{'moa_' if moa else ''}cost_r{rep}"], stream, m, seed)
        if f is not None:
            out.append(K.read(f))
    return out


def row_runs(stream, row, seed):
    if row in MOA_ROWS:
        return runs(stream, MOA_ROWS[row], seed, moa=True)
    return runs(stream, next(f for f in FAMS if short(f) == row), seed)


def rounded(x, dec=0):
    return float(f"{x:.{dec}f}" if x >= 10 else f"{x:.1f}")


def fsec(x):
    return f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def cost_cells():
    cpu, ratio, peak, rss = {}, {}, {}, {}
    for s, seed in C.COST_STREAMS:
        rows = {m: row_runs(s, m, seed) for m in COST_ROWS}
        ref = float(np.median([r["cpu_time_s"] for r in rows[K.CONTROL] if not r.get("status")]))
        for m in COST_ROWS:
            rs = rows[m]
            if not rs or rs[0].get("status"):
                cpu[m, s] = None
                continue
            c = [r["cpu_time_s"] for r in rs]
            med = float(np.median(c))
            cpu[m, s] = (rounded(med), len(c) == 1)
            ratio[m, s] = rounded(med / ref, 2)
            peak[m, s] = rounded(float(np.median([mem(r) for r in rs])))
            rss[m] = rss.get(m, True) and all(not r.get("peak_footprint_mb") for r in rs)
    return cpu, ratio, peak, rss


def moa_ratios():
    out = {}
    for row, fam in MOA_ROWS.items():
        rs = []
        for s, seed in C.COST_STREAMS:
            a, b = runs(s, fam, seed, moa=True), runs(s, "sGBDT-MO", seed)
            rs.append(np.median([r["cpu_time_s"] for r in a]) / np.median([r["cpu_time_s"] for r in b]))
        out[row] = (float(f"{K.geomean(rs):.3g}"), rs)
    return out


def cost_ratios():
    out = {}
    for fam in K.FAMILIES:
        rs, used = [], []
        for s, seed in C.COST_STREAMS:
            a, b = [runs(s, f, seed) for f in (fam, "sGBDT-MO")]
            if a and b and not any(r.get("status") for r in a + b):
                rs.append(np.median([r["cpu_time_s"] for r in a]) / np.median([r["cpu_time_s"] for r in b]))
                used.append(s)
        out[short(fam)] = (float(f"{K.geomean(rs):.3g}") if rs else np.nan, used)
    return out


def cost_table(cpu, ratio, peak, rss, qc):
    names = [s for s, _ in C.COST_STREAMS]
    single = r"\textsuperscript{a}"
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Method & yeast & scene & RBF-abr. & Part-abr. & TMC2007 & mediamill & Ratio \\", r"\midrule"]
    for m in COST_ROWS:
        row = []
        for s in names:
            v = cpu[m, s]
            sup = single if v and v[1] and m.startswith("BR-") and s == "mediamill" else ""
            row.append("--" if v is None else fsec(v[0]) + sup)
        if m == "BR-SGBT":
            rt = f"{K.geomean(ratio[m, s] for s in names if cpu[m, s] is not None):.0f}" + r"\textsuperscript{b}"
        elif m == K.CONTROL:
            rt = "1"
        else:
            g = qc[m][0]
            rt = f"{g:.3f}" if g < 1 else f"{g:.1f}" if g < 10 else f"{g:.0f}"
        lines.append(K.name(m) + " & " + " & ".join(row) + f" & {rt}" + r" \\")
    lines += [r"\midrule", r"\multicolumn{8}{@{}l}{Peak memory (MB)} \\", r"\midrule"]
    for m in COST_ROWS:
        cells = ["--" if cpu[m, s] is None else f"{peak[m, s]:,.0f}" + (single if cpu[m, s][1] and m.startswith("BR-")
                                                                       and s == "mediamill" else "") for s in names]
        lines.append(K.name(m) + (r"\textsuperscript{r}" if rss.get(m) else "") + " & " + " & ".join(cells) + r" & \\")
    lines += [r"\botrule", r"\end{tabular}"]
    return "\n".join(lines)


def scaling():
    Ls = [int(s.split("L")[-1]) for s in C.SCALE_STREAMS]
    data, triv = {}, {}
    for s in C.SCALE_STREAMS:
        Y = K.labels(s, 1)
        tb = evaluate.trivial_baselines(Y)
        cut = {nm: K.metrics(Y, tb[nm][0]) for nm in tb}
        best = {}
        for k in ("micro_f1", "macro_f1"):
            top = max(v[k] for v in cut.values())
            best[k] = (top, " = ".join(nm for nm in cut if cut[nm][k] == top))
        triv[s] = best
        for fam in FAMS:
            f = K.find(["scaling"], s, C.SELECTED[fam]["dense"], 1)
            if f is None:
                continue
            r = K.read(f)
            if r.get("status"):
                data[short(fam), s] = {"status": r["status"], "inferred": r.get("inferred", False)}
                continue
            S = K.scores(f)
            c = K.metrics(Y, S >= 0.5)
            data[short(fam), s] = {"cpu": r["cpu_time_s"], "mem": mem(r), "micro": c["micro_f1"], "macro": c["macro_f1"]}
    return Ls, data, triv


FS = 8


def style(plt):
    plt.rcParams.update({"font.size": FS, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "axes.labelcolor": INK2, "axes.labelsize": FS, "pdf.fonttype": 42, "axes.titlesize": FS})


def colour(m):
    return BLUE if m == K.CONTROL else ORANGE if m in BR else GREY


def marker(m):
    return "o" if m == K.CONTROL else "s" if m in BR else "^"


def dash(m):
    return "-" if m == K.CONTROL or m in BR else (0, (4, 1.6))


def clean(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2.5, width=0.6)
    ax.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.set_axisbelow(True)


def spread(ys, gap):
    order = np.argsort(ys)
    out = np.array(ys, dtype=float)
    for _ in range(200):
        moved = False
        for a, b in zip(order[:-1], order[1:]):
            dd = gap - (out[b] - out[a])
            if dd > 1e-6:
                out[a] -= dd / 2
                out[b] += dd / 2
                moved = True
        if not moved:
            break
    return out


NUDGE = {"MuSt-GBT": (6, 0), "BR-SRP": (5, -1), "BR-ARF": (5, -1), "BR-LevBag": (5, 1), "ARkNN": (5, -2), "MLHAT": (5, 0),
         "MLSAMPkNN": (4, -8), "ML-BELS": (0, 8), "BR-LR": (5, -1)}


def save(fig, name):
    p = K.OUT / "figures" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    print("wrote", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p, flush=True)


def figure(rank, qc, Ls, series):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    cpu_x = {m: qc[m][0] for m in rank}
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.17, 2.1), gridspec_kw={"width_ratios": [1.38, 1]})
    for m in rank:
        a.scatter(cpu_x[m], rank[m], s=30 if m == K.CONTROL else 18, color=colour(m), marker=marker(m), zorder=3,
                  linewidths=0)
    for m in rank:
        dx, dy = NUDGE[m]
        a.annotate(m, (cpu_x[m], rank[m]), xytext=(dx, dy), textcoords="offset points", fontsize=FS, color=INK,
                   ha="right" if dx < 0 else ("center" if dx == 0 else "left"), va="center",
                   fontweight="bold" if m == K.CONTROL else "normal")
    a.minorticks_off()
    a.set_xscale("log")
    a.set_xlim(0.008, 1100)
    a.set_xticks([0.01, 0.1, 1, 10, 100])
    a.set_xticklabels(["0.01×", "0.1×", "1×", "10×", "100×"])
    a.set_ylim(8.3, 1.3)
    a.set_xlabel("CPU time relative to MuSt-GBT (log scale)")
    a.set_ylabel("Mean rank in macro-F1\n(lower is better)")
    a.set_title("(a)", loc="left", color=INK)
    clean(a)
    a.spines["bottom"].set_bounds(0.008, 100)

    ends = {}
    for m, vals in series.items():
        xs = [L for L, v in zip(Ls, vals) if v is not None]
        ys = [rounded(v) for v in vals if v is not None]
        b.plot(xs, ys, color=colour(m), linewidth=1.7 if m == K.CONTROL else 1.0, zorder=4 if m == K.CONTROL else 3,
               linestyle=dash(m), marker=marker(m), markersize=3.0 if m == K.CONTROL else 2.6, markeredgewidth=0)
        ends[m] = (xs[-1], ys[-1])
        if xs[-1] < Ls[-1]:
            b.plot([xs[-1]], [ys[-1]], color=colour(m), marker="x", markersize=4.6, markeredgewidth=1.1,
                   linestyle="none", zorder=5)
    full = [m for m in ends if ends[m][0] == Ls[-1]]
    pos = spread([np.log10(ends[m][1]) for m in full], 0.56)
    for m, p in zip(full, pos):
        b.text(116, 10 ** p, m, fontsize=FS, color=INK, va="center", fontweight="bold" if m == K.CONTROL else "normal")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(7.5, 520)
    b.set_xticks(Ls)
    b.set_xticklabels([str(L) for L in Ls])
    b.minorticks_off()
    b.set_ylim(0.2, 90000)
    b.set_yticks([1, 10, 100, 1000, 10000])
    b.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    b.set_xlabel("Number of labels (log scale)")
    b.set_ylabel("CPU time (s, log scale)")
    b.set_title("(b)", loc="left", color=INK)
    clean(b)
    b.spines["bottom"].set_bounds(Ls[0], Ls[-1])
    handles = [plt.Line2D([], [], color=BLUE, lw=1.7, marker="o", markersize=3.4, markeredgewidth=0, label="MuSt-GBT"),
               plt.Line2D([], [], color=ORANGE, lw=1.0, marker="s", markersize=3.0, markeredgewidth=0,
                          label="BR ensembles"),
               plt.Line2D([], [], color=GREY, lw=1.0, linestyle=(0, (4, 1.6)), marker="^", markersize=3.2,
                          markeredgewidth=0, label="other methods"),
               plt.Line2D([], [], color=ORANGE, marker="x", markersize=4.6, markeredgewidth=1.1, linestyle="none",
                          label="then over 3 GB")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=FS, handlelength=1.8,
               columnspacing=1.2, handletextpad=0.5, borderpad=0.1, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.92), w_pad=0.8, pad=0.3)
    save(fig, "Fig2.pdf")
    plt.close(fig)


def run(num, all31):
    cpu, ratio, peak, rss = cost_cells()
    qc = cost_ratios()
    mq = moa_ratios()
    K.write_table("tab_cost.tex", cost_table(cpu, ratio, peak, rss, {**qc, **mq}))
    rank = {m: K.r2(all31["macro_f1"]["rank"][m]) for m in K.ORDER}
    from . import scale

    figure(rank, qc, *scale.figure_series())
    quality_figure(all31, qc)
    Ls, data, triv = scaling()

    num.section("Cost, isolated runs (median of the repetitions)")
    num.add("Geometric mean of the CPU ratio to MuSt-GBT (datasets used)",
            ", ".join(f"{m} {qc[m][0]:.3g} ({len(qc[m][1])})" for m in K.ORDER))
    names = [s for s, _ in C.COST_STREAMS]
    br = ["BR-ARF", "BR-SRP", "BR-LevBag"]
    small = [ratio[m, s] for m in br for s in names[:-1] if (m, s) in ratio]
    mm = [ratio[m, "mediamill"] for m in br if (m, "mediamill") in ratio]
    num.add("BR ensembles of trees, ratio on the five smaller datasets (min-max)", f"{min(small):.0f}-{max(small):.0f}")
    num.add("BR ensembles of trees, ratio on mediamill (min-max)", f"{min(mm):.0f}-{max(mm):.0f}")
    sg = [ratio["BR-SGBT", s] for s in names if cpu["BR-SGBT", s] is not None]
    num.add("BR-SGBT, ratio where it finishes (min-max)", f"{min(sg):.0f}-{max(sg):.0f}")
    num.add("MuSt-GBT peak memory, MB (min-max)", f"{min(peak[K.CONTROL, s] for s in names):,.0f}-"
                                                  f"{max(peak[K.CONTROL, s] for s in names):,.0f}")
    for m in ("MLHAT", "ML-BELS", "ARkNN"):
        num.add(f"MuSt-GBT peak memory above {m} on every cost dataset",
                all(peak[K.CONTROL, s] > peak[m, s] for s in names if (m, s) in peak))
    moa_numbers(num, mq, qc)
    dnf_numbers(num)
    cap_numbers(num)

    num.section("Scaling with the number of labels")
    for fam in FAMS:
        m = short(fam)
        cells = []
        for s in C.SCALE_STREAMS:
            v = data.get((m, s))
            cells.append("" if v is None else ("DNF*" if v.get("inferred") else f"DNF ({v['status']})") if "status" in v
                         else f"{rounded(v['cpu']):,.0f} s / {rounded(v['mem']):,.0f} MB / macro-F1 {v['macro']:.3f}")
        num.add(m, "; ".join(f"L={L}: {c}" for L, c in zip(Ls, cells)))
    for m in ("BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"):
        rel = [f"{rounded(data[m, s]['cpu'] / data[K.CONTROL, s]['cpu'], 2):g}" if "cpu" in data.get((m, s), {}) else "-"
               for s in C.SCALE_STREAMS]
        num.add(f"{m}: CPU relative to MuSt-GBT", ", ".join(rel))
    first, last = C.SCALE_STREAMS[0], C.SCALE_STREAMS[-1]
    gr = [data[m, last]["cpu"] / data[m, first]["cpu"] for m in ("BR-ARF", "BR-SRP", "BR-LevBag")
          if "cpu" in data.get((m, last), {}) and "cpu" in data.get((m, first), {})]
    num.add(f"BR ensembles of trees: CPU growth from L={Ls[0]} to L={Ls[-1]} (min-max)", f"{min(gr):.1f}-{max(gr):.1f}")
    for s, L in zip(C.SCALE_STREAMS, Ls):
        top = max(v["macro"] for (m, ss), v in data.items() if ss == s and "macro" in v)
        num.add(f"L={L}: best trivial macro-F1 (0.5 threshold); best macro-F1 of the methods",
                f"{triv[s]['macro_f1'][0]:.3f} ({triv[s]['macro_f1'][1]}); {top:.3f}")
    return qc


def moa_numbers(num, mq, qc):
    num.section("BR ensembles in MOA (cost reference)")
    names = [s for s, _ in C.COST_STREAMS]
    num.add("Geometric mean of the CPU ratio to MuSt-GBT", ", ".join(f"{m} {v[0]:.3g}" for m, v in mq.items()))
    pairs = [(m, s, r) for m, v in mq.items() for s, r in zip(names, v[1])]
    num.add("Pairs of ensemble and dataset in which MuSt-GBT uses less CPU time",
            f"{sum(r > 1 for _, _, r in pairs)} of {len(pairs)}; exceptions: "
            + ", ".join(f"{m} on {s} ({r:.1f})" for m, s, r in pairs if r <= 1))
    num.add("River ratio / MOA ratio", ", ".join(f"{f} {qc[f][0] / mq[m][0]:.1f}" for m, f in MOA_ROWS.items()))
    rs = [r for m, f in MOA_ROWS.items() for s, seed in C.COST_STREAMS for r in runs(s, f, seed, moa=True)]
    top = max(rs, key=lambda r: r["peak_rss_mb"])
    num.add("Largest resident set size, MB (dataset); largest heap in use, MB",
            f"{top['peak_rss_mb']:,.0f} ({top['stream']}); {max(r['heap_used_peak_mb'] for r in rs):,.0f}")
    num.add("Datasets with a resident set size above 2,900 MB",
            ", ".join(sorted({r["stream"] for r in rs if r["peak_rss_mb"] > 2900})))
    qual = []
    for s, seed in C.COST_STREAMS:
        mu = runs(s, "sGBDT-MO", seed)[0]["overall"]
        for m, f in MOA_ROWS.items():
            q = runs(s, f, seed, moa=True)[0]["cut"]
            qual.append((m, s, mu["macro_f1"] > q["macro_f1"], mu["micro_f1"] > q["micro_f1"]))
    num.add("Pairs of MOA ensemble and cost dataset (repetition 1) in which MuSt-GBT has a higher macro-F1",
            f"{sum(a for _, _, a, _ in qual)} of {len(qual)}")
    num.add("Pairs in which MuSt-GBT has a higher micro-F1; exceptions",
            f"{sum(b for _, _, _, b in qual)} of {len(qual)}; " + ", ".join(f"{m} on {s}" for m, s, _, b in qual if not b))
    tune = {}
    for f in sorted((K.RUNS / "moa_tuning").glob("*.json")):
        r = K.read(f)
        a = K.read(K.RUNS / "tuning" / f"{r['stream']}__{r['model'][4:]}__s{r['seed']}.json")
        tune.setdefault((f"BR-{r['model'].split('-')[2]}", r["stream"]), []).append((r.get("cut"), a.get("overall"), a.get("status")))
    fams = sorted({f for f, _ in tune}, key=["BR-ARF", "BR-SRP", "BR-LevBag"].index)
    for reg in ("dense", "sparse"):
        cells = []
        for fam in fams:
            d = [np.mean([m["macro_f1"] for m, _, _ in v]) - np.mean([o["macro_f1"] for _, o, _ in v])
                 for (f, s), v in tune.items() if f == fam and s in C.TUNE[reg] and all(m and o for m, o, _ in v)]
            cells.append(f"{fam} {np.mean(d):+.3f} ({len(d)} streams)")
        num.add(f"Tuning streams, {reg}: mean over streams of the macro-F1 of the MOA version minus the River version "
                "(per stream, mean over the two seeds; streams where both finish)", ", ".join(cells))
    num.add("Tuning streams on which only the MOA version finishes (River status)",
            ", ".join(f"{f} on {s} ({v[0][2]})" for (f, s), v in sorted(tune.items(), key=lambda x: (fams.index(x[0][0]), x[0][1]))
                      if all(m for m, _, _ in v) and not any(o for _, o, _ in v)))


def dnf_numbers(num):
    import re

    num.section("Runs that did not finish in the main evaluation")
    rows = []
    for s in C.STREAMS:
        for fam in K.FAMILIES:
            for seed in C.seeds(s):
                f = K.find(K.MAIN, s, C.model_of(fam, s), seed)
                if f is not None:
                    r = K.read(f)
                    rows.append((s, fam, seed, r.get("status"), r.get("detail", ""), f.parent.name))
    for fam in K.FAMILIES:
        st = sorted({(s, x) for s, f, _, x, _, _ in rows if f == fam and x})
        if st:
            num.add(f"{short(fam)}: datasets with a DNF (reason)", ", ".join(f"{s} ({x})" for s, x in st))
    sparse = all(C.regime(s) == "sparse" for s, _, _, x, _, _ in rows if x)
    num.add("All datasets with a DNF are sparse", sparse)
    at = [(int(m.group(1)), s, fam, seed) for s, fam, seed, x, d, _ in rows if x == "memory_limit" and fam in BR
          for m in [re.search(r"instance (\d+)", d)] if m]
    late = [a for a in at if a[0] > 1400]
    num.add("BR ensembles of trees: largest instance of a memory DNF within 1,400, and the later ones",
            f"{max(a[0] for a in at if a[0] <= 1400):,}; " + ", ".join(f"{fam} {s} seed {seed} at {i:,}" for i, s, fam, seed in late))
    num.add("Runs repeated alone after a time DNF (folder rerun)",
            ", ".join(f"{short(fam)} {s} seed {seed}" for s, fam, seed, x, _, folder in rows if folder == "rerun" and not x))
    sg = []
    for s in C.STREAMS:
        for seed in (1, 2, 3, 4):
            f = K.find(["sgbt_evaluation"], s, C.model_of("BR-SGBT", s), seed)
            if f is not None and K.read(f).get("status"):
                sg.append((s, K.read(f)["status"]))
    num.add("BR-SGBT: datasets with a DNF, reasons", f"{len({s for s, _ in sg})}, {sorted({x for _, x in sg})}")


def cap_numbers(num):
    num.section("BR ensembles in River without the cap per tree")
    for s, seed in C.CAP_RUNS:
        cells = []
        for fam in ("BR-ARF", "BR-SRP", "BR-LevBag"):
            m = C.SELECTED[fam]["dense"]
            f = K.find(["cap"], s, m + "-nocap", seed)
            r = K.read(f)
            if r.get("status"):
                cells.append(f"{fam} DNF ({r['status']})")
                continue
            g = K.find(K.MAIN, s, m, seed)
            Y = K.labels(s, seed)
            a, b = K.metrics(Y, K.scores(f) >= 0.5), K.metrics(Y, K.scores(g) >= 0.5)
            cells.append(f"{fam} micro-F1 change {a['micro_f1'] - b['micro_f1']:+.3f}")
        num.add(f"{s} seed {seed}", ", ".join(cells))


def quality_figure(all31, qc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    x = {m: qc[m][0] for m in K.ORDER}
    nudge_mi = {"MuSt-GBT": (6, 0), "ML-BELS": (0, -9), "BR-LR": (5, 0), "ARkNN": (5, 0), "MLSAMPkNN": (5, 0),
                "MLHAT": (0, 8), "BR-ARF": (5, -3), "BR-SRP": (5, 6), "BR-LevBag": (5, -4)}
    nudge_ma = dict(NUDGE, **{"BR-LR": (-2, 8, "left")})
    fig, axes = plt.subplots(1, 2, figsize=(5.17, 2.6))
    for ax, met, letter, measure, nudge in ((axes[0], "micro_f1", "(a)", "micro-F1", nudge_mi),
                                            (axes[1], "macro_f1", "(b)", "macro-F1", nudge_ma)):
        for m in sorted(K.ORDER, key=lambda m: x[m]):
            y = K.r2(all31[met]["rank"][m])
            ax.scatter(x[m], y, s=30 if m == K.CONTROL else 18, color=colour(m), marker=marker(m), zorder=3,
                       linewidths=0)
            dx, dy, *ha = nudge[m]
            ax.annotate(m, (x[m], y), xytext=(dx, dy), textcoords="offset points", fontsize=FS, color=INK,
                        ha=ha[0] if ha else ("right" if dx < 0 else ("center" if dx == 0 else "left")), va="center",
                        fontweight="bold" if m == K.CONTROL else "normal")
        ax.set_xscale("log")
        ax.set_xlim(0.008, 1100)
        ax.set_xticks([0.01, 0.1, 1, 10, 100])
        ax.set_xticklabels(["0.01×", "", "1×", "", "100×"])
        ax.minorticks_off()
        ax.set_ylabel(f"Mean rank in {measure}\n(lower is better)")
        ax.set_title(letter, loc="left", color=INK)
        clean(ax)
        ax.spines["bottom"].set_bounds(0.008, 100)
    axes[0].set_ylim(6.9, 2.5)
    axes[1].set_ylim(8.3, 1.3)
    handles = [plt.Line2D([], [], color=c, marker=mk, markersize=4.4, markeredgewidth=0, linestyle="none", label=lab)
               for c, mk, lab in ((BLUE, "o", "MuSt-GBT"), (ORANGE, "s", "BR ensembles"), (GREY, "^", "other methods"))]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=FS, handletextpad=0.3,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("CPU time relative to MuSt-GBT (log scale)", fontsize=FS, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2, pad=0.4)
    save(fig, "Fig4.pdf")
    plt.close(fig)
