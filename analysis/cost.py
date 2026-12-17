from __future__ import annotations

import numpy as np

from experiments import config as C
from mlstream import evaluate

from . import common as K

FAMS = [f for f in C.SELECTED if f not in ("BR-LR", "BR-SGBT")] + ["BR-LR", "BR-SGBT"]
ONE_RUN_MEDIAMILL = {"BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"}
COST_ROWS = ["MuSt-GBT", "BR-LR", "ML-BELS", "ARkNN", "MLSAMPkNN", "MLHAT", "BR-ARF", "BR-LevBag", "BR-SRP", "BR-SGBT"]
BLUE, ORANGE, GREY, GREY2 = "#257de0", "#f47230", "#6f6e6a", "#a3a29c"
INK, INK2, GRID, AXIS = "#191919", "#52514e", "#e6e5df", "#b9b8b0"
BR = {"BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"}


def short(fam):
    return C.SHORT[fam]


def mem(r):
    return r.get("peak_footprint_mb") or r.get("peak_rss_mb")


def runs(stream, fam, seed):
    m = C.SELECTED[fam][C.regime(stream)]
    out = []
    for rep in C.COST_REPS:
        f = K.find([f"cost_r{rep}"], stream, m, seed)
        if f is not None:
            out.append(K.read(f))
    return out


def rounded(x, dec=0):
    return float(f"{x:.{dec}f}" if x >= 10 else f"{x:.1f}")


def fsec(x):
    return f"{x:.1f}" if x < 10 else f"{x:,.0f}"


def cost_cells():
    cpu, ratio, peak = {}, {}, {}
    for s, seed in C.COST_STREAMS:
        rows = {fam: runs(s, fam, seed) for fam in FAMS}
        ours = [r["cpu_time_s"] for r in rows["sGBDT-MO"] if not r.get("status")]
        ref = float(np.median(ours))
        for fam in FAMS:
            rs = rows[fam]
            if not rs or rs[0].get("status"):
                cpu[short(fam), s] = None
                continue
            c = [r["cpu_time_s"] for r in rs]
            med = float(np.median(c))
            cpu[short(fam), s] = (rounded(med), len(c) == 1)
            ratio[short(fam), s] = rounded(med / ref, 2)
            peak[short(fam), s] = rounded(float(np.median([mem(r) for r in rs])))
    return cpu, ratio, peak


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


def cost_table(cpu, ratio, peak, qc):
    names = [s for s, _ in C.COST_STREAMS]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r"Method & yeast & scene & RBF-abr. & Part-abr. & TMC2007 & mediamill & Ratio \\", r"\midrule"]
    for m in COST_ROWS:
        row = []
        for s in names:
            v = cpu[m, s]
            sup = r"\textsuperscript{a}" if v and v[1] and m.startswith("BR-") and s == "mediamill" else ""
            row.append("--" if v is None else fsec(v[0]) + sup)
        if m == "BR-SGBT":
            rt = f"{K.geomean(ratio[m, s] for s in names if cpu[m, s] is not None):.0f}" + r"\textsuperscript{b}"
        elif m == K.CONTROL:
            rt = "1"
        else:
            g = qc[m][0]
            rt = f"{g:.3f}" if g < 1 else f"{g:.1f}" if g < 10 else f"{g:.0f}"
        lines.append(K.name(m) + " & " + " & ".join(row) + f" & {rt}" + r" \\")
    lines += [r"\midrule", r"\must{}, peak memory (MB) & " + " & ".join(f"{peak[K.CONTROL, s]:,.0f}" for s in names) + r" & \\",
              r"\botrule", r"\end{tabular}"]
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


def figure(rank, qc, Ls, data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
                         "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "axes.labelcolor": INK2, "axes.labelsize": 7, "pdf.fonttype": 42, "axes.titlesize": 7.2})

    def colour(m):
        return BLUE if m == K.CONTROL else ORANGE if m in BR else GREY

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

    cpu_x = {m: qc[m][0] for m in rank}
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.17, 2.1), gridspec_kw={"width_ratios": [1, 1.12]})
    for m in rank:
        a.scatter(cpu_x[m], rank[m], s=26 if m == K.CONTROL else 16, color=colour(m), zorder=3, linewidths=0)
    nudge = {"MuSt-GBT": (5, 3), "BR-SRP": (-5, -1), "BR-ARF": (-5, -1), "BR-LevBag": (-5, 2), "ARkNN": (5, -3),
             "MLHAT": (5, -2), "MLSAMPkNN": (0, -9), "ML-BELS": (-4, 3), "BR-LR": (3, 7)}
    for m in rank:
        dx, dy = nudge[m]
        a.annotate(m, (cpu_x[m], rank[m]), xytext=(dx, dy), textcoords="offset points", fontsize=6.3, color=INK,
                   ha="right" if dx < 0 else ("center" if dx == 0 else "left"), va="center",
                   fontweight="bold" if m == K.CONTROL else "normal")
    a.set_xscale("log")
    a.set_xlim(0.008, 300)
    a.set_xticks([0.01, 0.1, 1, 10, 100])
    a.set_xticklabels(["0.01×", "0.1×", "1×", "10×", "100×"])
    a.set_ylim(8.3, 1.3)
    a.set_xlabel("CPU time relative to MuSt-GBT (log scale)")
    a.set_ylabel("Mean rank in macro-F1 (lower is better)")
    a.set_title("(a) Rank against cost", loc="left", color=INK)
    clean(a)

    ends = {}
    for fam in FAMS:
        m = short(fam)
        vals = [rounded(data[m, s]["cpu"]) if "cpu" in data.get((m, s), {}) else None for s in C.SCALE_STREAMS]
        xs = [L for L, v in zip(Ls, vals) if v is not None]
        ys = [v for v in vals if v is not None]
        if not xs:
            continue
        b.plot(xs, ys, color=colour(m), linewidth=1.7 if m == K.CONTROL else 1.0, zorder=4 if m == K.CONTROL else 3,
               marker="o", markersize=2.6 if m == K.CONTROL else 2.0, linestyle="--" if m == "BR-SGBT" else "-")
        ends[m] = (xs[-1], ys[-1])
    full = [m for m in ends if ends[m][0] == Ls[-1]]
    pos = spread([np.log10(ends[m][1]) for m in full], 0.40)
    for m, p in zip(full, pos):
        b.text(228, 10 ** p, m, fontsize=6.3, color=INK, va="center", fontweight="bold" if m == K.CONTROL else "normal")
    limit = {"memory_limit": "over 3 GB", "time_limit": "over 12 h of CPU"}
    for m in ends:
        if m not in full:
            nxt = Ls[Ls.index(ends[m][0]) + 1]
            why = limit.get(data[m, C.SCALE_STREAMS[Ls.index(nxt)]]["status"], "did not finish")
            b.annotate(f"{m} ({why} at {nxt} labels)", ends[m], xytext=(5, 8), textcoords="offset points",
                       fontsize=6.3, color=INK, ha="left", va="center")
    b.set_xscale("log")
    b.set_yscale("log")
    b.set_xlim(8.5, 900)
    b.set_xticks(Ls)
    b.set_xticklabels([str(L) for L in Ls])
    b.minorticks_off()
    b.set_ylim(0.2, 90000)
    b.set_yticks([1, 10, 100, 1000, 10000])
    b.set_yticklabels(["1", "10", "100", "1,000", "10,000"])
    b.set_xlabel("Number of labels (log scale)")
    b.set_ylabel("CPU time (s, log scale)")
    b.set_title("(b) Cost against the number of labels", loc="left", color=INK)
    clean(b)
    b.spines["bottom"].set_bounds(8.5, 200)
    handles = [plt.Line2D([], [], color=BLUE, lw=1.7, label="MuSt-GBT"),
               plt.Line2D([], [], color=ORANGE, lw=1.0, label="BR ensembles"),
               plt.Line2D([], [], color=GREY, lw=1.0, label="other methods")]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=6.5, handlelength=1.6,
               columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=1.2)
    p = K.OUT / "figures" / "fig_cost.pdf"
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p)
    plt.close(fig)
    print("wrote", p.relative_to(C.ROOT) if p.is_relative_to(C.ROOT) else p, flush=True)


def run(num, all31):
    cpu, ratio, peak = cost_cells()
    qc = cost_ratios()
    K.write_table("tab_cost.tex", cost_table(cpu, ratio, peak, qc))
    rank = {m: K.r2(all31["macro_f1"]["rank"][m]) for m in K.ORDER}
    Ls, data, triv = scaling()
    figure(rank, qc, Ls, data)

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
    for s, L in zip(C.SCALE_STREAMS, Ls):
        num.add(f"L={L}: best trivial macro-F1 (0.5 threshold)", f"{triv[s]['macro_f1'][0]:.3f} ({triv[s]['macro_f1'][1]})")
    return qc
