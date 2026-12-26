from __future__ import annotations

import numpy as np

from experiments import config as C

from . import common as K

V = C.VECTORIZED
FOLDERS = [f"vectorized_r{r}" for r in C.COST_REPS]


def records(stream, seed, version):
    fs = [K.find([x], stream, V[version], seed) for x in FOLDERS]
    assert all(f is not None for f in fs), (stream, version)
    rs = [K.read(f) for f in fs]
    assert not any(r["status"] for r in rs), (stream, version)
    return rs


def run(num):
    cpu, mem, same, switch, labels = {}, {}, [], {}, {}
    for s, seed in C.VECTORIZED_STREAMS:
        for v in V:
            rs = records(s, seed, v)
            cpu[s, v] = float(np.median([r["cpu_time_s"] for r in rs]))
            m = [r["peak_memory_mb"] for r in rs if r["peak_memory_mb"] is not None]
            mem[s, v] = max(m) if m else None
        labels[s] = rs[0]["L"]
        same += [a["scores_sha256"] == b["scores_sha256"]
                 for a, b in zip(records(s, seed, "per_label"), records(s, seed, "vectorized"))]
        switch[s] = [r["sketch_switched_at"] for r in records(s, seed, "full")]

    def ratio(s, x, y):
        return cpu[s, x] / cpu[s, y]

    t16 = [s for s, _ in C.SHARE_COST_STREAMS]
    every = [s for s, _ in C.VECTORIZED_STREAMS]
    ca = {s: ratio(s, "vectorized", "full") for s in t16}
    lo, hi = min(ca, key=ca.get), max(ca, key=ca.get)
    sk = C.VECTORIZED_SKETCH

    num.section("Vectorised booster per label against the full method, isolated runs on the Linux server (Appendix G)")
    num.add("Runs in which the vectorised booster gives the same scores as the booster per label",
            f"{sum(same)} of {len(same)}")
    num.add("Sketch switched on in the full method on the 11 datasets of Table 16",
            f"{sum(x is not None for s in t16 for x in switch[s])} of {sum(len(switch[s]) for s in t16)}")
    num.add("CPU ratio vectorised / full on the 11 datasets, median of three: geometric mean (RBF, real), min, max",
            f"{K.geomean(list(ca.values())):.2f} ({K.geomean([ca[s] for s in t16 if s in C.RBF]):.2f}, "
            f"{K.geomean([ca[s] for s in t16 if s not in C.RBF]):.2f}), {ca[lo]:.2f} ({lo}), {ca[hi]:.2f} ({hi})")
    num.add("Datasets with the CPU ratio vectorised / full above 1",
            ", ".join(f"{s} ({ca[s]:.2f})" for s in t16 if ca[s] > 1) or "none")
    num.add("CPU ratio per label / full on the 11 datasets in the same runs: geometric mean",
            f"{K.geomean([ratio(s, 'per_label', 'full') for s in t16]):.2f}")
    num.add("CPU ratio per label / vectorised: geometric mean on the 11 datasets and on all 16 streams",
            f"{K.geomean([ratio(s, 'per_label', 'vectorized') for s in t16]):.2f}, "
            f"{K.geomean([ratio(s, 'per_label', 'vectorized') for s in every]):.2f}")
    num.add("Sketch switched on in the full method (instance, first repetition)",
            ", ".join(f"{s} ({labels[s]} labels) " + (f"{switch[s][0]:,}" if switch[s][0] is not None else "never")
                      for s in every if s not in t16))
    num.add("CPU ratio vectorised / full where the sketch switches on (25, 50 and 100 labels, mediamill)",
            ", ".join(f"{ratio(s, 'vectorized', 'full'):.2f}" for s in sk))
    num.add("CPU ratio vectorised / full on the stream with 10 labels and two features per label",
            f"{ratio('moa_part_esc_L10', 'vectorized', 'full'):.2f}")
    num.add("Peak memory of the vectorised booster on the same four streams, GB (1 GB = 1,000 MB)",
            ", ".join(f"{mem[s, 'vectorized'] / 1000:.1f}" for s in sk))
    full_mem = [mem[s, "full"] for s in sk]
    num.add("Peak memory of the full method on the same four streams, GB",
            f"{min(full_mem) / 1000:.1f} to {max(full_mem) / 1000:.1f}")
    r = [ratio(s, "vectorized", "full") for s in sk]
    num.add("Streams with the sketch on which the CPU ratio is below 5; ratio with 100 labels above that with 25",
            (", ".join(f"{s} ({x:.2f})" for s, x in zip(sk, r) if x < 5) or "none")
            + f"; {'yes' if r[2] > r[0] else 'no'}")
    mr = [mem[s, "vectorized"] / mem[s, "full"] for s in t16
          if mem[s, "vectorized"] is not None and mem[s, "full"] is not None]
    num.add("Peak memory ratio vectorised / full on the 11 datasets (min-max, datasets with the peak recorded)",
            f"{min(mr):.2f} to {max(mr):.2f} ({len(mr)} datasets)")
