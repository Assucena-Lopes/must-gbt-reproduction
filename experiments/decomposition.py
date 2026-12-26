from __future__ import annotations

import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from experiments import config as C
from mlstream import evaluate, models
from mlstream.mo_tree import _sigmoid
from mlstream.streams import load_stream

FULL = C.ABLATION_DENSE["full"]
TRAININGS = {"A": FULL, "BC": FULL.replace("-D10-Anone", "-D10-Par-Anone"), "D": C.ABLATION_DENSE["bagging"]}
ALPHAS = [0.0125, 0.025, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
TUNE_SEEDS = (101, 102)
LR = 0.3
N_TREES = 40


def stem(stream, training, seed):
    return f"{stream}__{training}__s{seed}"


def run_one(args):
    stream, training, seed, folder = args
    folder = Path(folder)
    out = folder / f"{stem(stream, training, seed)}.json"
    if out.exists():
        return out.name, "exists"
    X, Y, pos = load_stream(stream, seed)
    n, L = Y.shape
    m = models.build(TRAININGS[training], L, X.shape[1], seed=seed)
    F0, R, Z = np.zeros((n, L)), np.zeros((n, L)), np.zeros((n, L))
    t0, c0 = time.perf_counter(), time.process_time()
    status, detail, done = None, None, n
    for i in range(n):
        x = dict(enumerate(X[i].tolist()))
        F0[i], R[i], Z[i] = m.components(x)
        m.learn(x, Y[i])
        if i % 100 == 0:
            if evaluate.footprint_mb() > C.MEMORY_LIMIT_MB:
                status, detail, done = "memory_limit", f"footprint above {C.MEMORY_LIMIT_MB} MB at instance {i}", i
                break
            if time.process_time() - c0 > C.MAX_HOURS * 3600:
                status, detail, done = "time_limit", f"CPU time above {C.MAX_HOURS} h at instance {i} of {n}", i
                break
    rec = {"stream": stream, "training": training, "model": TRAININGS[training], "seed": seed, "status": status,
           "detail": detail, "n": n, "L": L, "d": int(X.shape[1]), "n_done": done,
           "cpu_time_s": time.process_time() - c0, "time_s": time.perf_counter() - t0,
           "peak_footprint_mb": evaluate.footprint_mb(), "n_trees": len(m.trees),
           "sketch_switched_at": m.sketch_switched_at, "hist_mb_peak": m.hist_mb_peak, "drifts": pos}
    if status is None:
        (folder / "comps").mkdir(parents=True, exist_ok=True)
        arrays = {"F0": F0, "R": R} if training == "A" or folder.name == "decomposition_tuning" else {"R": R}
        np.savez_compressed(folder / "comps" / f"{stem(stream, training, seed)}.npz", **arrays)
        if training != "BC" and folder.name == "decomposition":
            (folder / "scores").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(folder / "scores" / f"{stem(stream, training, seed)}.npz",
                                S=_sigmoid(Z).astype(np.float32).astype(np.float16))
    folder.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec))
    return out.name, f"{status or 'ok'}, {rec['cpu_time_s']:.0f} s"


def run(jobs, workers):
    with Pool(workers, maxtasksperchild=1) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)


def tune(workers):
    folder = C.RUNS / "decomposition_tuning"
    run([(s, "BC", seed, str(folder)) for s in C.DENSE_TUNE for seed in TUNE_SEEDS], workers)
    score = {}
    for a in ALPHAS:
        per = []
        for s in C.DENSE_TUNE:
            vals = []
            for seed in TUNE_SEEDS:
                Y = load_stream(s, seed)[1]
                c = np.load(folder / "comps" / f"{stem(s, 'BC', seed)}.npz")
                vals.append(evaluate.metrics(Y, _sigmoid(c["F0"] + a * c["R"]) >= 0.5)["macro_f1"])
            per.append(np.mean(vals))
        score[a] = float(np.mean(per))
    best = max(score.values())
    alpha = min(a for a, v in score.items() if v == best)
    (folder / "alpha.json").write_text(json.dumps({"alpha": alpha, "macro_f1": {str(a): v for a, v in score.items()}}))
    print("alpha", alpha, flush=True)


def main(workers):
    run([(s, t, seed, str(C.RUNS / "decomposition")) for s in C.ABLATION_DENSE_STREAMS for seed in C.seeds(s)
         for t in TRAININGS], workers)
