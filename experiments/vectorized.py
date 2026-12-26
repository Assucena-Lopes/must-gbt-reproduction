from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np

from experiments import config as C
from mlstream import models
from mlstream.evaluate import rss_mb
from mlstream.streams import load_stream


def peak_mb():
    try:
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmHWM:"):
                    return int(ln.split()[1]) / 2 ** 10
    except OSError:
        pass
    return rss_mb()


def out_path(rep, stream, version, seed):
    return C.RUNS / f"vectorized_r{rep}" / f"{stream}__{C.VECTORIZED[version]}__s{seed}.json"


def one(version, stream, seed, rep):
    X, Y, _ = load_stream(stream, seed)
    n, L = Y.shape
    model = models.build(C.VECTORIZED[version], L, X.shape[1], seed=seed)
    S = np.zeros((n, L), dtype=np.float32)
    status = None
    load0 = os.getloadavg()
    t0, c0 = time.perf_counter(), time.process_time()
    for i in range(n):
        x = dict(enumerate(X[i].tolist()))
        S[i] = model.predict_proba(x)
        model.learn(x, Y[i])
        if i % 100 == 0 and peak_mb() > C.VECTORIZED_MEMORY_MB:
            status = "memory_limit"
            break
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    rec = {"stream": stream, "model": C.VECTORIZED[version], "version": version, "seed": seed, "repetition": rep,
           "n": int(n), "L": int(L), "d": int(X.shape[1]), "status": status, "cpu_time_s": cpu, "time_s": wall,
           "peak_memory_mb": peak_mb(), "load_average_start": load0[0], "load_average_end": os.getloadavg()[0],
           "scores_sha256": hashlib.sha256(S.tobytes()).hexdigest()}
    if version == "full":
        rec["sketch_switched_at"] = model.sketch_switched_at
    out = out_path(rep, stream, version, seed)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec))


def main():
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for rep in C.COST_REPS:
        for stream, seed in C.VECTORIZED_STREAMS:
            for version in C.VECTORIZED:
                out = out_path(rep, stream, version, seed)
                if out.exists():
                    continue
                subprocess.run([sys.executable, "-m", "experiments.vectorized", version, stream, str(seed), str(rep)],
                               cwd=C.ROOT, env=env, check=True)
                print(out.name, flush=True)


if __name__ == "__main__":
    one(sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
