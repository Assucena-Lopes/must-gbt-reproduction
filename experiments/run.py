from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from functools import partial
from pathlib import Path

import numpy as np

from experiments.config import MAX_HOURS, MEMORY_LIMIT_MB, ROOT, RUNS
from mlstream import evaluate, models, moa_streams
from mlstream.streams import load_stream

HEAVY = ("BR-ARF", "BR-SRP", "BR-LevBag", "MLHAT", "BR-sGBDT", "MOA-BR", "XGB-")


def out_path(out_dir: Path, stream, model, seed):
    return out_dir / f"{stream}__{model}__s{seed}.json"


def _save_scores(out, **arrays):
    d = out.parent / "scores"
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / (out.stem + ".npz"), **arrays)


def _write(out, rec):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec))


def _time_dnf_seed(out_dir, stream, model, seed):
    for f in out_dir.glob(f"{stream}__{model}__s*.json"):
        if f.name == f"{stream}__{model}__s{seed}.json":
            continue
        try:
            r = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if r.get("status") == "time_limit" and "inferred_from_seed" not in r:
            return r.get("seed")
    return None


def run_job(job, out_dir: Path, max_hours: float, infer_time_dnf: bool, memory_mb: float = MEMORY_LIMIT_MB):
    stream, model, seed = job
    out = out_path(out_dir, stream, model, seed)
    if out.exists():
        return out.name, "exists"
    cpu_limit = max_hours * 3600 if max_hours > 0 else None
    wall_limit = 2 * cpu_limit if cpu_limit else None
    base = {"stream": stream, "model": model, "seed": seed}
    if cpu_limit and infer_time_dnf and (s0 := _time_dnf_seed(out_dir, stream, model, seed)) is not None:
        _write(out, {**base, "status": "time_limit", "detail": f"not run: seed {s0} stopped at the time limit",
                     "inferred_from_seed": s0})
        return out.name, f"DNF time (seed {s0} stopped at the time limit)"
    try:
        X, Y, pos = load_stream(stream, seed)
        window = 500 if len(X) >= 10000 else 100
        info = {"stream": stream, "model": model, "seed": seed, "n": len(X), "L": int(Y.shape[1]),
                "d": int(X.shape[1]), "drifts": pos, "window": window}
        if model.startswith("ML-BELS"):
            from mlstream import mlbels
            t0, c0 = time.perf_counter(), time.process_time()
            keys = {"a": "N1", "b": "N2", "c": "N3", "m": "max_learners"}
            hp = {keys[t[0]]: int(t[1:]) for t in model.split("-")[2:]}
            S, S_raw = mlbels.run(X, Y, seed=seed, **hp)
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            peak = evaluate.rss_mb()
            res = evaluate.from_scores(Y, S, window=window)
            _save_scores(out, S=S.astype(np.float16), S_raw=S_raw.astype(np.float32))
            res.update(time_s=wall, cpu_time_s=cpu, peak_rss_mb=peak, model_mb=float("nan"),
                       chunk_size=mlbels.chunk_size_for(len(X)), **info)
            _write(out, res)
            return out.name, f"{wall:.0f} s, micro-F1 {res['overall']['micro_f1']:.3f}"
        if model.startswith("XGB-"):
            from mlstream import batch_xgb
            t0, c0 = time.perf_counter(), time.process_time()
            try:
                S, extra = batch_xgb.run(X, Y, **batch_xgb.parse(model), memory_limit_mb=memory_mb,
                                         time_limit_s=cpu_limit, wall_limit_s=wall_limit)
            except evaluate.MemoryBudgetExceeded as e:
                _write(out, {**base, "status": "memory_limit", "detail": str(e)})
                return out.name, f"DNF memory ({e})"
            except evaluate.WallBackstopExceeded as e:
                _write(out, {**base, "status": "wall_backstop", "detail": str(e)})
                return out.name, f"wall-clock backstop, run again ({e})"
            except evaluate.TimeBudgetExceeded as e:
                _write(out, {**base, "status": "time_limit", "detail": str(e)})
                return out.name, f"DNF time ({e})"
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            res = evaluate.from_scores(Y, S, window=window)
            _save_scores(out, S=S.astype(np.float16))
            res.update(time_s=wall, cpu_time_s=cpu, peak_rss_mb=evaluate.rss_mb(), peak_footprint_mb=evaluate.footprint_mb(),
                       model_mb=float("nan"), **extra, **info)
            _write(out, res)
            return out.name, f"{wall:.0f} s, micro-F1 {res['overall']['micro_f1']:.3f}"
        if model.startswith("MOA-"):
            from mlstream import moa_bridge
            extra = {}
            try:
                S, wall, cpu, peak = moa_bridge.run(model, X, Y, seed, heap_mb=int(memory_mb), cpu_limit_s=cpu_limit,
                                                    timeout_s=wall_limit, info=extra)
            except moa_bridge.JavaOutOfMemory as e:
                _write(out, {**base, "status": "memory_limit", "detail": str(e), **extra})
                return out.name, f"DNF memory ({e})"
            except moa_bridge.JavaWallBackstop as e:
                _write(out, {**base, "status": "wall_backstop", "detail": str(e), **extra})
                return out.name, f"wall-clock backstop, run again ({e})"
            except moa_bridge.JavaTimeout as e:
                _write(out, {**base, "status": "time_limit", "detail": str(e), **extra})
                return out.name, f"DNF time ({e})"
            res = evaluate.from_scores(Y, S, window=window)
            sgbt = model.startswith("MOA-BR-SGBT")
            _save_scores(out, S=S.astype(np.float32 if sgbt else np.float16))
            res.update(time_s=wall, cpu_time_s=cpu, peak_rss_mb=peak, model_mb=float("nan"), **extra, **info)
            _write(out, res)
            return out.name, f"{wall:.0f} s, micro-F1 {res['overall']['micro_f1']:.3f}"
        m = models.build(model, Y.shape[1], X.shape[1], seed=seed)
        try:
            res, S = evaluate.prequential(m, X, Y, window=window, memory_limit_mb=memory_mb,
                                          time_limit_s=cpu_limit, wall_limit_s=wall_limit)
        except evaluate.MemoryBudgetExceeded as e:
            _write(out, {**base, "status": "memory_limit", "detail": str(e)})
            return out.name, f"DNF memory ({e})"
        except evaluate.WallBackstopExceeded as e:
            _write(out, {**base, "status": "wall_backstop", "detail": str(e)})
            return out.name, f"wall-clock backstop, run again ({e})"
        except evaluate.TimeBudgetExceeded as e:
            _write(out, {**base, "status": "time_limit", "detail": str(e)})
            return out.name, f"DNF time ({e})"
        _save_scores(out, S=S.astype(np.float16))
        res.update(info)
        for attr in ("n_replacements", "sketch_switched_at", "hist_mb_peak"):
            if hasattr(m, attr):
                res[attr] = getattr(m, attr)
        if stream.startswith("moa_part_"):
            res["drift_info"] = moa_streams.drift_info(stream, seed=seed)
        _write(out, res)
        return out.name, f"{res['time_s']:.0f} s, micro-F1 {res['overall']['micro_f1']:.3f}"
    except Exception:
        return out.name, "ERROR\n" + traceback.format_exc()


def run_jobs(jobs, out_dir: Path, workers: int = 4, max_hours: float = MAX_HOURS, infer_time_dnf: bool = False,
             memory_mb: float = MEMORY_LIMIT_MB):
    out_dir = Path(out_dir)
    jobs = [j for j in dict.fromkeys(jobs) if not out_path(out_dir, *j).exists()]
    for s, seed in {(j[0], j[2]) for j in jobs if j[0].startswith("moa_")}:
        moa_streams.load(s, seed)
    jobs.sort(key=lambda j: (j[2], not j[1].startswith(HEAVY)))
    print(f"{len(jobs)} runs to do in {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}, "
          f"{workers} at a time", flush=True)
    fn = partial(run_job, out_dir=out_dir, max_hours=max_hours, infer_time_dnf=infer_time_dnf, memory_mb=memory_mb)
    with mp.Pool(workers, maxtasksperchild=1) as pool:
        for i, (name, msg) in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            print(f"[{i}/{len(jobs)}] {name}: {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser(prog="python -m experiments.run",
                                 description="Prequential runs, one per (stream, model, seed).")
    ap.add_argument("--out", default=str(RUNS / "single"), help="output folder (default: runs/single)")
    ap.add_argument("--streams", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-hours", type=float, default=MAX_HOURS, help="CPU-time limit per run; 0 = none")
    ap.add_argument("--memory-mb", type=float, default=MEMORY_LIMIT_MB, help="memory limit per run in MB (default: 3000)")
    ap.add_argument("--infer-time-dnf", action="store_true",
                    help="record the other seeds of a (stream, model) pair as time DNF once one seed hits the limit")
    a = ap.parse_args()
    jobs = [(s, m, seed) for s in a.streams for m in a.models for seed in a.seeds]
    run_jobs(jobs, Path(a.out).resolve(), a.workers, a.max_hours, a.infer_time_dnf, a.memory_mb)


if __name__ == "__main__":
    main()
