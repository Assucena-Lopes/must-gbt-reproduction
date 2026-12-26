from __future__ import annotations

import argparse
import json

import numpy as np

from experiments import config as C
from experiments.run import out_path, run_jobs


def sample():
    from analysis.tuning import draw

    return draw()


def tuning(a):
    s = sample()
    models = [m for fam in C.GRIDS for m in s[fam]]
    streams = C.DENSE_TUNE + C.SPARSE_TUNE
    run_jobs([(st, m, seed) for st in streams for m in models for seed in C.TUNE_SEEDS], C.RUNS / "tuning",
             a.workers, C.MAX_HOURS, infer_time_dnf=True)
    run_jobs([(st, m, seed) for st in streams for m in C.SGBT_GRID for seed in C.TUNE_SEEDS], C.RUNS / "sgbt_tuning",
             a.workers, C.MAX_HOURS, infer_time_dnf=False)


def evaluation(a):
    fams = [f for f in C.SELECTED if f != "BR-SGBT"]
    jobs = [(s, C.model_of(f, s), seed) for s in C.STREAMS for f in fams for seed in C.seeds(s)]
    run_jobs(jobs, C.RUNS / "evaluation", a.workers, C.MAX_HOURS, infer_time_dnf=True)


def earlier(a):
    jobs = [(s, C.EARLIER_DENSE, seed) for s in C.STREAMS if C.regime(s) == "dense" for seed in C.seeds(s)]
    run_jobs(jobs, C.RUNS / "evaluation", a.workers, C.MAX_HOURS, infer_time_dnf=True)


def sgbt(a):
    jobs = [(s, C.model_of("BR-SGBT", s), seed) for s in C.STREAMS for seed in (1, 2, 3, 4)]
    run_jobs(jobs, C.RUNS / "sgbt_evaluation", a.workers, C.MAX_HOURS, infer_time_dnf=True)


def ablation(a):
    dense = [(s, m, seed) for v, m in C.ABLATION_DENSE.items() if v not in ("full", "init only")
             for s in C.ABLATION_DENSE_STREAMS for seed in C.seeds(s)]
    run_jobs(dense, C.RUNS / "ablation", a.workers, C.MAX_HOURS)
    sparse = [(s, m, seed) for v, m in C.ABLATION_SPARSE.items() if v != "full"
              for s in C.ABLATION_SPARSE_STREAMS for seed in C.seeds(s)]
    sparse += [(s, C.ABLATION_DENSE["init only"], seed) for s in C.ABLATION_DENSE_STREAMS for seed in C.seeds(s)]
    run_jobs(sparse, C.RUNS / "ablation_sparse", a.workers, C.MAX_HOURS)


def roots_only(a):
    jobs = [(s, C.ROOTS_ONLY[C.regime(s)], seed) for s in C.STREAMS for seed in C.seeds(s)]
    run_jobs(jobs, C.RUNS / "roots_only", a.workers, C.MAX_HOURS)


def isolated(jobs, folder):
    run_jobs(jobs, C.RUNS / folder, 1, C.MAX_HOURS)


def timing(a):
    isolated([(s, m, seed) for s, seed in C.TIMING_STREAMS for v, m in C.ABLATION_DENSE.items() if v != "init only"],
             "timing")


def cost(a):
    for rep in C.COST_REPS:
        for s, seed in C.COST_STREAMS:
            for fam in C.SELECTED:
                if rep > 1 and s == "mediamill" and fam in ("BR-ARF", "BR-SRP", "BR-LevBag", "BR-SGBT"):
                    continue
                m = C.model_of(fam, s)
                first = out_path(C.RUNS / "cost_r1", s, m, seed)
                if rep > 1 and first.exists() and json.loads(first.read_text()).get("status"):
                    continue
                isolated([(s, m, seed)], f"cost_r{rep}")


def monotone(streams, models, folder):
    out = C.RUNS / folder
    dnf = {}
    for s in streams:
        for m in models:
            f = out_path(out, s, m, 1)
            if m in dnf and not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"stream": s, "model": m, "seed": 1, "status": dnf[m][1], "inferred": True,
                                         "detail": f"DNF inferred from {dnf[m][0]} (monotone in the size)"}))
                continue
            isolated([(s, m, 1)], folder)
            r = json.loads(f.read_text())
            if r.get("status") in ("memory_limit", "time_limit") and m not in dnf:
                dnf[m] = (s, r["status"])


def scaling(a):
    monotone(C.SCALE_STREAMS, [C.SELECTED[fam]["dense"] for fam in C.SELECTED], "scaling")


def forest_micro(stream, seed, workers):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score

    from mlstream.streams import load_stream

    X, Y, _ = load_stream(stream, seed)
    idx = np.random.RandomState(0).permutation(len(X))
    tr, te = idx[: len(X) // 2], idx[len(X) // 2:]
    P = np.zeros((len(te), Y.shape[1]), dtype=np.int8)
    for j in range(Y.shape[1]):
        P[:, j] = RandomForestClassifier(200, min_samples_leaf=3, random_state=0, n_jobs=workers).fit(
            X[tr], Y[tr, j]).predict(X[te])
    return {"stream": stream, "seed": seed, "micro_f1": float(f1_score(Y[te], P, average="micro", zero_division=0)),
            "L": int(Y.shape[1]), "d": int(X.shape[1]), "card": float(Y.sum(1).mean())}


def learnability(a):
    out = C.RUNS / "learnability"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(s, seed) for s in C.LEARNABILITY_CALIBRATION for seed in C.TUNE_SEEDS]
    jobs += [(s, 1) for s in C.LEARNABILITY_TESTED]
    for s, seed in jobs:
        f = out / f"{s}__s{seed}.json"
        if not f.exists():
            f.write_text(json.dumps(forest_micro(s, seed, a.workers)))
            print(f.name, flush=True)


def scale_learnable(a):
    models = [C.SELECTED[fam]["dense"] for fam in C.SELECTED]
    moa = [C.MOA_BR[fam]["dense"] for fam in C.MOA_BR]
    monotone(C.SCALE_LABELS, models + moa, "scale_learnable")
    monotone(C.SCALE_LABELS[:1] + C.SCALE_FEATURES, models, "scale_learnable")
    monotone(C.SCALE_FIXED, models + moa, "scale_learnable")


def sensitivity(a):
    jobs = [(s, m, seed) for reg in ("dense", "sparse") for _, _, m in C.sensitivity_configs(reg)
            for s in C.TUNE[reg] for seed in C.TUNE_SEEDS]
    run_jobs(jobs, C.RUNS / "sensitivity", a.workers, C.MAX_HOURS)


def validation(a):
    from analysis import common, validation as V

    common.set_runs(C.RUNS)
    jobs = [(s, m, 1) for k, (s, n, L) in V.R1.items() if V.identity(s, n, L) for _, m in V.R1_MODELS.values()]
    jobs += [(s, V.R2_MODELS["ARkNN"][0], 1) for k, (s, n, L) in V.R2.items() if V.identity(s, n, L)]
    jobs += [(s, V.R3_MODEL, 1) for k, (s, n, L, card) in V.R3.items() if V.identity(s, n, L, card)]
    run_jobs(jobs, C.RUNS / "validation", a.workers, C.MAX_HOURS)
    for k, (s, n, L) in V.R2.items():
        if V.identity(s, n, L):
            for seed in V.R2_MODELS["ML-BELS"][1]:
                V.mlbels_scores(s, seed)
                print("ML-BELS", s, "seed", seed, flush=True)


def batch_draw():
    import numpy as np

    rng = np.random.default_rng(C.BATCH_DRAW_SEED)
    return [C.BATCH_GRID[i] for i in sorted(rng.choice(len(C.BATCH_GRID), C.BUDGET, replace=False))]


def fixed_data(stream):
    return stream in C.TEMPORAL or stream in C.TEXT


def batch_tuning(a):
    streams = C.DENSE_TUNE + C.SPARSE_TUNE
    run_jobs([(s, m, seed) for m in batch_draw() for s in streams for seed in C.TUNE_SEEDS], C.RUNS / "batch_tuning",
             a.workers, C.MAX_HOURS)


def batch(a):
    jobs = [(s, C.BATCH_SELECTED[C.regime(s)], seed) for s in C.STREAMS
            for seed in ((1,) if fixed_data(s) else C.seeds(s))]
    run_jobs(jobs, C.RUNS / "batch", a.workers, C.MAX_HOURS)


def moa_tuning(a):
    jobs = [(s, C.MOA_BR[fam][reg], seed) for reg in ("dense", "sparse") for s in C.TUNE[reg] for fam in C.MOA_BR
            for seed in C.TUNE_SEEDS]
    run_jobs(jobs, C.RUNS / "moa_tuning", min(a.workers, 2), C.MAX_HOURS)


def moa_cost(a):
    for rep in C.COST_REPS:
        for s, seed in C.COST_STREAMS:
            if rep > 1 and s == "mediamill":
                continue
            isolated([(s, C.MOA_BR[fam][C.regime(s)], seed) for fam in C.MOA_BR], f"moa_cost_r{rep}")


def batch_cost(a):
    for rep in C.COST_REPS:
        for s, seed in C.COST_STREAMS:
            if rep > 1 and s == "mediamill":
                continue
            isolated([(s, C.BATCH_SELECTED[C.regime(s)], seed)], f"batch_cost_r{rep}")


def per_label_server(a):
    m = C.ABLATION_DENSE["-shared"]
    run_jobs([(s, m, seed) for seed in (1, 2, 3, 4) for s in C.PART], C.RUNS / "per_label_server", a.workers,
             C.SERVER_MAX_HOURS, memory_mb=C.SERVER_MEMORY_MB)
    run_jobs([("mediamill", m, seed) for seed in C.seeds("mediamill")], C.RUNS / "per_label_server", a.workers,
             C.SERVER_MAX_HOURS, memory_mb=C.SERVER_MEMORY_LARGE_MB)


SHARE_PAIR = (C.ABLATION_DENSE["full"], C.ABLATION_DENSE["-shared"])


def per_label_cost(a):
    for rep in C.COST_REPS:
        for s, seed in C.SHARE_COST_STREAMS:
            isolated([(s, m, seed) for m in SHARE_PAIR], f"per_label_cost_r{rep}")


def per_label_cost_server(a):
    jobs = [(s, m, seed) for s, _ in C.SHARE_COST_STREAMS for seed in C.seeds(s) for m in SHARE_PAIR]
    run_jobs(jobs, C.RUNS / "per_label_cost_server", a.workers, C.MAX_HOURS)


def per_label_counts(a):
    from experiments import counts

    counts.run(SHARE_PAIR)


def cap(a):
    jobs = [(s, C.SELECTED[fam]["dense"] + "-nocap", seed) for s, seed in C.CAP_RUNS
            for fam in ("BR-ARF", "BR-SRP", "BR-LevBag")]
    run_jobs(jobs, C.RUNS / "cap", min(a.workers, 3), C.MAX_HOURS)


def multi_drift(a):
    jobs = [(s, C.SELECTED[fam]["dense"], seed) for s in C.MULTI_DRIFT for seed in C.seeds(s)
            for fam in C.SELECTED if fam != "BR-SGBT"]
    run_jobs(jobs, C.RUNS / "multi_drift", a.workers, C.MAX_HOURS)


def decomposition_tuning(a):
    from experiments import decomposition

    decomposition.tune(a.workers)


def decomposition(a):
    from experiments import decomposition as dec

    dec.main(a.workers)


def vectorized(a):
    from experiments import vectorized as vec

    vec.main()


def sgbt_reference(a):
    s, m, seeds = C.SGBT_REFERENCE
    run_jobs([(s, m, seed) for seed in seeds], C.RUNS / "sgbt_reference", 1, C.MAX_HOURS)


STEPS = {"tuning": tuning, "evaluation": evaluation, "earlier": earlier, "sgbt": sgbt, "ablation": ablation,
         "timing": timing, "cost": cost, "scaling": scaling, "sensitivity": sensitivity, "validation": validation,
         "batch_tuning": batch_tuning, "batch": batch, "moa_tuning": moa_tuning, "moa_cost": moa_cost,
         "per_label_server": per_label_server, "cap": cap, "sgbt_reference": sgbt_reference,
         "learnability": learnability, "scale_learnable": scale_learnable, "per_label_cost": per_label_cost,
         "per_label_cost_server": per_label_cost_server, "per_label_counts": per_label_counts,
         "roots_only": roots_only, "multi_drift": multi_drift,
         "batch_cost": batch_cost, "decomposition_tuning": decomposition_tuning, "decomposition": decomposition,
         "vectorized": vectorized}


def main():
    ap = argparse.ArgumentParser(prog="python -m experiments.launch",
                                 description="Runs of one experiment of the article, written to runs/<folder>.")
    ap.add_argument("experiment", choices=list(STEPS))
    ap.add_argument("--workers", type=int, default=4, help="parallel runs (timing, cost, scaling and the MOA ensembles always run one at a time)")
    a = ap.parse_args()
    STEPS[a.experiment](a)


if __name__ == "__main__":
    main()
