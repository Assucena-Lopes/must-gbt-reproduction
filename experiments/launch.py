from __future__ import annotations

import argparse
import json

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


def scaling(a):
    out = C.RUNS / "scaling"
    dnf = {}
    for s in C.SCALE_STREAMS:
        for fam in C.SELECTED:
            m = C.SELECTED[fam]["dense"]
            f = out_path(out, s, m, 1)
            if fam in dnf and not f.exists():
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text(json.dumps({"stream": s, "model": m, "seed": 1, "status": dnf[fam][1], "inferred": True,
                                         "detail": f"DNF inferred from {dnf[fam][0]} (monotone in L)"}))
                continue
            isolated([(s, m, 1)], "scaling")
            r = json.loads(f.read_text())
            if r.get("status") and fam not in dnf:
                dnf[fam] = (s, r["status"])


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
    streams = C.DENSE_TUNE + C.SPARSE_TUNE
    jobs = [(s, C.MOA_BR[fam][reg], seed) for reg in ("dense", "sparse") for s in C.TUNE[reg] for fam in C.MOA_BR
            for seed in C.TUNE_SEEDS]
    run_jobs(jobs, C.RUNS / "moa_tuning", min(a.workers, 2), C.MAX_HOURS)


def moa_cost(a):
    for rep in C.COST_REPS:
        for s, seed in C.COST_STREAMS:
            if rep > 1 and s == "mediamill":
                continue
            isolated([(s, C.MOA_BR[fam][C.regime(s)], seed) for fam in C.MOA_BR], f"moa_cost_r{rep}")


def per_label_server(a):
    jobs = [(s, C.ABLATION_DENSE["-shared"], seed) for seed in (1, 2, 3, 4) for s in C.PART]
    run_jobs(jobs, C.RUNS / "per_label_server", a.workers, C.SERVER_MAX_HOURS, memory_mb=C.SERVER_MEMORY_MB)


def cap(a):
    jobs = [(s, C.SELECTED[fam]["dense"] + "-nocap", seed) for s, seed in C.CAP_RUNS
            for fam in ("BR-ARF", "BR-SRP", "BR-LevBag")]
    run_jobs(jobs, C.RUNS / "cap", min(a.workers, 3), C.MAX_HOURS)


def sgbt_reference(a):
    s, m, seeds = C.SGBT_REFERENCE
    run_jobs([(s, m, seed) for seed in seeds], C.RUNS / "sgbt_reference", 1, C.MAX_HOURS)


STEPS = {"tuning": tuning, "evaluation": evaluation, "earlier": earlier, "sgbt": sgbt, "ablation": ablation,
         "timing": timing, "cost": cost, "scaling": scaling, "sensitivity": sensitivity, "validation": validation,
         "batch_tuning": batch_tuning, "batch": batch, "moa_tuning": moa_tuning, "moa_cost": moa_cost,
         "per_label_server": per_label_server, "cap": cap, "sgbt_reference": sgbt_reference}


def main():
    ap = argparse.ArgumentParser(prog="python -m experiments.launch",
                                 description="Runs of one experiment of the article, written to runs/<folder>.")
    ap.add_argument("experiment", choices=list(STEPS))
    ap.add_argument("--workers", type=int, default=4, help="parallel runs (timing, cost, scaling and the MOA ensembles always run one at a time)")
    a = ap.parse_args()
    STEPS[a.experiment](a)


if __name__ == "__main__":
    main()
