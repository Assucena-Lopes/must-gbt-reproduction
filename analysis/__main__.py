from __future__ import annotations

import argparse
from pathlib import Path

from . import common as K

PARTS = ["main", "earlier", "sgbt", "ablation", "cost", "drift", "sensitivity", "tuning", "datasets", "validation",
         "rules", "batch"]


def main():
    ap = argparse.ArgumentParser(prog="python -m analysis",
                                 description="Tables, figures and numbers of the article from the run records.")
    ap.add_argument("--runs", default=str(K.RUNS), help="folder with one subfolder per round (default: records/runs)")
    ap.add_argument("--out", default=str(K.OUT), help="output folder (default: outputs)")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    ap.add_argument("--workers", type=int, default=4, help="processes for the decision rules (default: 4)")
    a = ap.parse_args()
    K.set_runs(a.runs)
    K.OUT = Path(a.out).resolve()
    num = K.Numbers()
    from . import ranks
    d = all31 = order = None
    if {"main", "sgbt", "cost", "drift", "earlier", "rules", "batch"} & set(a.only):
        d, all31, order = ranks.run(num)
    if "earlier" in a.only:
        ranks.earlier_round(num, d)
    if {"rules", "batch"} & set(a.only):
        from . import rules
        dr = rules.collect(a.workers)
        complete = rules.run(num, dr, order)
        if "batch" in a.only:
            rules.batch_run(num, dr, order, complete)
    if "sgbt" in a.only:
        from . import sgbt
        sgbt.run(num, d, order)
    if "ablation" in a.only:
        from . import ablation
        ablation.run(num)
    if "cost" in a.only:
        from . import cost
        cost.run(num, all31)
    if "drift" in a.only:
        from . import drift
        drift.run(num, order)
    if "sensitivity" in a.only:
        from . import sensitivity
        sensitivity.run(num)
    if "tuning" in a.only:
        from . import tuning
        tuning.run(num)
    if "datasets" in a.only:
        from . import tuning
        tuning.datasets(num)
        tuning.prefix(num)
        tuning.zero_edges(num)
    if "validation" in a.only:
        from . import validation
        validation.run(num)
    num.write()


if __name__ == "__main__":
    main()
