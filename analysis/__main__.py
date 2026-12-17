from __future__ import annotations

import argparse
from pathlib import Path

from . import common as K

PARTS = ["main", "earlier", "sgbt", "ablation", "cost", "drift", "sensitivity", "tuning", "datasets", "validation"]


def main():
    ap = argparse.ArgumentParser(prog="python -m analysis",
                                 description="Tables, figures and numbers of the article from the run records.")
    ap.add_argument("--runs", default=str(K.RUNS), help="folder with one subfolder per round (default: records/runs)")
    ap.add_argument("--out", default=str(K.OUT), help="output folder (default: outputs)")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=PARTS)
    a = ap.parse_args()
    K.set_runs(a.runs)
    K.OUT = Path(a.out).resolve()
    num = K.Numbers()
    from . import ranks
    d = all31 = order = None
    if {"main", "sgbt", "cost", "drift"} & set(a.only):
        d, all31, order = ranks.run(num)
    if "earlier" in a.only:
        ranks.earlier_round(num)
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
    if "validation" in a.only:
        from . import validation
        validation.run(num)
    num.write()


if __name__ == "__main__":
    main()
