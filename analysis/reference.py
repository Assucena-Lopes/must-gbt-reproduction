from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from experiments import config as C

REF = C.RECORDS / "runs" / "sgbt_reference"


def compare(mine: Path, theirs: Path):
    s, m, seeds = C.SGBT_REFERENCE
    out = []
    for seed in seeds:
        a, b = (p / "scores" / f"{s}__{m}__s{seed}.npz" for p in (mine, theirs))
        if not (a.exists() and b.exists()):
            continue
        A, B = np.load(a)["S"], np.load(b)["S"]
        out.append((seed, A.size, int((A != B).sum()), float(np.abs(A.astype(float) - B).max()),
                    int(((A >= 0.5) != (B >= 0.5)).sum())))
    return out


def lines(mine: Path):
    res = []
    for tag in ("server", "server_repeat"):
        for seed, n, diff, top, dec in compare(mine, REF / tag):
            res.append(f"{tag}, seed {seed}: {diff} of {n:,} scores differ (largest difference {top:.3g}), "
                       f"{dec} of {n:,} decisions at 0.5 differ")
    return res


def main():
    ap = argparse.ArgumentParser(prog="python -m analysis.reference",
                                 description="Compares the BR-SGBT reference run on genbase with the runs of the server.")
    ap.add_argument("--runs", default=str(REF / "mac"), help="folder of the run to compare (default: the record of "
                                                             "the evaluation machine)")
    a = ap.parse_args()
    for line in lines(Path(a.runs).resolve()):
        print(line)


if __name__ == "__main__":
    main()
