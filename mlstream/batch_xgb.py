from __future__ import annotations

import re
import time

import numpy as np

from . import evaluate

NAME = re.compile(r"XGB-w(\d+)-r(\d+)-n(\d+)-D(\d+)-lr([0-9.]+)")


def parse(name: str) -> dict:
    m = NAME.fullmatch(name)
    if not m:
        raise ValueError(f"bad XGB name: {name}")
    return {"W": int(m.group(1)), "R": int(m.group(2)), "n_estimators": int(m.group(3)),
            "max_depth": int(m.group(4)), "lr": float(m.group(5))}


def _fit(Xw, Yw, n_estimators, max_depth, lr):
    import xgboost as xgb
    params = {"tree_method": "hist", "multi_strategy": "multi_output_tree", "objective": "binary:logistic",
              "max_depth": max_depth, "eta": lr, "nthread": 1}
    return xgb.train(params, xgb.DMatrix(Xw, label=Yw, nthread=1), num_boost_round=n_estimators)


def run(X, Y, W, R, n_estimators, max_depth, lr, memory_limit_mb=None, time_limit_s=None, wall_limit_s=None):
    import xgboost as xgb
    n, L = Y.shape
    S = np.zeros((n, L), dtype=np.float32)
    t0, c0 = time.perf_counter(), time.process_time()

    def check(i):
        if memory_limit_mb and evaluate.footprint_mb() > memory_limit_mb:
            raise evaluate.MemoryBudgetExceeded(f"peak memory above {memory_limit_mb:.0f} MB at instance {i}")
        if time_limit_s and time.process_time() - c0 > time_limit_s:
            raise evaluate.TimeBudgetExceeded(f"above {time_limit_s / 3600:.0f} h of CPU at instance {i} of {n}")
        if wall_limit_s and time.perf_counter() - t0 > wall_limit_s:
            raise evaluate.WallBackstopExceeded(f"above {wall_limit_s / 3600:.0f} h of wall clock with "
                                                f"{(time.process_time() - c0) / 3600:.1f} h of CPU at instance {i} of {n}")

    first = min(R, n)
    csum = np.zeros(L)
    for i in range(first):
        S[i] = csum / i if i else 0.0
        csum += Y[i]
        if i % 100 == 0:
            check(i)
    n_fit = 0
    for t in range(first, n, R):
        a = max(0, t - W)
        model = _fit(np.asarray(X[a:t], dtype=np.float32), np.asarray(Y[a:t], dtype=np.float32), n_estimators,
                     max_depth, lr)
        n_fit += 1
        b = min(n, t + R)
        P = model.predict(xgb.DMatrix(np.asarray(X[t:b], dtype=np.float32), nthread=1))
        S[t:b] = np.asarray(P, dtype=np.float32).reshape(b - t, L)
        check(b)
    return S, {"n_fits": n_fit}
