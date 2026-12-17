from __future__ import annotations

import time
from collections import Counter, deque

import numpy as np


def _label_f1(Y, P):
    Y, P = Y.astype(bool), P.astype(bool)
    tp = (Y & P).sum(0)
    den = 2 * tp + (~Y & P).sum(0) + (Y & ~P).sum(0)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)


def _model_mb(model):
    import pickle

    class _Count:
        n = 0

        def write(self, b):
            self.n += len(b)
            return len(b)

    try:
        c = _Count()
        pickle.dump(model, c, protocol=pickle.HIGHEST_PROTOCOL)
        return c.n / 2 ** 20
    except Exception:
        return float("nan")


def ranking(Y, S):
    from sklearn.metrics import label_ranking_average_precision_score, label_ranking_loss

    Y = Y.astype(bool)
    keep = Y.any(1) & (~Y).any(1)
    Y, S = Y[keep], S[keep]
    if len(Y) == 0:
        return {"ranking_loss": float("nan"), "one_error": float("nan"), "avg_precision": float("nan")}
    return {"ranking_loss": float(label_ranking_loss(Y, S)),
            "one_error": float(np.mean(~Y[np.arange(len(Y)), S.argmax(1)])),
            "avg_precision": float(label_ranking_average_precision_score(Y, S))}


def _fading(Y, P, alpha=0.999):
    Y, P = Y.astype(bool), P.astype(bool)
    tp = (Y & P).sum(1).astype(float)
    fp = (~Y & P).sum(1).astype(float)
    fn = (Y & ~P).sum(1).astype(float)
    wrong = (Y != P).mean(1)
    f_tp = f_fp = f_fn = f_w = f_n = 0.0
    f1s, hls = np.empty(len(Y)), np.empty(len(Y))
    for t in range(len(Y)):
        f_tp = alpha * f_tp + tp[t]
        f_fp = alpha * f_fp + fp[t]
        f_fn = alpha * f_fn + fn[t]
        f_w = alpha * f_w + wrong[t]
        f_n = alpha * f_n + 1.0
        den = 2 * f_tp + f_fp + f_fn
        f1s[t] = 2 * f_tp / den if den else 1.0
        hls[t] = f_w / f_n
    return {"fading_micro_f1": float(f1s.mean()), "fading_hamming": float(hls.mean())}


def metrics(Y, P):
    Y, P = Y.astype(bool), P.astype(bool)
    tp = (Y & P).sum(0)
    fp = (~Y & P).sum(0)
    fn = (Y & ~P).sum(0)
    den = 2 * tp + fp + fn
    lab_f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), 1.0)
    inter = (Y & P).sum(1)
    size = Y.sum(1) + P.sum(1)
    ex_f1 = np.where(size > 0, 2 * inter / np.maximum(size, 1), 1.0)
    union = (Y | P).sum(1)
    ex_acc = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    mden = 2 * tp.sum() + fp.sum() + fn.sum()
    return {
        "hamming_loss": float((Y != P).mean()),
        "subset_acc": float((Y == P).all(1).mean()),
        "example_f1": float(ex_f1.mean()),
        "example_acc": float(ex_acc.mean()),
        "micro_f1": float(2 * tp.sum() / mden) if mden else 1.0,
        "macro_f1": float(lab_f1.mean()),
    }


def trivial_baselines(Y, window: int = 1000):
    n, L = Y.shape
    c = np.vstack([np.zeros((1, L)), np.cumsum(Y, 0)])
    lo = np.maximum(0, np.arange(n) - window)
    cnt = np.maximum(np.arange(n) - lo, 1)[:, None]
    F = (c[np.arange(n)] - c[lo]) / cnt
    F[0] = 0.0
    card = F.sum(1)
    k = np.rint(card).astype(int)
    order = np.argsort(-F, axis=1, kind="stable")
    top = np.zeros((n, L), dtype=np.int8)
    for i in range(n):
        top[i, order[i, :k[i]]] = 1
    ls = np.zeros((n, L), dtype=np.int8)
    counts, buf = Counter(), deque()
    for i in range(n):
        if counts:
            best = max(counts.items(), key=lambda kv: kv[1])[0]
            ls[i] = np.frombuffer(best, dtype=np.int8)
        key = Y[i].astype(np.int8).tobytes()
        counts[key] += 1
        buf.append(key)
        if len(buf) > window:
            old = buf.popleft()
            counts[old] -= 1
            if not counts[old]:
                del counts[old]
    return {"all": (np.ones((n, L), dtype=np.int8), None),
            "none": (np.zeros((n, L), dtype=np.int8), None),
            "top_k": (top, None),
            "top_labelset": (ls, None),
            "prior": ((F >= 0.5).astype(np.int8), F.astype(np.float32))}


def _summary(Y, S, P, window):
    n = len(Y)
    curve, label_f1 = [], []
    for a in range(0, n, window):
        b = min(n, a + window)
        curve.append({"end": b, **metrics(Y[a:b], P[a:b])})
        label_f1.append([round(float(v), 4) for v in _label_f1(Y[a:b], P[a:b])])
    return {**metrics(Y, P), **ranking(Y, S), **_fading(Y, P)}, curve, label_f1


def from_scores(Y, S, window: int = 500, threshold: float = 0.5):
    S = np.asarray(S, dtype=np.float32)
    P = (S >= threshold).astype(np.int8)
    overall, curve, label_f1 = _summary(Y, S, P, window)
    return {"overall": overall, "curve": curve, "label_f1": label_f1}


class MemoryBudgetExceeded(RuntimeError):
    pass


class TimeBudgetExceeded(RuntimeError):
    pass


class WallBackstopExceeded(RuntimeError):
    pass


def footprint_mb():
    import sys

    if sys.platform == "darwin":
        try:
            import ctypes
            import os

            buf = (ctypes.c_uint64 * 64)()
            lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(buf)) == 0:
                return buf[2 + 28] / 2 ** 20
        except OSError:
            pass
    return rss_mb()


def rss_mb():
    import resource
    import sys

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10


def prequential(model, X, Y, window: int = 500, threshold: float = 0.5, memory_limit_mb: float | None = None,
                time_limit_s: float | None = None, wall_limit_s: float | None = None):
    n, L = Y.shape
    P = np.zeros_like(Y, dtype=np.int8)
    S = np.zeros(Y.shape, dtype=np.float32)
    t0 = time.perf_counter()
    c0 = time.process_time()
    rss0 = rss_mb()
    for i in range(n):
        x = dict(enumerate(X[i].tolist()))
        s = model.predict_proba(x)
        S[i] = s
        P[i] = s >= threshold
        model.learn(x, Y[i])
        if memory_limit_mb and i % 100 == 0 and footprint_mb() > memory_limit_mb:
            raise MemoryBudgetExceeded(f"peak memory above {memory_limit_mb:.0f} MB at instance {i}")
        if time_limit_s and i % 100 == 0 and time.process_time() - c0 > time_limit_s:
            raise TimeBudgetExceeded(f"above {time_limit_s / 3600:.0f} h of CPU at instance {i} of {n}")
        if wall_limit_s and i % 100 == 0 and time.perf_counter() - t0 > wall_limit_s:
            raise WallBackstopExceeded(f"above {wall_limit_s / 3600:.0f} h of wall clock with "
                                       f"{(time.process_time() - c0) / 3600:.1f} h of CPU at instance {i} of {n}")
    elapsed = time.perf_counter() - t0
    cpu = time.process_time() - c0
    footprint = footprint_mb()
    overall, curve, label_f1 = _summary(Y, S, P, window)
    res = {"overall": overall, "curve": curve, "label_f1": label_f1, "time_s": elapsed, "cpu_time_s": cpu,
           "model_mb": _model_mb(model), "peak_rss_mb": rss_mb(), "peak_footprint_mb": footprint,
           "rss_start_mb": rss0}
    return res, S
