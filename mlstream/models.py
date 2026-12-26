from __future__ import annotations

import copy
import re
from pathlib import Path

import numpy as np
from river import ensemble, forest, tree

ROOT = Path(__file__).resolve().parents[1]
BR_BUDGET_MB = 1500.0


def _p_true(proba: dict) -> float:
    return float(proba.get(True, proba.get(1, 0.0)))


class BinaryRelevance:
    def __init__(self, base, n_labels: int):
        self.models = [copy.deepcopy(base) for _ in range(n_labels)]

    def predict_proba(self, x):
        return np.array([_p_true(m.predict_proba_one(x)) for m in self.models])

    def learn(self, x, y):
        for m, yj in zip(self.models, y):
            m.learn_one(x, bool(yj))


class MLHATWrapper:
    def __init__(self, n_labels, seed=0, **hp):
        import random
        import sys

        src = ROOT / "external" / "mlhat" / "src"
        if str(src) not in sys.path:
            sys.path.insert(0, str(src))
        random.seed(seed)
        from multioutput.mlhat import MLHAT

        self.n = n_labels
        self.model = MLHAT(**hp)

    def predict_proba(self, x):
        try:
            p = self.model.predict_proba_one(x)
            out = []
            for j in range(self.n):
                pj = p.get(j, {})
                out.append(float(pj.get(True, 0.0)) if isinstance(pj, dict) else float(pj))
            return np.array(out)
        except Exception:
            y = self.model.predict_one(x)
            return np.array([float(bool(y.get(j, False))) for j in range(self.n)])

    def learn(self, x, y):
        self.model.learn_one(x, {j: bool(v) for j, v in enumerate(y)})


class OnlineLR:
    def __init__(self, n_labels, n_features, lr=0.5, g0=1e-2):
        self.L, self.d = n_labels, n_features
        self.lr = lr
        self.W = np.zeros((n_features, n_labels))
        self.b = np.zeros(n_labels)
        self.G = np.full((n_features, n_labels), g0)
        self.Gb = np.full(n_labels, g0)
        self._last = (None, None)

    @staticmethod
    def _vec(x):
        return np.fromiter(x.values(), dtype=float, count=len(x))

    def predict_proba(self, x):
        v = self._vec(x)
        p = 1 / (1 + np.exp(-(v @ self.W + self.b)))
        self._last = (x, p)
        return p

    def learn(self, x, y):
        v = self._vec(x)
        p = self._last[1] if self._last[0] is x else 1 / (1 + np.exp(-(v @ self.W + self.b)))
        self._update(v, y, p)

    def learn_vec(self, v, y):
        self._update(v, y, 1 / (1 + np.exp(-(v @ self.W + self.b))))

    def _update(self, v, y, p, mask=None):
        g = p - np.asarray(y, dtype=float)
        if mask is not None:
            g = np.where(mask, g, 0.0)
        nz = np.flatnonzero(v)
        gw = np.outer(v[nz], g)
        self.G[nz] += gw ** 2
        self.W[nz] -= self.lr * gw / np.sqrt(self.G[nz])
        self.Gb += g ** 2
        self.b -= self.lr * g / np.sqrt(self.Gb)


def _tree_cap(n_labels, n_trees_per_label, budget=BR_BUDGET_MB):
    return max(1.0, min(100.0, budget / (n_labels * n_trees_per_label)))


MUST_KEYS = {"lr": ("lr", float), "g": ("grace_period", int), "d": ("delta", float), "t": ("tau", float),
             "s": ("n_steps", int), "l": ("lam", float), "b": ("n_bins", int), "D": ("max_depth", int),
             "w": ("warmup", int), "K": ("sketch_k", int), "mf": ("max_feats", int)}


def _must(name, n_labels, n_features, seed, n_models):
    from .mo_tree import BRStreamingGBDT, StreamingGBDTMO

    br = name.startswith("BR-sGBDT")
    brv = name.startswith("BRV-sGBDT")
    kw = {"n_steps": n_models * 2, "lr": 0.3}
    for tok in name[len("BRV-sGBDT" if brv else "BR-sGBDT" if br else "sGBDT-MO"):].split("-")[1:]:
        if tok == "Anone":
            continue
        elif tok == "NBinit":
            kw["init"] = "nb"
        elif tok == "STinit":
            kw["init"] = "stack"
        elif tok == "NBplatt":
            kw["init_platt"] = True
        elif tok == "Bag":
            kw["combine"] = "bag"
        elif tok == "Par":
            kw["combine"] = "par"
        elif re.fullmatch(r"Kmem\d+", tok):
            kw["sketch_mem_mb"] = float(tok[4:])
        else:
            k = re.match(r"[A-Za-z]+", tok).group(0)
            arg, conv = MUST_KEYS[k]
            kw[arg] = conv(tok[len(k):])
    if brv:
        from .br_vec import BRVecGBDT
        return BRVecGBDT(n_labels, n_features, seed=seed, **kw)
    if br:
        return BRStreamingGBDT(n_labels, n_features, seed=seed, **kw)
    return StreamingGBDTMO(n_labels, n_features, seed=seed, **kw)


def build(name: str, n_labels: int, n_features: int, seed: int = 0, n_models: int = 10, budget: float = BR_BUDGET_MB):
    if name.endswith("-nocap"):
        return build(name[:-6], n_labels, n_features, seed, n_models, budget=float("inf"))
    if name.startswith(("sGBDT-MO", "BR-sGBDT", "BRV-sGBDT")):
        return _must(name, n_labels, n_features, seed, n_models)
    if name == "BR-LR":
        return OnlineLR(n_labels, n_features)
    cap = _tree_cap(n_labels, n_models, budget)
    if name.startswith("BR-ARF-"):
        kw = {"n_models": n_models, "seed": seed, "max_size": cap, "memory_estimate_period": 1000}
        for t in name.split("-")[2:]:
            if t[0] == "l":
                kw["lambda_value"] = int(t[1:])
            elif t[0] == "g":
                kw["grace_period"] = int(t[1:])
            elif t[0] == "f":
                kw["max_features"] = "sqrt" if t == "fs" else float(t[1:])
        return BinaryRelevance(forest.ARFClassifier(**kw), n_labels)
    if name == "BR-ARF":
        return BinaryRelevance(forest.ARFClassifier(n_models=n_models, seed=seed, max_size=cap,
                                                    memory_estimate_period=1000), n_labels)
    if name.startswith("BR-SRP"):
        kw, g = {"lam": 6, "subspace_size": 0.6}, 50
        for t in name.split("-")[2:]:
            if t[0] == "l":
                kw["lam"] = int(t[1:])
            elif t[0] == "s":
                kw["subspace_size"] = "sqrt" if t == "ss" else float(t[1:])
            elif t[0] == "g":
                g = int(t[1:])
        base = tree.HoeffdingTreeClassifier(grace_period=g, delta=0.01, max_size=cap, memory_estimate_period=1000)
        return BinaryRelevance(ensemble.SRPClassifier(model=base, n_models=n_models, seed=seed, **kw), n_labels)
    if name.startswith("BR-LevBag"):
        kw, g = {"w": 6.0, "adwin_delta": 0.002}, 200
        for t in name.split("-")[2:]:
            if t[0] == "w":
                kw["w"] = float(t[1:])
            elif t[0] == "d":
                kw["adwin_delta"] = float(t[1:])
            elif t[0] == "g":
                g = int(t[1:])
        base = tree.HoeffdingTreeClassifier(grace_period=g, max_size=cap, memory_estimate_period=1000)
        return BinaryRelevance(ensemble.LeveragingBaggingClassifier(base, n_models=n_models, seed=seed, **kw),
                               n_labels)
    if name.startswith("MLHAT"):
        hp = {}
        for t in name.split("-")[1:]:
            if t[0] == "g":
                hp["grace_period"] = int(t[1:])
            elif t[0] == "c":
                hp["cardinality_th"] = int(t[1:])
            elif t[0] == "e":
                hp["entropy_th"] = float(t[1:])
            elif t[0] == "d":
                hp["delta"] = 1.6587784772850855e-7 if t == "d7" else 10 ** -int(t[1:])
            elif t[0] == "t":
                hp["tau"] = float(t[1:])
        return MLHATWrapper(n_labels, seed=seed, **hp)
    raise ValueError(name)
