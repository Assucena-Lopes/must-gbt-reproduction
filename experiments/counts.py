from __future__ import annotations

import json

import numpy as np

from experiments import config as C
from mlstream import evaluate, models
from mlstream import mo_tree as mt
from mlstream.streams import load_stream

COUNTS = {"nodes": 0, "hist_cells": 0, "split_cells": 0}
SAVED = ["rerun", "frozen", "sketch_budget", "evaluation", "ablation"]


def instrument():
    route0, learn0, split0 = mt.MOGradTree._route, mt.MOGradTree.learn, mt.MOGradTree._try_split

    def route(self, xb):
        node, depth = self.root, 1
        while isinstance(node, mt._Split):
            node = node.left if xb[node.f] <= node.b else node.right
            depth += 1
        COUNTS["nodes"] += depth
        return route0(self, xb)

    def learn(self, xb, g, h, binned=True, k=1):
        if binned:
            leaf = route0(self, xb)[0]
            if leaf.hg is not None:
                COUNTS["hist_cells"] += len(self.feats) * (leaf.hg.shape[2] + leaf.hh.shape[2])
        return learn0(self, xb, g, h, binned, k)

    def try_split(self, leaf, parent, side):
        COUNTS["split_cells"] += leaf.hg.size + leaf.hh.size
        return split0(self, leaf, parent, side)

    mt.MOGradTree._route, mt.MOGradTree.learn, mt.MOGradTree._try_split = route, learn, try_split


def saved(stream, model, seed):
    for folder in SAVED:
        f = C.RECORDS / "runs" / folder / f"{stream}__{model}__s{seed}.json"
        if f.exists():
            return f
    raise FileNotFoundError(f"no saved run of {model} on {stream}, seed {seed}")


def run(pair):
    instrument()
    out = C.RUNS / "per_label_counts"
    out.mkdir(parents=True, exist_ok=True)
    for s, seed in C.SHARE_COST_STREAMS:
        X, Y, _ = load_stream(s, seed)
        window = 500 if len(X) >= 10000 else 100
        for m in pair:
            f = out / f"{s}__{m}__s{seed}.json"
            if f.exists():
                continue
            for k in COUNTS:
                COUNTS[k] = 0
            model = models.build(m, Y.shape[1], X.shape[1], seed=seed)
            _, S = evaluate.prequential(model, X, Y, window=window, memory_limit_mb=C.MEMORY_LIMIT_MB)
            ref = saved(s, m, seed)
            same = np.array_equal(S.astype(np.float16), np.load(ref.parent / "scores" / (ref.stem + ".npz"))["S"])
            n = len(X)
            f.write_text(json.dumps({"stream": s, "model": m, "seed": seed, "n": n, "L": int(Y.shape[1]),
                                     **{k: v / n for k, v in COUNTS.items()}, "scores_equal_record": bool(same)}))
            print(f.name, flush=True)
