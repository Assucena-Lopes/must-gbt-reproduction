from __future__ import annotations

import math

import numpy as np


class Binner:
    def __init__(self, n_bins=32, warmup=200):
        self.n_bins, self.warmup = n_bins, warmup
        self.buf = []
        self.edges = None

    @property
    def ready(self):
        return self.edges is not None

    def observe(self, x: np.ndarray):
        if self.ready:
            return
        self.buf.append(x)
        if len(self.buf) >= self.warmup:
            A = np.asarray(self.buf)
            qs = np.linspace(0, 1, self.n_bins + 1)[1:-1]
            self.edges = [np.unique(np.quantile(A[:, f], qs)) for f in range(A.shape[1])]
            self.E = edge_matrix(self.edges, self.n_bins)
            self.buf = None

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (x[:, None] >= self.E).sum(1).astype(np.int32)


def edge_matrix(edges, n_bins):
    E = np.full((len(edges), n_bins - 1), np.inf)
    for f, e in enumerate(edges):
        E[f, :len(e)] = e
    return E


class _Leaf:
    __slots__ = ("G", "H", "n", "n_last", "hg", "hh", "depth")

    def __init__(self, L, n_feat, n_bins, depth, G=None, H=None, hdim_g=None, hdim_h=None, can_split=True):
        self.G = np.zeros(L) if G is None else G.copy()
        self.H = np.zeros(L) if H is None else H.copy()
        self.n = 0
        self.n_last = 0
        self.hg = np.zeros((n_feat, n_bins, hdim_g or L)) if can_split else None
        self.hh = np.zeros((n_feat, n_bins, hdim_h or L)) if can_split else None
        self.depth = depth


class _Split:
    __slots__ = ("f", "b", "left", "right")

    def __init__(self, f, b, left, right):
        self.f, self.b, self.left, self.right = f, b, left, right


class MOGradTree:
    def __init__(self, n_labels, feats, n_bins, lam=1.0, grace_period=25, delta=0.05, tau=0.05, max_depth=6,
                 min_child_hess=1.0, proj=None):
        self.proj = proj
        self.L, self.feats, self.n_bins = n_labels, np.asarray(feats), n_bins
        self.lam, self.grace, self.delta, self.tau = lam, grace_period, delta, tau
        self.max_depth, self.min_child_hess = max_depth, min_child_hess
        self.hist_bytes = 0
        self.root = self._new_leaf(0)

    def _hdims(self):
        return (None, None) if self.proj is None else (self.proj.shape[0], 1)

    def _new_leaf(self, depth, G=None, H=None):
        leaf = _Leaf(self.L, len(self.feats), self.n_bins, depth, G, H, *self._hdims(),
                     can_split=depth < self.max_depth)
        if leaf.hg is not None:
            self.hist_bytes += leaf.hg.nbytes + leaf.hh.nbytes
        return leaf

    def to_sketch(self, proj):
        self.proj = proj
        self.hist_bytes = 0
        for leaf in self.leaves():
            if leaf.hg is not None:
                leaf.hg = leaf.hg @ proj.T
                leaf.hh = leaf.hh.sum(-1, keepdims=True)
                self.hist_bytes += leaf.hg.nbytes + leaf.hh.nbytes

    def _route(self, xb):
        node, parent, side = self.root, None, None
        while isinstance(node, _Split):
            parent = node
            if xb[node.f] <= node.b:
                node, side = node.left, "left"
            else:
                node, side = node.right, "right"
        return node, parent, side

    def leaves(self):
        stack = [self.root]
        while stack:
            node = stack.pop()
            if isinstance(node, _Split):
                stack.extend((node.left, node.right))
            else:
                yield node

    def predict(self, xb):
        leaf, _, _ = self._route(xb)
        return -leaf.G / (leaf.H + self.lam)

    def learn(self, xb, g, h, binned=True, k=1):
        leaf, parent, side = self._route(xb)
        leaf.G += k * g
        leaf.H += k * h
        leaf.n += k
        if not binned or leaf.hg is None:
            return
        fb = xb[self.feats]
        idx = np.arange(len(self.feats))
        if self.proj is None:
            leaf.hg[idx, fb] += k * g
            leaf.hh[idx, fb] += k * h
        else:
            leaf.hg[idx, fb] += k * (self.proj @ g)
            leaf.hh[idx, fb] += k * h.sum()
        if leaf.depth < self.max_depth and leaf.n - leaf.n_last >= self.grace:
            leaf.n_last = leaf.n
            self._try_split(leaf, parent, side)

    def _try_split(self, leaf, parent, side):
        lam = self.lam
        GL = np.cumsum(leaf.hg, axis=1)[:, :-1, :]
        HL = np.cumsum(leaf.hh, axis=1)[:, :-1, :]
        Gt, Ht = leaf.hg.sum(1, keepdims=True), leaf.hh.sum(1, keepdims=True)
        GR, HR = Gt - GL, Ht - HL
        parent_score = (Gt ** 2 / (Ht + lam)).sum(-1)
        gain = 0.5 * ((GL ** 2 / (HL + lam)).sum(-1) + (GR ** 2 / (HR + lam)).sum(-1) - parent_score)
        ok = (HL.sum(-1) >= self.min_child_hess) & (HR.sum(-1) >= self.min_child_hess)
        gain = np.where(ok, gain, -np.inf)
        best_per_feat = gain.max(1)
        order = np.argsort(best_per_feat)[::-1]
        f1 = order[0]
        g1 = best_per_feat[f1]
        if not np.isfinite(g1) or g1 <= 0:
            return
        g2 = best_per_feat[order[1]] if len(order) > 1 else 0.0
        g2 = max(g2, 0.0) if np.isfinite(g2) else 0.0
        eps = math.sqrt(math.log(1.0 / self.delta) / (2.0 * leaf.n))
        if g2 / g1 < 1.0 - eps or eps < self.tau:
            b = int(np.argmax(gain[f1]))
            if self.proj is None:
                left = self._new_leaf(leaf.depth + 1, GL[f1, b], HL[f1, b])
                right = self._new_leaf(leaf.depth + 1, GR[f1, b], HR[f1, b])
            else:
                share = float(HL[f1, b, 0] / max(Ht[f1, 0, 0], 1e-12))
                left = self._new_leaf(leaf.depth + 1, leaf.G * share, leaf.H * share)
                right = self._new_leaf(leaf.depth + 1, leaf.G * (1 - share), leaf.H * (1 - share))
            node = _Split(int(self.feats[f1]), b, left, right)
            self.hist_bytes -= leaf.hg.nbytes + leaf.hh.nbytes
            if parent is None:
                self.root = node
            else:
                setattr(parent, side, node)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


class NaiveBayesStats:
    __slots__ = ("W", "S", "Q")

    def __init__(self, L, d):
        self.W = np.zeros((L, 2))
        self.S = np.zeros((L, 2, d))
        self.Q = np.zeros((L, 2, d))

    def proba(self, v):
        W = self.W
        n = W.sum(1)
        mu = self.S / np.maximum(W[:, :, None], 1e-12)
        var = self.Q / np.maximum(W[:, :, None], 1e-12) - mu ** 2
        var = np.maximum(var, 1e-3) + 1e-9
        ll = -0.5 * (np.log(2 * np.pi * var) + (v[None, None, :] - mu) ** 2 / var).sum(-1)
        ll += np.log((W + 1.0) / (n[:, None] + 2.0))
        ll -= ll.max(1, keepdims=True)
        e = np.exp(ll)
        p1 = e[:, 1] / e.sum(1)
        ok = (W[:, 0] > 1) & (W[:, 1] > 1)
        return p1, ok

    def update(self, v, y, k):
        c = (y >= 0.5).astype(int)
        idx = np.arange(len(y))
        self.W[idx, c] += k
        self.S[idx, c] += k[:, None] * v[None, :]
        self.Q[idx, c] += k[:, None] * (v ** 2)[None, :]


class StreamingGBDTMO:
    def __init__(self, n_labels, n_features, n_steps=20, lr=0.3, feat_pct=0.75, lam=1.0, n_bins=32, warmup=200,
                 grace_period=25, delta=0.05, tau=0.05, max_depth=6, prior_decay=0.999, init="prior",
                 init_clip=4.0, init_platt=False, sketch_k=0, max_feats=None, combine="boost", sketch_mem_mb=None,
                 seed=0):
        assert combine in ("boost", "bag", "par"), combine
        assert init in ("prior", "nb", "stack"), init
        self.L, self.d = n_labels, n_features
        self.combine = combine
        self.rng = np.random.default_rng(seed)
        self.binner = Binner(n_bins, warmup)
        self.lr = lr
        self.n_seen = 0
        k = max(1, int(round(n_features * feat_pct)))
        if max_feats:
            k = min(k, max_feats)
        self.feats = [np.sort(self.rng.choice(n_features, size=k, replace=False)) for _ in range(n_steps)]
        proj = None
        if sketch_k and n_labels >= 2 * sketch_k:
            proj = self.rng.normal(size=(sketch_k, n_labels)) / np.sqrt(sketch_k)
        self.tree_kw = dict(n_bins=n_bins, lam=lam, grace_period=grace_period, delta=delta, tau=tau,
                            max_depth=max_depth, proj=proj)
        self.sketch_mem_mb, self._P, self.sketch_switched_at, self.hist_mb_peak = sketch_mem_mb, None, None, 0.0
        if sketch_mem_mb is not None and proj is not None:
            self._P = proj
            self.tree_kw["proj"] = None
        self.trees = [MOGradTree(n_labels, f, **self.tree_kw) for f in self.feats]
        self.ps = np.zeros(n_labels)
        self.pw = np.zeros(n_labels)
        self.prior_decay = prior_decay
        self.init = init
        if init == "stack":
            from .models import OnlineLR
            self.linear = OnlineLR(n_labels, n_features)
            self.sa = np.full(n_labels, 0.5)
            self.sc = np.full(n_labels, 0.5)
            self.sb = np.zeros(n_labels)
        self.init_clip, self.init_platt = init_clip, init_platt
        self.pa = np.ones(n_labels)
        self.pb = np.zeros(n_labels)
        if init in ("nb", "stack"):
            self.nb = NaiveBayesStats(n_labels, n_features)

    def _vec(self, x):
        v = np.fromiter((x[j] for j in range(self.d)), dtype=float, count=self.d)
        if not self.binner.ready:
            return v, np.zeros(self.d, dtype=np.int32)
        return v, self.binner.transform(v)

    def _base(self):
        p = (self.ps + 1.0) / (self.pw + 2.0)
        return np.log(p / (1 - p))

    def _start(self, v):
        F = self._base()
        if self.init == "stack":
            z, ok = self._nb_logit(v)
            zl = v @ self.linear.W + self.linear.b
            F = self.sa * np.where(ok, z, 0.0) + self.sc * zl + self.sb
            return np.clip(F, -self.init_clip, self.init_clip)
        if self.init == "nb":
            z, ok = self._nb_logit(v)
            if self.init_platt:
                z = self.pa * z + self.pb
            F = np.where(ok, np.clip(z, -self.init_clip, self.init_clip), F)
        return F

    def _nb_logit(self, v):
        p, ok = self.nb.proba(v)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(np.log(p / (1 - p)), -8, 8), ok

    def raw(self, x):
        v, xb = self._vec(x)
        F = self._start(v)
        if self.combine == "bag":
            return F + np.mean([t.predict(xb) for t in self.trees], axis=0)
        if self.combine == "par":
            return F + self.lr * self._sum(xb)
        for t in self.trees:
            F = F + self.lr * t.predict(xb)
        return F

    def _sum(self, xb):
        R = 0.0
        for t in self.trees:
            R = R + t.predict(xb)
        return R

    def components(self, x):
        v, xb = self._vec(x)
        F0 = self._start(v)
        outs = [t.predict(xb) for t in self.trees]
        R = 0.0
        for o in outs:
            R = R + o
        if self.combine == "bag":
            z = F0 + np.mean(outs, axis=0)
        elif self.combine == "par":
            z = F0 + self.lr * R
        else:
            z = F0
            for o in outs:
                z = z + self.lr * o
        return F0, np.asarray(R, dtype=float), z

    def predict_proba(self, x):
        return _sigmoid(self.raw(x))

    def learn(self, x, y, mask=None):
        y = np.asarray(y, dtype=float)
        m = np.ones(self.L, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
        if not m.any():
            return
        v, xb = self._vec(x)
        binned = self.binner.ready
        self.binner.observe(v)
        self.ps = np.where(m, self.prior_decay * self.ps + y, self.ps)
        self.pw = np.where(m, self.prior_decay * self.pw + 1.0, self.pw)
        F = self._start(v)
        if self.init == "nb" and self.init_platt:
            z, ok = self._nb_logit(v)
            u = m & ok
            q = _sigmoid(self.pa * z + self.pb)
            self.pa = np.where(u, self.pa - 0.01 * (q - y) * z, self.pa)
            self.pb = np.where(u, self.pb - 0.01 * (q - y), self.pb)
        if self.init == "stack":
            z, ok = self._nb_logit(v)
            zn = np.where(ok, z, 0.0)
            zl = v @ self.linear.W + self.linear.b
            q = _sigmoid(np.clip(self.sa * zn + self.sc * zl + self.sb, -self.init_clip, self.init_clip))
            r = np.where(m, q - y, 0.0)
            self.sa -= 0.01 * r * zn
            self.sc -= 0.01 * r * zl
            self.sb -= 0.01 * r
            self.linear.learn_vec(v, y) if mask is None else self.linear._update(v, y, 1 / (1 + np.exp(-zl)), m)
        if self.init in ("nb", "stack"):
            self.nb.W *= self.prior_decay
            self.nb.S *= self.prior_decay
            self.nb.Q *= self.prior_decay
            self.nb.update(v, y, m.astype(float))
        bag_sum = 0.0
        for t in self.trees:
            out = t.predict(xb)
            p = _sigmoid(F)
            g = np.where(m, p - y, 0.0)
            h = np.where(m, np.maximum(p * (1 - p), 1e-6), 0.0)
            if self.combine == "bag":
                k = int(self.rng.poisson(1.0))
                if k:
                    t.learn(xb, g, h, binned=binned, k=k)
                bag_sum = bag_sum + out
                continue
            t.learn(xb, g, h, binned=binned)
            if self.combine == "boost":
                F = F + self.lr * out
        self.n_seen += 1
        mb = sum(t.hist_bytes for t in self.trees) / 2 ** 20
        self.hist_mb_peak = max(self.hist_mb_peak, mb)
        if self._P is not None and self.sketch_switched_at is None and mb > self.sketch_mem_mb:
            for t in self.trees:
                t.to_sketch(self._P)
            self.tree_kw["proj"] = self._P
            self.sketch_switched_at = self.n_seen


class BRStreamingGBDT:
    def __init__(self, n_labels, n_features, seed=0, **kw):
        self.L = n_labels
        self.models = [StreamingGBDTMO(1, n_features, seed=seed + 1000 * j, **kw) for j in range(n_labels)]

    def predict_proba(self, x):
        return np.array([m.predict_proba(x)[0] for m in self.models])

    def learn(self, x, y, mask=None):
        for j, m in enumerate(self.models):
            if mask is None or mask[j]:
                m.learn(x, y[j:j + 1])
