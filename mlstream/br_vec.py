from __future__ import annotations

import math

import numpy as np

from .mo_tree import Binner, NaiveBayesStats, _sigmoid


def _grow(a, need, factor=1.25):
    if need <= a.shape[0]:
        return
    a.resize((max(need, int(a.shape[0] * factor) + 16),) + a.shape[1:], refcheck=False)


class BRVecGBDT:
    def __init__(self, n_labels, n_features, seed=0, n_steps=20, lr=0.3, feat_pct=0.75, lam=1.0, n_bins=32,
                 warmup=200, grace_period=25, delta=0.05, tau=0.05, max_depth=6, prior_decay=0.999, init="prior",
                 init_clip=4.0, init_platt=False, max_feats=None, min_child_hess=1.0):
        assert init in ("prior", "nb"), init
        L, d, S = n_labels, n_features, n_steps
        self.L, self.d, self.S, self.T = L, d, S, S * L
        self.lr, self.lam = lr, lam
        self.grace, self.delta, self.tau = grace_period, delta, tau
        self.max_depth, self.min_child_hess = max_depth, min_child_hess
        self.prior_decay, self.init = prior_decay, init
        self.init_clip, self.init_platt = init_clip, init_platt
        self.binner = Binner(n_bins, warmup)
        self.B = n_bins
        k = max(1, int(round(n_features * feat_pct)))
        if max_feats:
            k = min(k, max_feats)
        self.kf = k
        FE = np.empty((S, L, k), dtype=np.int64)
        for j in range(L):
            rng = np.random.default_rng(seed + 1000 * j)
            for s in range(S):
                FE[s, j] = np.sort(rng.choice(n_features, size=k, replace=False))
        self.FE = FE.reshape(self.T, k)
        T = self.T
        self.root = np.arange(T)
        self.nf = np.full(2 * T, -1, dtype=np.int64)
        self.nb = np.zeros(2 * T, dtype=np.int64)
        self.nl = np.zeros(2 * T, dtype=np.int64)
        self.nr = np.zeros(2 * T, dtype=np.int64)
        self.nleaf = np.zeros(2 * T, dtype=np.int64)
        self.nleaf[:T] = np.arange(T)
        self.n_nodes = T
        self.G = np.zeros(2 * T)
        self.H = np.zeros(2 * T)
        self.n = np.zeros(2 * T, dtype=np.int64)
        self.n_last = np.zeros(2 * T, dtype=np.int64)
        self.depth = np.zeros(2 * T, dtype=np.int64)
        self.hs = np.full(2 * T, -1, dtype=np.int64)
        self.lnode = np.zeros(2 * T, dtype=np.int64)
        self.ltree = np.zeros(2 * T, dtype=np.int64)
        self.lnode[:T] = np.arange(T)
        self.ltree[:T] = np.arange(T)
        self.n_leaf_slots, self.free_leaves = T, []
        self.HG = np.zeros((T if max_depth > 0 else 1, k, n_bins))
        self.HH = np.zeros_like(self.HG)
        self.n_hist_slots, self.free_hist, self.n_hist = 0, [], 0
        if max_depth > 0:
            self.hs[:T] = np.arange(T)
            self.n_hist_slots = self.n_hist = T
        self.slot_bytes = 2 * k * n_bins * 8
        self.ps, self.pw = np.zeros(L), np.zeros(L)
        self.pa, self.pb = np.ones(L), np.zeros(L)
        if init == "nb":
            self.nb_stats = NaiveBayesStats(L, d)
        self._eps_table = np.zeros(1)
        self.n_seen = 0

    @property
    def hist_bytes(self):
        return self.n_hist * self.slot_bytes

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
        if self.init == "nb":
            z, ok = self._nb_logit(v)
            if self.init_platt:
                z = self.pa * z + self.pb
            F = np.where(ok, np.clip(z, -self.init_clip, self.init_clip), F)
        return F

    def _nb_logit(self, v):
        p, ok = self.nb_stats.proba(v)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.clip(np.log(p / (1 - p)), -8, 8), ok

    def _route(self, xb):
        cur = self.root
        for _ in range(self.max_depth):
            f = self.nf[cur]
            idx = np.flatnonzero(f >= 0)
            if not idx.size:
                break
            c = cur[idx]
            cur = cur.copy()
            cur[idx] = np.where(xb[f[idx]] <= self.nb[c], self.nl[c], self.nr[c])
        return self.nleaf[cur]

    def _out(self, lf):
        return (-self.G[lf] / (self.H[lf] + self.lam)).reshape(self.S, self.L)

    def _chain(self, F0, out):
        A = np.empty((self.S + 1, self.L))
        A[0] = F0
        A[1:] = self.lr * out
        return np.cumsum(A, axis=0)

    def raw(self, x):
        v, xb = self._vec(x)
        F0 = self._start(v)
        return self._chain(F0, self._out(self._route(xb)))[-1]

    def predict_proba(self, x):
        return _sigmoid(self.raw(x))

    def learn(self, x, y, mask=None):
        if mask is not None and not np.all(mask):
            raise NotImplementedError("BRVecGBDT learns full label vectors only")
        y = np.asarray(y, dtype=float)
        v, xb = self._vec(x)
        binned = self.binner.ready
        self.binner.observe(v)
        self.ps = self.prior_decay * self.ps + y
        self.pw = self.prior_decay * self.pw + 1.0
        F0 = self._start(v)
        if self.init == "nb" and self.init_platt:
            z, ok = self._nb_logit(v)
            q = _sigmoid(self.pa * z + self.pb)
            self.pa = np.where(ok, self.pa - 0.01 * (q - y) * z, self.pa)
            self.pb = np.where(ok, self.pb - 0.01 * (q - y), self.pb)
        if self.init == "nb":
            nb = self.nb_stats
            nb.W *= self.prior_decay
            nb.S *= self.prior_decay
            nb.Q *= self.prior_decay
            nb.update(v, y, np.ones(self.L))
        out = self._out(self._route(xb))
        p = _sigmoid(self._chain(F0, out)[:-1])
        g = p - y
        h = np.maximum(p * (1 - p), 1e-6)
        self._update(self._route(xb), g.ravel(), h.ravel(), xb, binned)
        self.n_seen += 1

    def _update(self, lf, g, h, xb, binned):
        self.G[lf] += g
        self.H[lf] += h
        self.n[lf] += 1
        if not binned:
            return
        hs = self.hs[lf]
        sel = np.flatnonzero(hs >= 0)
        if not sel.size:
            return
        slots = hs[sel][:, None]
        ar = np.arange(self.kf)
        bins = xb[self.FE[sel]]
        self.HG[slots, ar, bins] += g[sel][:, None]
        self.HH[slots, ar, bins] += h[sel][:, None]
        ls = lf[sel]
        due = ls[self.n[ls] - self.n_last[ls] >= self.grace]
        if due.size:
            self.n_last[due] = self.n[due]
            self._split(due)

    def _eps(self, n):
        top = int(n.max())
        if top >= len(self._eps_table):
            size = max(top + 1, 2 * len(self._eps_table))
            c = math.log(1.0 / self.delta)
            self._eps_table = np.array([0.0] + [math.sqrt(c / (2.0 * i)) for i in range(1, size)])
        return self._eps_table[n]

    def _split(self, leaves):
        lam = self.lam
        hsl = self.hs[leaves]
        hg, hh = self.HG[hsl][..., None], self.HH[hsl][..., None]
        GL = np.cumsum(hg, axis=2)[:, :, :-1, :]
        HL = np.cumsum(hh, axis=2)[:, :, :-1, :]
        Gt, Ht = hg.sum(2, keepdims=True), hh.sum(2, keepdims=True)
        GR, HR = Gt - GL, Ht - HL
        parent_score = (Gt ** 2 / (Ht + lam)).sum(-1)
        gain = 0.5 * ((GL ** 2 / (HL + lam)).sum(-1) + (GR ** 2 / (HR + lam)).sum(-1) - parent_score)
        ok = (HL.sum(-1) >= self.min_child_hess) & (HR.sum(-1) >= self.min_child_hess)
        gain = np.where(ok, gain, -np.inf)
        best = gain.max(2)
        order = np.argsort(best, axis=1)[:, ::-1]
        r = np.arange(len(leaves))
        f1 = order[:, 0]
        g1 = best[r, f1]
        g2 = best[r, order[:, 1]] if best.shape[1] > 1 else np.zeros(len(leaves))
        g2 = np.where(np.isfinite(g2), np.maximum(g2, 0.0), 0.0)
        eps = self._eps(self.n[leaves])
        valid = np.isfinite(g1) & (g1 > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(valid, g2 / np.where(valid, g1, 1.0), np.inf)
        do = valid & ((ratio < 1.0 - eps) | (eps < self.tau))
        for i in np.flatnonzero(do):
            leaf, f = int(leaves[i]), int(f1[i])
            b = int(np.argmax(gain[i, f]))
            tree, d1 = int(self.ltree[leaf]), int(self.depth[leaf]) + 1
            left = self._new_leaf(d1, GL[i, f, b, 0], HL[i, f, b, 0], tree)
            right = self._new_leaf(d1, GR[i, f, b, 0], HR[i, f, b, 0], tree)
            node = self.lnode[leaf]
            self.nf[node], self.nb[node] = self.FE[tree, f], b
            self.nl[node], self.nr[node] = self.lnode[left], self.lnode[right]
            self.free_hist.append(int(self.hs[leaf]))
            self.n_hist -= 1
            self.hs[leaf] = -1
            self.free_leaves.append(leaf)

    def _new_leaf(self, depth, G, H, tree):
        if self.free_leaves:
            slot = self.free_leaves.pop()
        else:
            slot = self.n_leaf_slots
            self.n_leaf_slots += 1
            for a in (self.G, self.H, self.n, self.n_last, self.depth, self.hs, self.lnode, self.ltree):
                _grow(a, self.n_leaf_slots)
        node = self.n_nodes
        self.n_nodes += 1
        for a in (self.nf, self.nb, self.nl, self.nr, self.nleaf):
            _grow(a, self.n_nodes)
        self.nf[node], self.nleaf[node] = -1, slot
        self.G[slot], self.H[slot], self.n[slot], self.n_last[slot] = G, H, 0, 0
        self.depth[slot], self.lnode[slot], self.ltree[slot] = depth, node, tree
        if depth < self.max_depth:
            if self.free_hist:
                hs = self.free_hist.pop()
                self.HG[hs] = 0.0
                self.HH[hs] = 0.0
            else:
                hs = self.n_hist_slots
                self.n_hist_slots += 1
                _grow(self.HG, self.n_hist_slots)
                _grow(self.HH, self.n_hist_slots)
            self.hs[slot] = hs
            self.n_hist += 1
        else:
            self.hs[slot] = -1
        return slot
