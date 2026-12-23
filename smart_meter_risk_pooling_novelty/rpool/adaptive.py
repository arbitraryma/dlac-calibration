"""M19: feature-conditioned shrinkage intensity via a decision-oriented policy tree.

Rows = (household, tuning origin, slot). For each row the realised slot loss of every grid point θ = (a, b) is
known (from the family's L_all array: combination weights estimated from data before the origin, scored on the
origin's observed errors). A tree of depth ≤ 2 splits on historical features at decile thresholds; every leaf
picks the θ with the smallest summed realised loss (decision-oriented: the loss of the resulting combination,
not the risk-matrix estimation error). Depth ∈ {0, 1, 2} is chosen by an inner time split (fit on origins
14–22, score 23–27) and the tree is refitted on all origins 14–27. Depth 0 = one shared θ (fallback).
"""
import numpy as np
from .core import Cum, DAY, norm_Q
from .experiment import DAYS, J_TUNE, J_TEST, NV, TUNE0, DayState, Context, window_lo

FEATS = ['log_n', 'rho1', 'disp', 'instab', 'd_all', 'd_tgt', 'recent', 'slot']
MIN_LEAF = 0.10


def day_features(cum, ds, P, V):
    """(N, S, p) features for day ds.k from errors before ds.k only."""
    k = ds.k
    lo = window_lo(k, V)
    N, S = cum.N, cum.S
    n = (k - lo) * cum.r
    f = np.zeros((N, S, len(FEATS)))
    f[..., 0] = np.log(n)
    e = cum.E[:, lo * DAY:k * DAY].mean(2)                  # EW combined error, (N, rows)
    ec = e - e.mean(1, keepdims=True)
    rho = (ec[:, 1:] * ec[:, :-1]).sum(1) / np.maximum((ec ** 2).sum(1), 1e-12)
    f[..., 1] = rho[:, None]
    dg = np.einsum('nskk->nsk', ds.Qs)
    f[..., 2] = np.log(np.maximum(dg, 1e-12)).std(2)
    nd = k - lo
    if nd >= 2:
        h = lo + nd // 2
        Q1 = norm_Q(cum.Q(lo, h)[0]); Q2 = norm_Q(cum.Q(h, k)[0])
        f[..., 3] = np.sqrt(((Q1 - Q2) ** 2).sum((2, 3)))
    f[..., 4] = np.sqrt(((ds.Qs - ds.Qa[:, None]) ** 2).sum((2, 3)))
    f[..., 5] = np.sqrt(((ds.Qs - P) ** 2).sum((2, 3)))
    Qr = norm_Q(cum.Q(max(lo, k - 2), k)[0])
    f[..., 6] = np.sqrt(((Qr - ds.Qs) ** 2).sum((2, 3)))
    f[..., 7] = np.arange(S)[None]
    return f


def all_features(cache_E, lab4, seed, V, target, src):
    cum = Cum(cache_E)
    ctx = Context(cum, lab4, seed)
    F = []
    for k in DAYS:
        ds = DayState(cum, k, V)
        P = ctx.target(target, src, ds)
        F.append(day_features(cum, ds, P, V))
    return np.stack(F, 1)                                    # (N, nJ, S, p)


class Tree:
    def __init__(self, depth):
        self.depth = depth

    def fit(self, F, L):
        self.root = self._grow(F, L, np.arange(len(F)), self.depth, len(F))
        return self

    def _grow(self, F, L, rows, depth, n_all):
        tot = L[rows].sum(0)
        node = dict(theta=int(np.argmin(tot)), cost=float(tot.min()), n=len(rows))
        if depth == 0 or len(rows) < 2 * MIN_LEAF * n_all:
            return node
        best = None
        for j in range(F.shape[1]):
            x = F[rows, j]
            for t in np.unique(np.quantile(x, np.linspace(0.1, 0.9, 9))):
                left = x <= t
                nl = left.sum()
                if nl < MIN_LEAF * n_all or len(rows) - nl < MIN_LEAF * n_all:
                    continue
                c = L[rows[left]].sum(0).min() + L[rows[~left]].sum(0).min()
                if best is None or c < best[0]:
                    best = (c, j, t, left)
        if best is None or best[0] >= node['cost'] - 1e-12:
            return node
        c, j, t, left = best
        node.update(feat=j, thr=float(t), left=self._grow(F, L, rows[left], depth - 1, n_all),
                    right=self._grow(F, L, rows[~left], depth - 1, n_all))
        return node

    def predict(self, F):
        out = np.empty(len(F), int)
        def go(node, rows):
            if 'feat' not in node:
                out[rows] = node['theta']; return
            m = F[rows, node['feat']] <= node['thr']
            go(node['left'], rows[m]); go(node['right'], rows[~m])
        go(self.root, np.arange(len(F)))
        return out

    def describe(self, grid, node=None, ind=''):
        node = node or self.root
        if 'feat' not in node:
            return f'{ind}-> {grid[node["theta"]]} (n={node["n"]})\n'
        return (f'{ind}{FEATS[node["feat"]]} <= {node["thr"]:.3g}\n' + self.describe(grid, node['left'], ind + '  ') +
                f'{ind}{FEATS[node["feat"]]} >  {node["thr"]:.3g}\n' + self.describe(grid, node['right'], ind + '  '))


def policy_tree(F, L):
    """F (N, nJ, S, p), L (nθ, N, nJ, S) -> chosen θ index (N, nJ, S) for all days, chosen depth, tree."""
    N, nJ, S, p = F.shape
    Lr = np.moveaxis(L, 0, -1)                               # (N, nJ, S, nθ)
    tune = np.arange(nJ)[J_TUNE]
    inner_fit, inner_val = tune[:9], tune[9:]
    rows = lambda js: (F[:, js].reshape(-1, p), Lr[:, js].reshape(-1, Lr.shape[-1]))
    Ff, Lf = rows(inner_fit)
    Fv, Lv = rows(inner_val)
    scores = []
    for depth in (0, 1, 2):
        t = Tree(depth).fit(Ff, Lf)
        c = t.predict(Fv)
        scores.append(Lv[np.arange(len(c)), c].sum())
    depth = int(np.argmin(scores))
    Ft, Lt = rows(tune)
    tree = Tree(depth).fit(Ft, Lt)
    choice = tree.predict(F.reshape(-1, p)).reshape(N, nJ, S)
    return choice, depth, scores, tree
