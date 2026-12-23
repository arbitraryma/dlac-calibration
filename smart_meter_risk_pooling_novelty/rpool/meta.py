"""Meta-aggregation layer (docs/10_SBOA_META_PREREG.md §4) and the strictly out-of-sample (prequential) AdaptV
two-way global used as one of its meta-experts.

AdaptV-preq: for each V, the shared (a, b) on day t in 15..27 minimises the total SSE over origins 14..t-1
(rpool `glob` rule restricted to past origins, from rpool's stored per-theta SSE `L_all`); from day 28 on it is
rpool's frozen choice. The per-household V on day t minimises the SSE over days max(14, t-7)..t-1, each V at its
(a, b) of day t. On test days this is the preregistered AdaptV (checked by the caller). Day-t weights are
recomputed exactly as rpool.experiment (DayState + two_way_grid at one grid point).

Meta: ML-Poly (formulas of rpool/online.py), squared loss with gradient trick, one round = one day, weights
shared by all households: 'global' (one vector) or 'slot' (one per 3-hour slot). Equal weights on the first day.
"""
import numpy as np
from .core import Cum, DAY, simplex_qp, loo_group_mean
from .experiment import DayState, AB

T0, NV, ND = 14, 28, 56          # first tuning origin, first test day, days per window
LB = 7


def tw_day_weights(cum, k, V, ab):
    """Two-way global weights (N, S, M) on day k at one (a, b), same expressions as rpool.experiment."""
    ds = DayState(cum, k, V)
    a, b = ab
    P = loo_group_mean(ds.Qs, np.zeros(cum.N, int))
    m = (1 - a - b) * ds.Qs
    if a > 0:
        m = m + a * ds.Qa[:, None]
    if b > 0:
        m = m + b * P
    return simplex_qp(m)


def adaptv_preq(E, fams, Vs=(3, 7, 14, 28), first=T0 + 1):
    """E (N, 56*48, M); fams {V: loaded fam_tw__global__cur.npz}. Returns errors (N, 56, 48) (NaN before `first`),
    V choice (N, 56), theta index per (V, day), and the max relative SSE difference vs rpool's L_all."""
    cum = Cum(E)
    N = cum.N
    L = {V: fams[V]['L_all'].astype(np.float64).sum(3) for V in Vs}       # (ntheta, N, 42) daily SSE, days 14..55
    frozen = {V: int(fams[V]['glob|choice'][0, 0]) for V in Vs}
    grid = [tuple(map(float, str(g).strip('()').split(','))) for g in fams[Vs[0]]['grid']]
    assert grid == [tuple(map(float, x)) for x in AB]
    th = {V: np.full(ND, -1) for V in Vs}
    for V in Vs:
        tot = L[V].sum(1)                                                   # (ntheta, 42)
        assert int(np.argmin(tot[:, :NV - T0].sum(1))) == frozen[V], 'frozen theta is not the tuning argmin'
        for t in range(first, ND):
            th[V][t] = frozen[V] if t >= NV else int(np.argmin(tot[:, :t - T0].sum(1)))
    out = np.full((N, ND, DAY), np.nan)
    ch = np.full((N, ND), -1)
    rel = 0.0
    for t in range(first, ND):
        lo = max(T0, t - LB)
        sse = np.stack([L[V][th[V][t], :, lo - T0:t - T0].sum(1) for V in Vs])   # (nV, N)
        pick = np.argmin(sse, 0)
        ch[:, t] = pick
        for iv, V in enumerate(Vs):
            sel = pick == iv
            if not sel.any():
                continue
            W = tw_day_weights(cum, t, V, AB[th[V][t]])
            e = cum.day_err(t, W)                                           # (N, 48)
            ref = L[V][th[V][t], :, t - T0]
            rel = max(rel, float(np.abs((e ** 2).sum(1) - ref).sum() / max(ref.sum(), 1e-12)))
            out[sel, t] = e[sel]
    return out, ch, th, rel


def mlpoly_meta(X, mode='global', first=T0 + 1, S=8):
    """X (N, 56, 48, J) meta-expert errors (valid from day `first`). Returns combined errors (N, 56, 48) (NaN before
    `first`) and weights (56, G, J) with G = 1 (global) or S (slot)."""
    N, D, H, J = X.shape
    G = 1 if mode == 'global' else S
    bs = H // G
    Rc = np.zeros((G, J))
    sq = np.zeros((G, J))
    w = np.full((G, J), 1.0 / J)
    out = np.full((N, D, H), np.nan)
    Wd = np.full((D, G, J), np.nan)
    for d in range(first, D):
        Wd[d] = w
        e = X[:, d]                                                         # (N, 48, J)
        wh = np.repeat(w, bs, axis=0)                                       # (48, J)
        ec = np.einsum('nhj,hj->nh', e, wh)
        out[:, d] = ec
        r = -2.0 * ec[:, :, None] * (e - ec[:, :, None])                    # (N, 48, J)
        r = r.reshape(N, G, bs, J).mean((0, 2))                             # mean over households and half-hours
        sq += r ** 2
        Rc += r
        eta = 1.0 / np.maximum(sq, 1e-300)
        v = eta * np.maximum(Rc, 0)
        s = v.sum(1, keepdims=True)
        w = np.where(s > 0, v / np.where(s > 0, s, 1), 1.0 / J)
    return out, Wd
