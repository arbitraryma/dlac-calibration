"""Smoothed Bernstein Online Aggregation (SBOA) for day-ahead combination (docs/10_SBOA_META_PREREG.md §3).

Sources: Ziel (2021), arXiv:2107.06268, Sec. V, eqs. (5)-(11) (BOA per horizon + P-spline smoothing of the weights
across horizons); R package profoc 1.3.4 (src/conline.cpp: BOA update with V, E, eta, R; method "boa");
Wintenberger (2017).

Conventions (as rpool/online.py): errors e = y - yhat on the standardised scale, squared loss, gradient trick
(regret r_k = -2 e_c (e_k - e_c)), one round = one day (delayed batched feedback), w0 = 1/K, weights for day d use
days < d only. Horizons h = 1..48 (half-hours of the day), split into `blocks` contiguous blocks (48 = per horizon,
1 = one weight vector for the whole day, as BOA-hh). The round regret of a block is the SUM over its half-hours
(as rpool/online.py), and for the pooled variant the MEAN over households.

formula = 'profoc' (default, SBOA):  V += r^2;  E = max(E, |r|);  eta = min(1/(2E), sqrt(log K / V));
                                     R += (r - eta r^2 + 2E 1{eta r > 1/2}) / 2;  w ∝ eta exp(eta R)
formula = 'opera'  (= rpool/online.py BOA, reproduces BOA-hh):  sq += r^2;  R += r - eta_prev r^2;
                                     Bmax = max(Bmax, |r|);  eta = min(1/(2 Bmax), sqrt(log K / sq));  w ∝ eta exp(eta R)
Smoothing (only for blocks = 48): w~ = proj_simplex(H w) per horizon, H = B (B'B + lam D'D)^-1 B', cubic B-splines
with 48 basis functions on equidistant knots, first-difference penalty; lam = 0 gives H = I. Smoothing changes only
the weights used for forecasting; the BOA state is updated with the regret of the issued (smoothed) forecast.
"""
import numpy as np
from scipy.interpolate import BSpline

DAY = 48


def pspline_hat(n=DAY, lam=0.0, deg=3, ndiff=1):
    """H = B (B'B + lam D'D)^-1 B' for n equidistant points, n cubic B-spline basis functions (equidistant,
    unclamped knots extending deg intervals beyond the data range, as in Eilers & Marx P-splines)."""
    x = np.arange(1, n + 1, dtype=float)
    nb = n
    dx = (x[-1] - x[0]) / (nb - deg)
    t = x[0] + dx * np.arange(-deg, nb + 1)
    B = BSpline.design_matrix(x, t, deg).toarray()
    assert B.shape == (n, nb)
    if lam == 0:
        return np.eye(n) if np.linalg.cond(B) < 1e10 else B @ np.linalg.pinv(B)
    D = np.diff(np.eye(nb), ndiff, axis=0)
    return B @ np.linalg.solve(B.T @ B + lam * D.T @ D, B.T)


def proj_simplex(V):
    """Euclidean projection of each row (last axis) onto the probability simplex (Duchi et al. 2008)."""
    sh = V.shape
    X = V.reshape(-1, sh[-1])
    U = -np.sort(-X, axis=1)
    css = np.cumsum(U, axis=1) - 1.0
    k = np.arange(1, X.shape[1] + 1)
    cond = U - css / k > 0
    rho = cond.shape[1] - 1 - np.argmax(cond[:, ::-1], axis=1)
    theta = css[np.arange(len(X)), rho] / (rho + 1)
    return np.maximum(X - theta[:, None], 0).reshape(sh)


class BOA:
    """Batched BOA state: (U, G, K) = (units, horizon blocks, experts)."""

    def __init__(self, U, G, K, formula='profoc'):
        self.f, self.K = formula, K
        z = lambda: np.zeros((U, G, K))
        self.V, self.E, self.R = z(), z(), z()
        self.eta_prev = np.full((U, G, K), np.inf)
        self.w = np.full((U, G, K), 1.0 / K)

    def update(self, r):
        K = self.K
        if self.f == 'profoc':
            self.V += r ** 2
            self.E = np.maximum(self.E, np.abs(r))
            eta = np.minimum(1.0 / (2 * np.maximum(self.E, 1e-300)), np.sqrt(np.log(K) / np.maximum(self.V, 1e-300)))
            self.R += 0.5 * (r - eta * r ** 2 + 2 * self.E * (eta * r > 0.5))
        else:                                    # 'opera': identical to rpool/online.py BOA
            self.V += r ** 2
            self.R += r - np.where(np.isfinite(self.eta_prev), self.eta_prev, 0.0) * r ** 2
            self.E = np.maximum(self.E, np.abs(r))
            eta = np.minimum(1.0 / (2 * np.maximum(self.E, 1e-300)), np.sqrt(np.log(K) / np.maximum(self.V, 1e-300)))
            self.eta_prev = eta
        z = np.log(eta) + eta * self.R
        w = np.exp(z - z.max(-1, keepdims=True))
        self.w = w / w.sum(-1, keepdims=True)


def run_sboa(E, lam=0.0, pooled=True, blocks=DAY, formula='profoc', keep_w=False):
    """E (N, D*48, K) expert errors -> combined errors (N, D, 48) for every day (day 0 with equal weights) and,
    if keep_w, the issued weights (U, D, 48, K) (pooled: U = 1)."""
    N, n, K = E.shape
    D = n // DAY
    Ed = E.reshape(N, D, DAY, K)
    U = 1 if pooled else N
    G = blocks
    bs = DAY // G
    st = BOA(U, G, K, formula)
    H = pspline_hat(DAY, lam) if (G == DAY and lam > 0) else None
    out = np.zeros((N, D, DAY))
    Wk = np.zeros((U, D, DAY, K), np.float32) if keep_w else None
    for d in range(D):
        w = np.repeat(st.w, bs, axis=1)                         # (U, 48, K)
        if H is not None:
            w = proj_simplex(np.einsum('ij,ujk->uik', H, w))
        if keep_w:
            Wk[:, d] = w
        e = Ed[:, d]                                            # (N, 48, K)
        ec = np.einsum('nhk,nhk->nh', e, np.broadcast_to(w, (N, DAY, K)) if pooled else w)
        out[:, d] = ec
        r = -2.0 * ec[:, :, None] * (e - ec[:, :, None])        # (N, 48, K)
        r = r.reshape(N, G, bs, K).sum(2)                       # block round regret (sum over its half-hours)
        if pooled:
            r = r.mean(0, keepdims=True)
        st.update(r)
    return out, Wk


def sboa_grid(E, lams, pooled=True, tune=slice(14, 28), keep_w_lam=None):
    """Run SBOA for every lambda. Returns errors (nL, N, D, 48), selection SSE on the tuning days per lambda,
    lam* index (ties -> smaller lambda), and the prequential lambda index per day (days < 15: lam* placeholder -1)."""
    errs, Ws = [], {}
    for i, lam in enumerate(lams):
        e, W = run_sboa(E, lam, pooled, keep_w=(keep_w_lam is not None))
        errs.append(e.astype(np.float32))
        if W is not None:
            Ws[i] = W
    errs = np.stack(errs)
    daily = (errs.astype(np.float64) ** 2).sum((1, 3))         # (nL, D) total SSE per day
    tune_sse = daily[:, tune].sum(1)
    best = int(np.argmin(tune_sse))                             # argmin returns the first (smallest lambda) on ties
    D = errs.shape[2]
    preq = np.full(D, -1)
    for t in range(tune.start + 1, D):
        preq[t] = best if t >= tune.stop else int(np.argmin(daily[:, tune.start:t].sum(1)))
    return errs, tune_sse, best, preq, Ws
