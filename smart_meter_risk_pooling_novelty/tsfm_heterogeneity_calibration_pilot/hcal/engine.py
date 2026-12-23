"""Localised, partially pooled conformal calibration quantiles (EXPERIMENT_DESIGN.md §5).

Layout: calendar-day arrays (ND = 56, N, S = 8, H = 6). Scores R (ND, N, S, H), NaN = unavailable. Calibration for day
k, slot s uses scores of days [max(1, k - W), k) of slot s (all households); intervals for days K0..55.

For each target (household i, day k, slot s, half-hour h) with state centroid c:
  global LOO CDF  F_G,-i(r) = (sum_{j not in i} w_j(c) 1{R_j <= r}) / (sum_{j not in i} w_j(c) + 1)
  individual CDF  F_i(r)    = (sum_{j in i} w_j(c) 1{R_j <= r}) / (sum_{j in i} w_j(c) + 1)
  w_j(c) = lam^age_j * exp(-|z_j - cent_c|^2 / (2 tau^2))   (tau = None: no localisation)
  The "+1" is the test point's own mass at +inf (weighted conformal, Tibshirani et al. 2019).
  mixture F = (1 - rho) F_i + rho F_G,-i ; q = min{grid g : F(g) >= p}, +inf if none.
CDFs are evaluated exactly at grid knots (scores binned upward), so q is the exact mixture quantile rounded up to the
next knot.
"""
import numpy as np
import scipy.sparse as sp

S, H, DAY, ND, K0 = 8, 6, 48, 56, 8
NDAYS = ND - K0
ESS_MIN = 100.0


def make_grid(R, G=1000, days=slice(1, 28)):
    """Grid knots: quantiles of the validation-day scores (dense in the upper part), extended beyond the range."""
    x = R[days]
    x = x[np.isfinite(x)]
    m = G - 100                                                     # core knots; 80 above, 20 below the range
    pr = np.concatenate([np.linspace(0, 0.5, int(.15 * m), endpoint=False),
                         np.linspace(0.5, 0.9, int(.3 * m), endpoint=False),
                         np.linspace(0.9, 0.999, int(.4 * m), endpoint=False), np.linspace(0.999, 1, m - int(.15 * m)
                                                                                     - int(.3 * m) - int(.4 * m))])
    g = np.quantile(x, pr)
    span = g[-1] - g[0]
    ext = g[-1] + span * np.geomspace(0.01, 8, 80)
    lo = g[0] - span * np.geomspace(0.01, 4, 20)[::-1]
    return np.unique(np.concatenate([lo, g, ext]))


def bin_scores(R, grid):
    """index of the first knot >= R (R <= grid[b]); len(grid) = above the grid; -1 = NaN (weight 0)."""
    b = np.searchsorted(grid, R, side='left').astype(np.int32)
    b[~np.isfinite(R)] = -1
    return b


def deff_icc(R, days=slice(1, 28)):
    """within-(household, slot-day) intra-class correlation of scores (one-way ANOVA, groups of H) -> design effect."""
    X = R[days].reshape(-1, H)
    X = X[np.isfinite(X).all(1)]
    gm = X.mean(1)
    msb = H * gm.var(ddof=1)
    msw = ((X - gm[:, None]) ** 2).sum() / (X.size - len(X))
    icc = max(0.0, (msb - msw) / (msb + (H - 1) * msw))
    return 1 + (H - 1) * icc, icc


class Calibrator:
    """One score array (one tail), one window W and recency lam; optional localisation states.

    Z: (ND, N, S, H, p) states or None; cents: list over slots of (K, p) centroids; cidx: (ND, N, S, H) centroid
    index of each point (targets use their own centroid)."""

    def __init__(self, R, grid, W, lam=1.0, tau=None, Z=None, cents=None, cidx=None):
        self.R, self.grid, self.W, self.lam, self.tau = R, grid, W, lam, tau
        self.G = len(grid)
        self.B = bin_scores(R, grid)
        self.N = R.shape[1]
        self.loc = tau is not None
        if self.loc:
            self.Z, self.cents, self.cidx = Z, cents, cidx

    def _weights(self, k, s):
        lo = max(1, k - self.W)
        nd = k - lo
        age = (k - np.arange(lo, k)).astype(float)                  # 1..nd
        rec = np.repeat(self.lam ** age, H)                          # (nd*H,) day-major
        b = self.B[lo:k, :, s, :].transpose(1, 0, 2).reshape(self.N, nd * H)      # (N, n_i)
        valid = b >= 0
        if self.loc:
            z = self.Z[lo:k, :, s, :, :].transpose(1, 0, 2, 3).reshape(self.N, nd * H, -1)
            C = self.cents[s]                                       # (K, p)
            zf = np.nan_to_num(z.reshape(-1, z.shape[-1]))
            d2 = (zf ** 2).sum(1)[None, :] + (C ** 2).sum(1)[:, None] - 2 * C @ zf.T                  # (K, N*n_i)
            d2 = np.maximum(d2, 0).reshape(len(C), self.N, nd * H)
            w = np.exp(-d2 / (2 * self.tau ** 2)) * rec[None, None, :]
        else:
            w = np.broadcast_to(rec[None, None, :], (1, self.N, nd * H)).copy()
        w = w * valid[None]
        return w, np.where(valid, b, self.G + 1), nd

    def quantiles(self, p, rhos, days=range(K0, ND), rho_arrays=None, kappa_deff=1.0, want_ess=False):
        """rhos: list of specs: float in [0, 1] or ('kappa', k). rho_arrays: {name: (ND, N, S) array}.
        Returns {spec: (ND, N, S, H) quantile}, plus diagnostics."""
        specs = list(rhos) + list((rho_arrays or {}).keys())
        out = {sp_: np.full((ND, self.N, S, H), np.nan) for sp_ in specs}
        diag = dict(ess_g=np.full((ND, self.N, S, H), np.nan), ess_i=np.full((ND, self.N, S, H), np.nan),
                    inf_share={sp_: 0 for sp_ in specs}, n_target=0)
        G = self.G
        for k in days:
            for s in range(S):
                w, b, nd = self._weights(k, s)                       # (K, N, n), (N, n)
                K, N, n = w.shape
                # global histogram per centroid: (K, G + 2) ; bin G = above grid, G + 1 = invalid
                flat = sp.csr_matrix((np.ones(N * n), (np.arange(N * n), b.ravel())), shape=(N * n, G + 2))
                HG = np.asarray((flat.T @ w.reshape(K, -1).T).T)    # (K, G + 2)
                CG = np.cumsum(HG[:, :G], 1)
                SG = HG[:, :G + 1].sum(1)
                S2G = (w ** 2).reshape(K, -1).sum(1)
                c = self.cidx[k, :, s, :] if self.loc else np.zeros((N, H), int)          # (N, H) target centroids
                ii = np.repeat(np.arange(N), H)
                cc = c.ravel()
                T = N * H
                wo = w[cc, ii, :]                                   # (T, n) own weights at the target centroid
                bo = b[ii]                                          # (T, n)
                idx = (np.arange(T)[:, None] * (G + 2) + bo).ravel()
                Ho = np.bincount(idx, wo.ravel(), T * (G + 2)).reshape(T, G + 2)
                Ci = np.cumsum(Ho[:, :G], 1)
                Si = Ho[:, :G + 1].sum(1)
                S2i = (wo ** 2).sum(1)
                Sg = SG[cc] - Si
                Fg = (CG[cc] - Ci) / (Sg + 1.0)[:, None]
                has_own = Si > 0
                Fi = Ci / (Si + 1.0)[:, None]
                ess_g = Sg ** 2 / np.maximum(S2G[cc] - S2i, 1e-300)
                ess_i = np.where(has_own, Si ** 2 / np.maximum(S2i, 1e-300), 0.0)
                diag['ess_g'][k, :, s, :] = ess_g.reshape(N, H)
                diag['ess_i'][k, :, s, :] = ess_i.reshape(N, H)
                diag['n_target'] += T
                for sp_ in specs:
                    if isinstance(sp_, tuple) and sp_[0] == 'kappa':
                        nstar = ess_i / kappa_deff
                        rho = sp_[1] / (nstar + sp_[1])
                    elif isinstance(sp_, (int, float)):
                        rho = np.full(T, float(sp_))
                    else:
                        rho = np.repeat(rho_arrays[sp_][k, :, s], H)
                    rho = np.where(has_own, np.clip(rho, 0, 1), 1.0)
                    F = (1 - rho)[:, None] * Fi + rho[:, None] * Fg
                    hit = F >= p - 1e-12
                    any_ = hit.any(1)
                    q = np.where(any_, self.grid[np.argmax(hit, 1)], np.inf)
                    diag['inf_share'][sp_] += int((~any_).sum())
                    out[sp_][k, :, s, :] = q.reshape(N, H)
        for sp_ in specs:
            diag['inf_share'][sp_] /= max(diag['n_target'], 1)
        return out, diag


def exact_quantile(R, k, s, W, lam, p, rho, i, tau=None, Z=None, zo=None):
    """brute-force reference for one target (household i): weighted conformal mixture quantile (unit tests)."""
    lo = max(1, k - W)
    vals, wts, own = [], [], []
    for d in range(lo, k):
        for j in range(R.shape[1]):
            for h in range(H):
                r = R[d, j, s, h]
                if not np.isfinite(r):
                    continue
                w = lam ** (k - d)
                if tau is not None:
                    w *= np.exp(-((Z[d, j, s, h] - zo) ** 2).sum() / (2 * tau ** 2))
                vals.append(r); wts.append(w); own.append(j == i)
    vals, wts, own = map(np.asarray, (vals, wts, own))
    cand = np.sort(np.unique(vals))
    Fi = lambda r: (wts[own] * (vals[own] <= r)).sum() / (wts[own].sum() + 1)
    Fg = lambda r: (wts[~own] * (vals[~own] <= r)).sum() / (wts[~own].sum() + 1)
    for r in cand:
        if (1 - rho) * Fi(r) + rho * Fg(r) >= p - 1e-12:
            return r
    return np.inf
