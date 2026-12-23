"""Heterogeneity-aware shrinkage intensity (design §5, M15 / EBq).

For each (day k, slot s, tail): own conformal quantile q_i and pooled quantile q_G (unlocalised, lam = 1) of the scores
in [max(1, k - W), k); a joint moving-block bootstrap over days (blocks of L days, the same day draws for own and
pooled, B resamples) gives V_i = Var(q_i*), C_i = Cov(q_i*, q_G*), D_i = Var(q_i* - q_G*).
  tau2 = max(0, mean_i[(q_G - q_i)^2 - D_i])                (method-of-moments between-household heterogeneity)
  rho_HA,i  = (V_i - C_i) / (D_i + tau2)                    clipped to [0, 1]
  rho_HAi,i = (V_i - C_i) / (D_i + delta2_i), delta2_i = n_i/(n_i+n0) max(0, (q_G-q_i)^2 - D_i) + n0/(n_i+n0) tau2
The pooled quantile inside the bootstrap is not leave-one-out (negligible for N >= 200; documented).
"""
import numpy as np

S, H, ND, K0 = 8, 6, 56, 8


def _cq(X, p):
    """conformal order statistic ceil((n+1)p) along the last axis of sorted X (NaN sorted last; n = finite count);
    +inf if > n, NaN if n = 0."""
    n = np.isfinite(X).sum(-1)
    r = np.ceil((n + 1) * p - 1e-9).astype(np.int64)
    v = np.take_along_axis(X, np.clip(r - 1, 0, X.shape[-1] - 1)[..., None], -1)[..., 0]
    return np.where(n == 0, np.nan, np.where(r > n, np.inf, v))


def ha_rho(R, W, p, B=64, L=3, n0_days=7, seed=0, days=range(K0, ND)):
    rng = np.random.default_rng(seed)
    N = R.shape[1]
    rho = np.full((ND, N, S), np.nan)
    rhoi = np.full((ND, N, S), np.nan)
    tau2 = np.full((ND, S), np.nan)
    for k in days:
        lo = max(1, k - W)
        nd = k - lo
        nb = int(np.ceil(nd / L))
        starts = rng.integers(0, max(nd - L + 1, 1), (B, nb))
        dsel = (starts[:, :, None] + np.arange(L)[None, None]).reshape(B, -1)[:, :nd] % nd       # (B, nd)
        for s in range(S):
            X = R[lo:k, :, s, :]                                   # (nd, N, H)
            Xi = np.sort(X.transpose(1, 0, 2).reshape(N, -1), 1)
            qi = _cq(Xi, p)
            qg = _cq(np.sort(X.ravel()), p)
            Xb = X[dsel]                                           # (B, nd, N, H)
            Xbi = np.sort(Xb.transpose(0, 2, 1, 3).reshape(B, N, -1), -1)
            qib = _cq(Xbi, p)                                      # (B, N)
            qgb = _cq(np.sort(Xb.reshape(B, -1), -1), p)           # (B,)
            fin = np.isfinite(qib).all(0) & np.isfinite(qgb).all() & np.isfinite(X).all((0, 2))
            V = qib.var(0)
            C = ((qib - qib.mean(0)) * (qgb - qgb.mean())[:, None]).mean(0)
            D = (qib - qgb[:, None]).var(0)
            h2 = (qg - qi) ** 2 - D
            t2 = max(0.0, float(np.mean(h2[fin]))) if fin.sum() >= 2 else 0.0
            tau2[k, s] = t2
            num = V - C
            r1 = np.where(D + t2 > 0, num / np.maximum(D + t2, 1e-12), 1.0)
            ni = nd * H
            w0 = ni / (ni + n0_days * H)
            d2i = w0 * np.maximum(0, h2) + (1 - w0) * t2
            r2 = np.where(D + d2i > 0, num / np.maximum(D + d2i, 1e-12), 1.0)
            rho[k, :, s] = np.where(fin, np.clip(r1, 0, 1), 1.0)
            rhoi[k, :, s] = np.where(fin, np.clip(r2, 0, 1), 1.0)
    return rho, rhoi, tau2
