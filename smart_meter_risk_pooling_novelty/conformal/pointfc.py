"""Point-forecast residuals e = y - yhat (N, 56, 48) for the conformal pilot (docs/conformal/00_PILOT_PLAN.md §2).

PF1: AdaptV two-way global, reconstructed with the confirmatory run's frozen (a, b) per (window, V); two-way global
     at each V for days 1..55 (history [max(0, k - V), k)); AdaptV picks per household and day the V with the smallest
     SSE over days [max(1, k - 7), k) (identical to the confirmatory run for k >= 21); day 1 uses V = 7.
PF2: single candidate gbmG (lgbm:Global, column 2 of the primary set).
The cached candidate errors are y - forecast, so the combined residual is sum_m w_m E_m.
"""
import numpy as np
from rpool.core import Cum, DAY, norm_Q, simplex_qp, loo_group_mean

VS = [3, 7, 14, 28]
LB = 7
ND = 56


def tw_global_residuals(cum, ab, V):
    N = cum.N
    glob = np.zeros(N, int)
    a, b = float(ab[0]), float(ab[1])
    R = np.full((N, ND, DAY), np.nan)
    for k in range(1, ND):
        Qs, Qa = cum.Q(max(0, k - V), k)
        Qs, Qa = norm_Q(Qs), norm_Q(Qa)
        mix = (1 - a - b) * Qs                      # same expression order as rpool.experiment.two_way_grid
        if a > 0:
            mix = mix + a * Qa[:, None]
        if b > 0:
            mix = mix + b * loo_group_mean(Qs, glob)
        R[:, k] = cum.day_err(k, simplex_qp(mix))
    return R


def adaptv(Rs):
    """Rs: list over VS of (N, 56, 48) -> AdaptV residuals (N, 56, 48), choice index (N, 56)."""
    sse = np.stack([np.nansum(R ** 2, 2) for R in Rs])          # (nV, N, 56)
    N = Rs[0].shape[0]
    out = np.full_like(Rs[0], np.nan)
    ch = np.full((N, ND), -1)
    for k in range(1, ND):
        pick = np.full(N, VS.index(7)) if k == 1 else np.argmin(sse[:, :, max(1, k - LB):k].sum(2), 0)
        out[:, k] = np.stack(Rs)[pick, np.arange(N), k]
        ch[:, k] = pick
    return out, ch


def build(cache_path, choices, ds, w):
    d = np.load(cache_path, allow_pickle=True)
    E = d['E'].astype(np.float64)
    cum = Cum(E)
    Rs = [tw_global_residuals(cum, choices[f'{ds}_w{w}_V{V}|ab'], V) for V in VS]
    pf1, ch = adaptv(Rs)
    pf2 = E[:, :, 2].reshape(len(E), ND, DAY).copy()
    pf2[:, 0] = np.nan                                          # day 0 excluded for both forecasts
    return dict(pf1=pf1, pf2=pf2, Rs=Rs, choice=ch, lab4=d['lab4'], tvar=d['tvar'].astype(float),
                tmad=d['tmad'].astype(float))
