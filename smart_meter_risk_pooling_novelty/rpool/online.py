"""MLPoly and BOA online aggregation, copied UNCHANGED (functions _rounds, online_aggregate) from
pilots/ibex_run/extra_baselines.py (numpy port of the logic of R package opera; one round = one day, delayed
feedback, gradient trick, parameter-free). `run_online_confirm` wraps them for rpool output format."""
import numpy as np
from .core import DAY

def _rounds(E, n_days, S):
    """E (N, n_days*48, M) -> per-round expert errors (B, n_days, n_in_round, M) with B = N (S=1) or N*S."""
    N, _, M = E.shape
    Er = E.reshape(N, n_days, S, DAY // S, M)
    return np.ascontiguousarray(Er.transpose(0, 2, 1, 3, 4)).reshape(N * S, n_days, DAY // S, M)


def online_aggregate(R, method, par):
    """R: (B, D, n, M) per-round expert errors. Weights for round d use rounds < d only.
    Returns combined errors (B, D, n) and weights (B, D, M)."""
    B, D, n, M = R.shape
    W = np.zeros((B, D, M))
    out = np.zeros((B, D, n))
    w = np.full((B, M), 1.0 / M)
    L = np.zeros((B, M))                  # EWA: cumulative mean squared loss
    Rc = np.zeros((B, M))                 # ML-Poly: cumulative regret
    sq = np.zeros((B, M))                 # ML-Poly / BOA: cumulative squared regret
    Rreg = np.zeros((B, M))               # BOA: regularised cumulative regret
    Bmax = np.zeros((B, M))
    eta_boa = np.full((B, M), np.inf)
    for d in range(D):
        W[:, d] = w
        e = R[:, d]                                       # (B, n, M)
        ec = np.einsum('bnm,bm->bn', e, w)
        out[:, d] = ec
        if method in ('EWA', 'FixedShare'):
            eta = par['eta']
            if method == 'EWA':
                L += (e ** 2).mean(1)
                z = -eta * L
                w = np.exp(z - z.max(1, keepdims=True))
                w /= w.sum(1, keepdims=True)
            else:
                z = np.log(np.maximum(w, 1e-300)) - eta * (e ** 2).mean(1)
                v = np.exp(z - z.max(1, keepdims=True))
                v /= v.sum(1, keepdims=True)
                w = par['alpha'] / M + (1 - par['alpha']) * v
        else:
            # gradient trick: linearised squared loss, instantaneous regret r_m = -2 e_c (e_m - e_c), summed over the round
            r = (-2.0 * ec[:, :, None] * (e - ec[:, :, None])).sum(1)
            sq += r ** 2
            if method == 'MLPoly':
                Rc += r
                eta = 1.0 / np.maximum(sq, 1e-300)
                v = eta * np.maximum(Rc, 0)
                s = v.sum(1, keepdims=True)
                w = np.where(s > 0, v / np.where(s > 0, s, 1), 1.0 / M)
            else:                                          # BOA
                Rreg += r - np.where(np.isfinite(eta_boa), eta_boa, 0.0) * r ** 2
                Bmax = np.maximum(Bmax, np.abs(r))
                eta_boa = np.minimum(1.0 / (2 * np.maximum(Bmax, 1e-300)), np.sqrt(np.log(M) / np.maximum(sq, 1e-300)))
                z = np.log(eta_boa) + eta_boa * Rreg
                w = np.exp(z - z.max(1, keepdims=True))
                w /= w.sum(1, keepdims=True)
    return out, W



def run_online_confirm(E, S, method):
    """E (N, 56*48, M) -> combined errors (N, 56, 48) for all days and daily weights (N, 56, S, M).
    Aggregation starts on validation day 0 with equal weights; parameter-free (no tuning)."""
    N, n, M = E.shape
    D = n // DAY
    R = _rounds(E, D, S)                                     # (N*S, D, 48/S, M)
    out, W = online_aggregate(R, method, {})
    err = out.reshape(N, S, D, DAY // S).transpose(0, 2, 1, 3).reshape(N, D, DAY)
    Wd = W.reshape(N, S, D, M).transpose(0, 2, 1, 3)
    return err, Wd
