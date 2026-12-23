"""Re-implementation of the ORIGINAL protocol of ../pilots/ibex_run/evaluate.py (eval_set) on top of rpool.core,
used (i) to verify the new pipeline against the stored full-scale results and (ii) as baselines M2/M3/M12-O/M13-O.

Original protocol for one V: base = nv - V; prequential origins k = base + ceil(V/2) .. nv-1 with history
[max(base, k - V), k); RA alpha and slot (a, b) chosen by the summed mean squared day error; then frozen.
Test day k uses [k - V, k). Cross-household target = LOO mean within the K = 4 profile cluster.
AdaptV: daily SSE/tvar of SlotRA-CV for the 7 days before each test day (pre-test days use history
[max(0, k - V), k)); per household the V with the smallest trailing sum is used.
"""
import numpy as np
from .core import Cum, DAY, norm_Q, simplex_qp, loo_group_mean

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
AB = [(a, b) for a in ALPHAS for b in ALPHAS if a + b <= 1 + 1e-9]


def _Q(cum, lo, hi):
    Qs, Qa = cum.Q(lo, hi)
    return norm_Q(Qa), norm_Q(Qs)


def w_ra(Qn, a, lab):
    return simplex_qp((1 - a) * Qn + a * loo_group_mean(Qn, lab)) if a > 0 else simplex_qp(Qn)


def w_slot(Qn, Qsn, ab, lab):
    a, b = ab
    mix = (1 - a - b) * Qsn
    if a > 0:
        mix = mix + a * Qn[:, None]
    if b > 0:
        mix = mix + b * loo_group_mean(Qsn, lab)
    return simplex_qp(mix)


def run_original(E, lab4, V, nv=28, nt=28, lookback=7, cum=None, store_w=False):
    cum = cum or Cum(E)
    N = cum.N
    base = nv - V
    cv_a = {a: 0.0 for a in ALPHAS}
    cv_ab = {ab: 0.0 for ab in AB}
    for k in range(base + int(np.ceil(V / 2)), nv):
        Qn, Qsn = _Q(cum, max(base, k - V), k)
        for a in ALPHAS:
            cv_a[a] += (cum.day_err(k, w_ra(Qn, a, lab4)) ** 2).mean()
        for ab in AB:
            cv_ab[ab] += (cum.day_err(k, w_slot(Qn, Qsn, ab, lab4)) ** 2).mean()
    acv = min(cv_a, key=cv_a.get)
    abcv = min(cv_ab, key=cv_ab.get)
    specs = {'SAP': lambda Qn, Qsn: w_ra(Qn, 0.0, lab4), 'RA-CV': lambda Qn, Qsn: w_ra(Qn, acv, lab4),
             'Slot-SAP': lambda Qn, Qsn: w_slot(Qn, Qsn, (0.0, 0.0), lab4),
             'SlotRA-CV': lambda Qn, Qsn: w_slot(Qn, Qsn, abcv, lab4)}
    sse_d = {m: np.zeros((N, lookback + nt)) for m in specs}      # days nv-lookback .. nv+nt-1
    sse_s = {m: np.zeros((N, cum.S)) for m in specs}
    sae_d = {m: np.zeros((N, lookback + nt)) for m in specs}
    W_t = np.zeros((N, nt, cum.S, E.shape[2]), np.float32) if store_w else None
    for j, k in enumerate(range(nv - lookback, nv + nt)):
        Qn, Qsn = _Q(cum, max(0, k - V), k)
        for m, f in specs.items():
            if k < nv and m != 'SlotRA-CV':
                continue
            Wk = f(Qn, Qsn)
            if store_w and m == 'SlotRA-CV' and k >= nv:
                W_t[:, k - nv] = Wk if Wk.ndim == 3 else Wk[:, None]
            e = cum.day_err(k, Wk)
            sse_d[m][:, j] = (e ** 2).sum(1)
            sae_d[m][:, j] = np.abs(e).sum(1)
            if k >= nv:
                sse_s[m] += (e.reshape(N, cum.S, -1) ** 2).sum(2)
    return dict(acv=acv, abcv=abcv, sse_d=sse_d, sae_d=sae_d, sse_s=sse_s, lookback=lookback, W_t=W_t)


def adaptive_v(daily, lookback=7, nt=28):
    """daily: {V: (N, lookback + nt) daily SSE} -> chosen series (N, nt) daily SSE and choice (N, nt)."""
    Vs = sorted(daily)
    D = np.stack([daily[V] for V in Vs])                        # (nV, N, lookback + nt)
    out = np.zeros(D.shape[1:2] + (nt,))
    choice = np.zeros((D.shape[1], nt), int)
    for i in range(nt):
        pick = np.argmin(D[:, :, i:i + lookback].sum(2), 0)
        out[:, i] = D[pick, np.arange(D.shape[1]), lookback + i]
        choice[:, i] = np.array(Vs)[pick]
    return out, choice
