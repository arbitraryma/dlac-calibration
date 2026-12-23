"""State features for conformal pilot 02 (docs/conformal/02_PILOT2_PLAN.md §3).

Per (window): y (standardised exactly as stage 1), AdaptV slot weights of the chosen V per day (PF1 state),
slot-mean temperature and the weekend/holiday flag per day. All arrays cover days 0..55 of the window (validation
day 0 .. test day 27); day 0 has no forecast.
"""
import os, sys
import numpy as np
from rpool.core import Cum, DAY, norm_Q, simplex_qp, loo_group_mean
from .pointfc import VS, ND

S = 8
IBEX_RUN = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'pilots', 'ibex_run')
DATA = {'london': ('data/lcl2013.npz', 'data/lcl2013_temp.npy', 'data/uk_bank_holidays.csv'),
        'ausgrid': ('data/aus2012.npz', 'data/aus2012_temp.npy', 'data/nsw_holidays_2012_13.csv')}
if os.environ.get('MOE_CONFIRM_DATA') == 'y2':          # confirmatory replication (06_MOE_CONFIRMATORY_PLAN.md)
    DATA = {'london': ('data/lcl2012.npz', 'data/lcl2012_temp.npy', 'data/uk_bank_holidays.csv'),
            'ausgrid': ('data/aus2011.npz', 'data/aus2011_temp.npy', 'data/nsw_holidays_2011_12.csv')}


def tw_global_weights(cum, ab, V):
    """slot weights (N, 56, S, M) of two-way global at V with frozen (a, b) (same code as pointfc)."""
    N = cum.N
    glob = np.zeros(N, int)
    a, b = float(ab[0]), float(ab[1])
    out = np.full((N, ND, S, cum.E.shape[2]), np.nan, np.float32)
    for k in range(1, ND):
        Qs, Qa = cum.Q(max(0, k - V), k)
        Qs, Qa = norm_Q(Qs), norm_Q(Qa)
        mix = (1 - a - b) * Qs
        if a > 0:
            mix = mix + a * Qa[:, None]
        if b > 0:
            mix = mix + b * loo_group_mean(Qs, glob)
        out[:, k] = simplex_qp(mix)
    return out


def build_states(cache_path, choices, points, ds, w):
    sys.path.insert(0, IBEX_RUN)
    from common import load, standardise
    d = np.load(cache_path, allow_pickle=True)
    E = d['E'].astype(np.float64)
    ids = [str(x) for x in d['ids']]
    td = int(d['td'])
    cwd = os.getcwd()
    os.chdir(IBEX_RUN)
    try:
        Y, ids_all, temp, off, dow, t0 = load(*DATA[ds])
    finally:
        os.chdir(cwd)
    pos = {str(k): i for i, k in enumerate(ids_all)}
    Y = Y[[pos[i] for i in ids]]
    ts = td * DAY
    v0 = ts - 28 * DAY
    tr0 = v0 - 84 * DAY
    Z = standardise(Y, slice(tr0, v0))[:, v0:ts + 28 * DAY].reshape(len(ids), ND, DAY)
    tvar_chk = float(np.max(np.abs(Z[:, 28:].reshape(len(ids), -1).var(1) - d['tvar']) / d['tvar']))
    cum = Cum(E)
    Ws = np.stack([tw_global_weights(cum, choices[f'{ds}_w{w}_V{V}|ab'], V) for V in VS])   # (nV, N, 56, S, M)
    ch = points['choice']                                                                    # (N, 56) V index
    Wa = Ws[np.clip(ch, 0, None), np.arange(len(ids))[:, None], np.arange(ND)[None]]          # (N, 56, S, M)
    Wa[:, 0] = np.nan
    Vonehot = np.zeros((len(ids), ND, len(VS)), np.float32)
    Vonehot[np.arange(len(ids))[:, None], np.arange(ND)[None], np.clip(ch, 0, None)] = 1
    Vonehot[:, 0] = np.nan
    tday = temp[v0:ts + 28 * DAY].reshape(ND, S, DAY // S).mean(2)                          # (56, S)
    offd = off[v0:ts + 28 * DAY].reshape(ND, DAY)[:, 0]                                       # (56,)
    return dict(Z=Z.astype(np.float32), W=Wa.astype(np.float32), Vonehot=Vonehot, temp=tday.astype(np.float32),
                off=offd.astype(np.float32), tvar_maxrel=tvar_chk)
