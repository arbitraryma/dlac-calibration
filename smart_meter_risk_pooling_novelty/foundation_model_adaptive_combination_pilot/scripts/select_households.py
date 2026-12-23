"""Reproducible stratified 200-household London subsample of the 400 N-HiTS pilot households, on TRAINING-WINDOW
(w2) characteristics only (EXPERIMENTAL_DESIGN.md §2). Also writes the Ausgrid evaluation ids (all eligible) and
training-only household characteristics for every evaluation household and window (used in the heterogeneity
analysis).  Run from the pilot directory:  python scripts/select_households.py
"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
sys.path.insert(0, IBEX_RUN)
from common import load_config, load, test_days, live_mask, DAY  # noqa: E402

SEED = 20261209
N_LON = 200
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}


def window_slices(cfg, w):
    W = cfg['windows']
    td = test_days(cfg)[w]
    ts = td * DAY
    v0 = ts - W['val_days'] * DAY
    tr0 = v0 - W['train_days'] * DAY
    return td, tr0, v0, ts, ts + W['test_days'] * DAY


def characteristics(Ytr):
    """training-window-only household characteristics (kWh series (N, 84*48))."""
    N = len(Ytr)
    m = Ytr.mean(1)
    sd = Ytr.std(1)
    z = (Ytr - m[:, None]) / (sd[:, None] + 1e-9)
    acf = lambda L: (z[:, L:] * z[:, :-L]).mean(1)
    wk = Ytr.reshape(N, -1, 7 * DAY)                         # 12 weeks
    prof = wk.mean(1, keepdims=True)
    r2w = 1 - ((wk - prof) ** 2).mean((1, 2)) / np.maximum(Ytr.var(1), 1e-12)
    offgrid = (np.abs(np.round(Ytr * 1000) - Ytr * 1000) > 1e-3).mean(1)   # interpolated readings (proxy)
    return pd.DataFrame(dict(mean_load=m, cv=sd / np.maximum(m, 1e-9), acf48=acf(DAY), acf336=acf(7 * DAY),
                             irregularity=1 - r2w, zero_share=(Ytr <= 1e-6).mean(1), offgrid_share=offgrid))


def main():
    os.chdir(IBEX_RUN)
    cfg = load_config('config.yaml')
    out = os.path.join(HERE, 'results')
    os.makedirs(out, exist_ok=True)
    rows = []
    for ds, ws in CELLS.items():
        dc = cfg['datasets'][ds]
        Y, ids, temp, off, dow, t0 = load(dc['npz'], dc['temp'], dc['hol'])
        ids = np.array([str(x) for x in ids])
        for w in ws:
            td, tr0, v0, ts, c1 = window_slices(cfg, w)
            keep = live_mask(Y, [slice(tr0, v0), slice(v0, ts), slice(ts, c1)])
            st1 = np.load(f'results/candidates/{ds}_w{w}.npz', allow_pickle=True)
            ids1 = np.array([str(x) for x in st1['ids']])
            assert (ids1 == ids[keep]).all(), 'live mask / stage-1 order mismatch'
            ch = characteristics(Y[keep][:, tr0:v0].astype(np.float64))
            ch.insert(0, 'id', ids1); ch.insert(0, 'window', w); ch.insert(0, 'dataset', ds)
            for K in (2, 4, 8):
                ch[f'lab{K}'] = st1[f'lab{K}']
            rows.append(ch)
    ch = pd.concat(rows, ignore_index=True)
    # ---- London stratified subsample of the 400 N-HiTS pilot households, strata from w2 training data only
    pilot = np.array([str(x) for x in np.load(os.path.join(NOV, 'results/cache/london_w2.npz'), allow_pickle=True)['ids']])
    pilot6 = np.array([str(x) for x in np.load(os.path.join(NOV, 'results/cache/london_w6.npz'), allow_pickle=True)['ids']])
    assert set(pilot) == set(pilot6) and len(pilot) == 400
    c2 = ch[(ch.dataset == 'london') & (ch.window == 2)].set_index('id').loc[pilot].reset_index()
    c2['mterc'] = pd.qcut(c2.mean_load, 3, labels=False)
    c2['cvhalf'] = pd.qcut(c2.cv, 2, labels=False)
    c2['stratum'] = c2.lab4.astype(str) + '_' + c2.mterc.astype(str) + '_' + c2.cvhalf.astype(str)
    size = c2.stratum.value_counts().sort_index()
    quota = size * N_LON / len(c2)
    alloc = np.floor(quota).astype(int)
    rem = (quota - alloc).sort_values(ascending=False, kind='mergesort')
    for s in rem.index[:N_LON - alloc.sum()]:
        alloc[s] += 1
    rng = np.random.default_rng(SEED)
    pick = []
    for s in size.index:
        members = np.sort(c2.loc[c2.stratum == s, 'id'].values)
        pick += list(rng.choice(members, alloc[s], replace=False))
    pick = np.sort(np.array(pick))
    assert len(pick) == N_LON
    sel = c2.set_index('id').loc[pick].reset_index()[['id', 'stratum', 'lab4', 'mean_load', 'cv', 'offgrid_share']]
    sel.to_csv(os.path.join(out, 'selected_households_london.csv'), index=False)
    bal = pd.DataFrame({'pool400': c2[['mean_load', 'cv', 'acf48', 'acf336', 'irregularity', 'offgrid_share']].mean(),
                        'selected200': c2.set_index('id').loc[pick][['mean_load', 'cv', 'acf48', 'acf336',
                                                                      'irregularity', 'offgrid_share']].mean()})
    bal.to_csv(os.path.join(out, 'tables', 'selection_balance_london.csv'))
    print(bal)
    # ---- Ausgrid: all eligible per window
    for w in CELLS['ausgrid']:
        a = ch[(ch.dataset == 'ausgrid') & (ch.window == w)]
        pd.DataFrame({'id': a.id.values}).to_csv(os.path.join(out, f'selected_households_ausgrid_w{w}.csv'), index=False)
    ch.to_csv(os.path.join(out, 'household_characteristics_all.csv'), index=False)
    print('london selected', len(pick), 'strata', len(size))


if __name__ == '__main__':
    main()
