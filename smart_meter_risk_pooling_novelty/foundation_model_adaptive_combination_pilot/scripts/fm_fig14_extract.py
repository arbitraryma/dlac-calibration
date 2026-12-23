"""Data for Fig. 14 (representative households). Selection rule fixed before looking at any trace: in the second
window of each dataset, the households at the 10th / 50th / 90th percentile of log(nMSE AdaptV(P6) / AdaptV(P0)),
plus the household with the largest mean total FM weight in P6. For each: the first 7 test days of truth, Chronos-2
median, TimesFM-2.5 mean head, AdaptV(P0), AdaptV(P6) (kWh), and Chronos-2 raw / raw+B 90 % bounds (W = 14).
  python scripts/fm_fig14_extract.py  (pilot dir, on IBEX after the UQ jobs) -> results/tables/fig14_data.npz (small)
"""
import os, pickle, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd

NV, DAY, ND = 28, 48, 7
TAB = os.path.join(HERE, 'results', 'tables')
g = pd.read_csv(os.path.join(TAB, 'diag_hh_gain_P6_vs_P0.csv.gz'), dtype={'id': str})
out = {}
for ds, w in (('london', 6), ('ausgrid', 6)):
    d = g[(g.dataset == ds) & (g.window == w)].sort_values('logratio').reset_index(drop=True)
    pick = {f'p{q}': d.iloc[int(round(q / 100 * (len(d) - 1)))].id for q in (10, 50, 90)}
    pick['maxFM'] = d.loc[d.hh_weight.idxmax()].id
    fm = {m: np.load(os.path.join(HERE, 'results/fm_raw', f'{m}_{ds}_w{w}_pilot.npz'), allow_pickle=True)
          for m in ('chronos2', 'timesfm25')}
    c = fm['chronos2']
    ids = np.asarray(c['ids']).astype(str)
    mu, sd = c['mean_load'].astype(float), c['sd_load'].astype(float) + 1e-6
    N = len(ids)
    uq = pickle.load(open(os.path.join(HERE, 'results/uq_raw', f'{ds}_w{w}.pkl'), 'rb'))
    bt = uq['native'][('chronos2', 14)]['diag'][('raw', 0.9)]['bounds_test']
    dg = {p: np.load(os.path.join(HERE, 'results/diag_raw', f'{p}_{ds}_w{w}.npz'), allow_pickle=True) for p in ('P0', 'P6')}
    for tag, hid in pick.items():
        i = int(np.where(ids == hid)[0][0])
        Z = c['Z'].reshape(N, -1)[i, NV * DAY:(NV + ND) * DAY].astype(float)
        yc = Z - c['E'].reshape(N, -1)[i, NV * DAY:(NV + ND) * DAY]
        yt = Z - fm['timesfm25']['E'].reshape(N, -1)[i, NV * DAY:(NV + ND) * DAY]
        ya = {p: Z - dg[p]['e_adapt'].reshape(N, -1)[i, :ND * DAY] for p in dg}
        assert np.array_equal(np.asarray(dg['P6']['ids']).astype(str), ids)
        kwh = lambda z: mu[i] + sd[i] * np.asarray(z, float)
        rec = dict(truth=kwh(Z), chronos=kwh(yc), timesfm=kwh(yt), adapt_P0=kwh(ya['P0']), adapt_P6=kwh(ya['P6']))
        for k in ('base', 'B'):
            lo, hi = (x[:ND, i].astype(float).reshape(-1) for x in bt[k])      # (28, N, S, H) residual bounds
            rec[f'raw_lo' if k == 'base' else 'rawB_lo'] = kwh(yc + lo)
            rec[f'raw_hi' if k == 'base' else 'rawB_hi'] = kwh(yc + hi)
        row = d[d.id == hid].iloc[0]
        for k, v in rec.items():
            out[f'{ds}|{tag}|{k}'] = v.astype(np.float32)
        out[f'{ds}|{tag}|meta'] = np.array([hid, f'{np.exp(row.logratio):.3f}', f'{row.hh_weight:.2f}'])
np.savez_compressed(os.path.join(TAB, 'fig14_data.npz'), **out)
print('ok', len(out))
