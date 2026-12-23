"""POST-HOC (not preregistered) paired comparisons for single-model point variants that are not pool candidates:
Chronos-2 quantile-average proxy and TimesFM-2.5 median, vs AdaptV(P0) / AdaptV(P6) / the preregistered FM points.
Same moving-block bootstrap and the same block indices as fm_summarize.py (rng seeded 20261209, drawn in the same
cell order). EXPLORATORY.
  python scripts/fm_extra_comparisons.py   (pilot dir, rpool env; needs results/cache_pools + results/diag_raw)
-> results/tables/comparisons_posthoc.csv
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
sys.path.insert(0, NOV); sys.path.insert(0, os.path.join(NOV, 'scripts'))
import numpy as np
import pandas as pd
from summarize import block_idx, NV, NT, DAY

CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
CACHE, DIAG, TAB = (os.path.join(HERE, 'results', x) for x in ('cache_pools', 'diag_raw', 'tables'))
QA, TFM = 'fm:Chronos-2 (quantile-average proxy)', 'fm:TimesFM-2.5 (median)'
C2, TF = 'fm:Chronos-2', 'fm:TimesFM-2.5'


def daily(e, tvar):                       # e (N, NT*DAY) -> per-test-day contribution to mean household nMSE
    e = e.reshape(len(e), NT, DAY)
    return ((e ** 2).sum(2) / tvar[:, None]).sum(0) / (NT * DAY) / len(tvar)


def hh(e, tvar):
    return (e.reshape(len(e), -1) ** 2).mean(1) / tvar


comps = [('Chronos-2 q-avg vs AdaptV(P6)', QA, 'P6'), ('Chronos-2 q-avg vs AdaptV(P0)', QA, 'P0'),
         ('Chronos-2 q-avg vs TimesFM-2.5 (mean head)', QA, TF), ('Chronos-2 q-avg vs Chronos-2 median', QA, C2),
         ('TimesFM-2.5 median vs TimesFM-2.5 (mean head)', TFM, TF), ('TimesFM-2.5 (mean head) vs AdaptV(P6)', TF, 'P6'),
         ('Chronos-2 median vs AdaptV(P6)', C2, 'P6')]
rng = np.random.default_rng(20261209)
store = {}
for ds, ws in CELLS.items():
    for w in ws:
        idx = block_idx(rng)
        c = np.load(os.path.join(CACHE, f'singles_{ds}_w{w}.npz'), allow_pickle=True)
        names = [str(x) for x in c['names']]
        tvar = c['tvar'].astype(np.float64)
        ser = {nm: c['E'][:, NV * DAY:, j].astype(np.float64) for j, nm in enumerate(names) if nm in (QA, TFM, C2, TF)}
        for p in ('P0', 'P6'):
            d = np.load(os.path.join(DIAG, f'{p}_{ds}_w{w}.npz'), allow_pickle=True)
            assert np.array_equal(np.asarray(d['ids']).astype(str), np.asarray(c['ids']).astype(str))
            ser[p] = d['e_adapt'].astype(np.float64).reshape(len(tvar), -1)
        store[(ds, w)] = (idx, {k: (daily(v, tvar), hh(v, tvar)) for k, v in ser.items()})
res = []
for lab, a, b in comps:
    for ds, ws in CELLS.items():
        lr, lb, wh, wd = [], [], [], []
        for w in ws:
            idx, s = store[(ds, w)]
            (da, ha), (db, hb) = s[a], s[b]
            lr.append(np.log(da.sum() / db.sum())); lb.append(np.log(da[idx].sum(1) / db[idx].sum(1)))
            wh.append((ha < hb).mean()); wd.append((da < db).mean())
        bt = np.mean(lb, 0)
        res.append(dict(comparison=lab, dataset=ds, ratio=float(np.exp(np.mean(lr))),
                        lo=float(np.exp(np.quantile(bt, 0.025))), hi=float(np.exp(np.quantile(bt, 0.975))),
                        ratio_w_first=float(np.exp(lr[0])), ratio_w_second=float(np.exp(lr[1])),
                        hh_win_rate=float(np.mean(wh)), date_win_rate=float(np.mean(wd)), posthoc=True))
pd.DataFrame(res).to_csv(os.path.join(TAB, 'comparisons_posthoc.csv'), index=False)
print(pd.DataFrame(res).round(4).to_string())
