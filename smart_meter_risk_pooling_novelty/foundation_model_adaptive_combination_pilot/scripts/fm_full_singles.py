"""Full London panel (secondary): single-model test nMSE + paired block-bootstrap CIs of the FMs vs the existing
candidates, from the P6FULL caches (all London households with complete data; same windows / origins). EXPLORATORY.
  python scripts/fm_full_singles.py -> results/tables_full/singles_full.csv, singles_full_comparisons.csv
"""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
sys.path.insert(0, NOV); sys.path.insert(0, os.path.join(NOV, 'scripts'))
import numpy as np
import pandas as pd
from summarize import block_idx, NV, NT, DAY

OUT = os.path.join(HERE, 'results', 'tables_full'); os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261209)
rows, D, sel = [], {}, {}
for w in (2, 6):
    idx = block_idx(rng)
    c = np.load(os.path.join(HERE, 'results/cache_pools/P6FULL', f'london_w{w}.npz'), allow_pickle=True)
    names = [str(x) for x in c['names']]
    tvar = c['tvar'].astype(np.float64)
    pil = set(pd.read_csv(os.path.join(HERE, 'results/selected_households_london.csv'), dtype=str).iloc[:, 0])
    ids = np.asarray(c['ids']).astype(str)
    sub = np.array([i in pil for i in ids])
    for j, nm in enumerate(names):
        e = c['E'][:, NV * DAY:, j].astype(np.float64).reshape(len(ids), NT, DAY)
        hh = (e ** 2).mean((1, 2)) / tvar
        D[(w, nm)] = ((e ** 2).sum(2) / tvar[:, None]).sum(0) / (NT * DAY) / len(tvar)
        D[(w, nm, 'hh')] = hh
        rows.append(dict(window=w, model=nm, N=len(ids), nmse=hh.mean(), nmse_pilot_subset=hh[sub].mean(), n_pilot=int(sub.sum())))
    D[(w, 'idx')] = idx
s = pd.DataFrame(rows); s.to_csv(os.path.join(OUT, 'singles_full.csv'), index=False)
gm = s.groupby('model')[['nmse', 'nmse_pilot_subset']].apply(lambda x: np.exp(np.log(x).mean())).sort_values('nmse')
print(s.groupby('model').N.first()); print(gm.round(4))
res = []
for a in ('fm:TimesFM-2.5', 'fm:Chronos-2'):
    for b in [n for n in names if not n.startswith('fm:')] + (['fm:Chronos-2'] if a == 'fm:TimesFM-2.5' else []):
        lr = [np.log(D[(w, a)].sum() / D[(w, b)].sum()) for w in (2, 6)]
        bt = np.mean([np.log(D[(w, a)][D[(w, 'idx')]].sum(1) / D[(w, b)][D[(w, 'idx')]].sum(1)) for w in (2, 6)], 0)
        res.append(dict(comparison=f'{a} vs {b}', ratio=float(np.exp(np.mean(lr))), lo=float(np.exp(np.quantile(bt, .025))),
                        hi=float(np.exp(np.quantile(bt, .975))),
                        hh_win_rate=float(np.mean([(D[(w, a, 'hh')] < D[(w, b, 'hh')]).mean() for w in (2, 6)]))))
r = pd.DataFrame(res); r.to_csv(os.path.join(OUT, 'singles_full_comparisons.csv'), index=False); print(r.round(4).to_string())
