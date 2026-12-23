"""Test nMSE / nMAE of every single candidate in the singles caches (incl. seasonal naive, TimesFM median, Chronos-2
quantile-average proxy, N-HiTS all seeds and the no-temperature refits), per window and as geo-mean over windows.
  python scripts/fm_singles.py -> results/tables/singles_all.csv, singles_extra.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
rows = []
for ds, ws in CELLS.items():
    for w in ws:
        c = np.load(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
        Et = c['E'][:, 28 * 48:].astype(np.float64)
        for j, nm in enumerate(c['names']):
            e = Et[:, :, j]
            rows.append(dict(dataset=ds, window=w, model=str(nm), nmse=float(((e ** 2).mean(1) / c['tvar']).mean()),
                             nmae=float((np.abs(e).mean(1) / c['tmad']).mean()), bias=float(e.mean())))
d = pd.DataFrame(rows)
d.to_csv(os.path.join(HERE, 'results/tables/singles_all.csv'), index=False)
g = d.groupby(['dataset', 'model']).agg(nmse=('nmse', lambda x: float(np.exp(np.log(x).mean()))),
                                        nmae=('nmae', lambda x: float(np.exp(np.log(x).mean())))).reset_index()
lab = {'snaive:week': 'Seasonal naive (week)', 'snaive:day': 'Seasonal naive (day)',
       'fm:TimesFM-2.5 (median)': 'TimesFM-2.5 median', 'fm:Chronos-2 (quantile-average proxy)': 'Chronos-2 q-avg'}
x = g[g.model.isin(lab)].copy()
x['lab'] = x.model.map(lab)
x.to_csv(os.path.join(HERE, 'results/tables/singles_extra.csv'), index=False)
print(g.sort_values(['dataset', 'nmse']).to_string())
