"""Matched-context sensitivity (secondary, run after the primary experiment): FM single-model test nMSE with 7 / 14 /
28 / 84 days of context, on the same households / origins. Uses the stage-1 tvar from the singles caches.
  python scripts/fm_context.py -> results/tables/context_sensitivity.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
NV, DAY = 28, 48
rows = []
for ds, ws in CELLS.items():
    for w in ws:
        s = np.load(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
        tvar, ids = s['tvar'].astype(float), np.asarray(s['ids']).astype(str)
        for m in ('chronos2', 'timesfm25'):
            for c in (7, 14, 28, 84):
                fn = os.path.join(HERE, 'results/fm_raw', f'{m}_{ds}_w{w}_pilot' + ('' if c == 84 else f'_ctx{c}') + '.npz')
                if not os.path.exists(fn):
                    continue
                f = np.load(fn, allow_pickle=True)
                assert (np.asarray(f['ids']).astype(str) == ids).all()
                N = len(ids)
                Zq = f['Zq'].reshape(N, -1, f['Zq'].shape[-1]).astype(np.float64)[:, NV * DAY:]
                Z = f['Z'].reshape(N, -1).astype(np.float64)[:, NV * DAY:]
                lv = [round(float(x), 2) for x in f['levels']]
                pts = {'point': Z - f['E'].reshape(N, -1)[:, NV * DAY:], 'alt': Z - f['E_alt'].reshape(N, -1)[:, NV * DAY:]}
                if m == 'chronos2':
                    pts['q-avg'] = Zq[..., [lv.index(round(0.05 * i, 2)) for i in range(1, 20)]].mean(-1)
                for k, P in pts.items():
                    e = Z - P
                    rows.append(dict(dataset=ds, window=w, model=m, point=k if not (m == 'chronos2' and k == 'alt') else None,
                                     ctx_days=c, nmse=float(((e ** 2).mean(1) / tvar).mean())))
d = pd.DataFrame(rows).dropna(subset=['point'])
d.to_csv(os.path.join(HERE, 'results/tables/context_sensitivity.csv'), index=False)
g = d.groupby(['dataset', 'model', 'point', 'ctx_days']).nmse.apply(lambda x: float(np.exp(np.log(x).mean()))).unstack()
print(g.round(4).to_string())
