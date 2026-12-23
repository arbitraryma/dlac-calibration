"""Rebuilt two-way global residuals (hcal.cell.adaptv_residuals path) vs rpool's stored per-day SSE, all pools/cells.
-> results/tables/adaptv_rebuild_check.csv"""
import glob, os, sys, itertools
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.dirname(HERE))
import rpool.core as core
for m in (7, 8, 9):
    core._SUPS.setdefault(m, [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)])
from rpool.core import Cum
from conformal.pointfc import tw_global_residuals, VS
rows = []
for p in ['P0', 'P3', 'P6', 'P2', 'P7']:
    for f in sorted(glob.glob(os.path.join(HERE, 'results/cache_pools', p, '*.npz'))):
        cell = os.path.basename(f)[:-4]
        cum = Cum(np.load(f, allow_pickle=True)['E'].astype(np.float64))
        for V in VS:
            g = np.load(os.path.join(HERE, 'results/eval_pools', p, cell, f'V{V}', 'fam_tw__global__cur.npz'))
            ab = eval(str(g['grid'][g['glob|choice'][0, 0]]))
            R = tw_global_residuals(cum, ab, V)
            mine = (R[:, 14:] ** 2).sum(2)
            ref = g['glob|sse_d'].astype(np.float64)
            rows.append(dict(pool=p, cell=cell, V=V, rel_sse=float(abs(mine.sum() - ref.sum()) / ref.sum()),
                             max_rel_hhday=float(np.max(np.abs(mine - ref) / np.maximum(ref, 1e-9)))))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv(os.path.join(HERE, 'results/tables/adaptv_rebuild_check.csv'), index=False)
print(df.groupby('pool')[['rel_sse', 'max_rel_hhday']].max())
