"""AdaptV reproduction check: this study's config-B full-panel rpool outputs on the dev windows vs the FM pilot's
P0FULL / P6FULL outputs (same caches, same code) -> results/tables/adaptv_full_repro.csv"""
import glob, os
import numpy as np
import pandas as pd
FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD = os.path.join(os.path.dirname(os.path.dirname(FLV)), 'foundation_model_adaptive_combination_pilot')
rows = []
for p in ('P0', 'P6'):
    for w in (2, 6):
        for f in sorted(glob.glob(os.path.join(FLV, 'results/cfgB/eval_pools', p, f'london_w{w}', '*', '*.npz'))):
            rel = os.path.relpath(f, os.path.join(FLV, 'results/cfgB/eval_pools', p))
            g = os.path.join(OLD, 'results/eval_pools_full', p + 'FULL', rel)
            if not os.path.exists(g):
                rows.append(dict(pool=p, file=rel, status='no reference')); continue
            a, b = np.load(f, allow_pickle=True), np.load(g, allow_pickle=True)
            mx = 0.0
            for k in set(a.files) & set(b.files):
                x, y = a[k], b[k]
                if x.dtype.kind in 'fc':
                    d = np.nanmax(np.abs(x - y)) if x.size and x.shape == y.shape else np.inf
                    mx = max(mx, float(d) if np.isfinite(d) or np.isnan(d) else np.inf)
                elif x.shape != y.shape or not (x == y).all():
                    mx = np.inf
            rows.append(dict(pool=p, file=rel, keys=len(a.files), keys_ref=len(b.files), max_abs_diff=mx))
df = pd.DataFrame(rows); os.makedirs(os.path.join(FLV, 'results/tables'), exist_ok=True)
df.to_csv(os.path.join(FLV, 'results/tables/adaptv_full_repro.csv'), index=False)
print(df.to_string()); print('max', df.max_abs_diff.max() if 'max_abs_diff' in df else None)
