"""Stage 1 equivalence: compare the parallel-engine reruns of original 200-household tasks (results/equiv) with the
stored outputs of the final validation (results/raw, results/fv). Every array key, every selected hyperparameter.
  python full_london_validation/scripts/flv_equiv_check.py -> full_london_validation/results/tables/equivalence.csv
"""
import glob, json, os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)
EQ = os.path.join(FLV, 'results', 'equiv')
rows = []
for sub in ('raw', 'fv'):
    for f in sorted(glob.glob(os.path.join(EQ, sub, '*', '*.npz'))):
        cell, tag = f.split(os.sep)[-2], os.path.basename(f)[:-4]
        ref_f = os.path.join(HERE, 'results', sub, cell, tag + '.npz')
        a, b = np.load(f), np.load(ref_f)
        ka, kb = set(a.files), set(b.files)
        worst, worst_key, nonexact = 0.0, '', 0
        for k in sorted(ka & kb):
            x, y = np.asarray(a[k], float), np.asarray(b[k], float)
            if x.shape != y.shape:
                worst, worst_key = np.inf, k + ' (shape)'
                continue
            fin = np.isfinite(x) & np.isfinite(y)
            if not (np.isfinite(x) == np.isfinite(y)).all() or not (x[~fin] == y[~fin]).all():
                worst, worst_key = np.inf, k + ' (nonfinite pattern)'
                continue
            d = np.abs(x[fin] - y[fin]) / np.maximum(np.abs(y[fin]), 1e-12)
            if d.size and d.max() > 0:
                nonexact += 1
            if d.size and d.max() > worst:
                worst, worst_key = float(d.max()), k
        ja = json.load(open(f[:-4] + '.json'))
        jb = json.load(open(ref_f[:-4] + '.json'))
        keys = ['W', 'eta', 'loc', 'M05_gamma', 'M06_lr_k', 'M10_kappa', 'M11_kappa', 'PPval_rho', 'M16_gamma',
                'deff', 'PIDSC_lr_k', 'fit_coef']
        diffs = []
        for k in keys:
            if k in ja or k in jb:
                va, vb = ja.get(k), jb.get(k)
                if k == 'loc' and va and vb:
                    va = {m: v['choice'] for m, v in va.items()}; vb = {m: v['choice'] for m, v in vb.items()}
                if json.dumps(va, sort_keys=True, default=str) != json.dumps(vb, sort_keys=True, default=str):
                    diffs.append(k)
        rows.append(dict(stage=sub, cell=cell, task=tag, keys_new=len(ka), keys_ref=len(kb),
                         keys_only_new=';'.join(sorted(ka - kb)), keys_only_ref=';'.join(sorted(kb - ka)),
                         max_rel_diff=worst, worst_key=worst_key, n_keys_not_bitwise=nonexact,
                         choice_diffs=';'.join(diffs),
                         seconds_new=ja.get('seconds', ja.get('seconds_total')),
                         seconds_ref=jb.get('seconds', jb.get('seconds_total'))))
df = pd.DataFrame(rows)
od = os.path.join(FLV, 'results', 'tables'); os.makedirs(od, exist_ok=True)
df.to_csv(os.path.join(od, 'equivalence.csv'), index=False)
print(df.to_string())
