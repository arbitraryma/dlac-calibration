"""Caches + rpool configs for the lgbm-only and all-10 candidate sets (docs/10_SBOA_META_PREREG.md §5), from the
COMPLETED stage-1 files of one year set (read-only). Same households and fields as scripts/prepare.py (all live
households, no sampling).
  python scripts/sboa_prepare.py --year expl
"""
import argparse, os, sys
import numpy as np
import yaml

STAGE1 = {'expl': '/ibex/user/USER/ra_ms_sap/ibex_run/results/candidates',
          'conf': '/ibex/user/USER/ra_ms_sap_y2/ibex_run/results/candidates'}
SETS = {'lgbm5': [5, 6, 7, 8, 9], 'all10': list(range(10))}
ap = argparse.ArgumentParser()
ap.add_argument('--year', required=True, choices=list(STAGE1))
a = ap.parse_args()
os.makedirs('configs/sboa', exist_ok=True)
for st, cols in SETS.items():
    cdir = f'results/sboa/{a.year}/cache/{st}'
    os.makedirs(cdir, exist_ok=True)
    for ds in ('london', 'ausgrid'):
        for w in range(8):
            d = np.load(os.path.join(STAGE1[a.year], f'{ds}_w{w}.npz'), allow_pickle=True)
            names = [str(x) for x in d['names']]
            ids = np.array([str(x) for x in d['ids']])
            np.savez(os.path.join(cdir, f'{ds}_w{w}.npz'), E=d['E'][:, :, cols].astype(np.float32), ids=ids,
                     names=np.array([names[c] for c in cols]), lab4=d['lab4'], tvar=d['tvar'], tmad=d['tmad'],
                     mean_load=d['mean_load'], sd_load=d['sd_load'], td=d['td'], t0=d['t0'], window=w, dataset=ds,
                     val_days=d['val_days'], test_days=d['test_days'], N_full=len(ids))
            print(a.year, st, ds, w, len(ids), flush=True)
    cfg = dict(cache_dir=cdir, out_dir=f'results/sboa/{a.year}/rpool/{st}', candidate_cols=cols,
               datasets={'london': {'windows': list(range(8))}, 'ausgrid': {'windows': list(range(8))}},
               V_grid=[3, 7, 14, 28], family_chunk=12, families_subset=['tw|global|cur'], save_weights=True,
               vfree_opts=dict(fgc_static=False, ewa=False, online=True, orig_weights=True))
    yaml.safe_dump(cfg, open(f'configs/sboa/{a.year}_{st}.yaml', 'w'), sort_keys=False)
