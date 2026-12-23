"""SECONDARY full-London-panel run (EXPERIMENTAL_DESIGN.md §2): P0, P4, P5, P6 caches for all live London households in
w2 / w6 (no N-HiTS, which exists only for the 400-household sample). Reported separately from the 200-household subset.
  python scripts/fm_prepare_full.py -> results/cache_pools/<pool>FULL/london_w<k>.npz, configs/<pool>FULL.yaml
"""
import os, sys
import numpy as np
import yaml
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IBEX_RUN = os.path.join(os.path.dirname(os.path.dirname(HERE)), 'ibex_run')
sys.path.insert(0, os.path.join(HERE, 'scripts'))
from fm_prepare import P0, C2, TF, BASE  # noqa: E402

POOLS = {'P0FULL': P0, 'P4FULL': P0 + [C2], 'P5FULL': P0 + [TF], 'P6FULL': P0 + [C2, TF]}
for w in (2, 6):
    st1 = np.load(os.path.join(IBEX_RUN, f'results/candidates/london_w{w}.npz'), allow_pickle=True)
    ids = np.array([str(x) for x in st1['ids']])
    cols = {str(nm): st1['E'][:, :, j] for j, nm in enumerate(st1['names'])}
    for mdl, nm in (('chronos2', C2), ('timesfm25', TF)):
        f = np.load(os.path.join(HERE, 'results/fm_raw', f'{mdl}_london_w{w}_all.npz'), allow_pickle=True)
        assert (np.array([str(x) for x in f['ids']]) == ids).all() and np.isfinite(f['E']).all()
        assert np.abs(f['Z'][:, 28:].reshape(len(ids), -1).var(1) / st1['tvar'] - 1).max() < 1e-3
        cols[nm] = f['E']
    meta = {k: st1[k] for k in ('lab4', 'tvar', 'tmad', 'mean_load', 'sd_load', 'td', 't0', 'window', 'val_days', 'test_days')}
    for p, names in POOLS.items():
        os.makedirs(os.path.join(HERE, 'results/cache_pools', p), exist_ok=True)
        np.savez(os.path.join(HERE, 'results/cache_pools', p, f'london_w{w}.npz'),
                 E=np.stack([cols[n] for n in names], 2).astype(np.float32), ids=ids, names=np.array(names),
                 dataset='london', N_full=len(ids), **meta)
        cfg = dict(BASE, cache_dir=f'results/cache_pools/{p}', out_dir=f'results/eval_pools_full/{p}',
                   datasets={'london': dict(windows=[2, 6])})
        yaml.safe_dump(cfg, open(os.path.join(HERE, 'configs', f'{p}.yaml'), 'w'), sort_keys=False)
    print('london', w, len(ids))
