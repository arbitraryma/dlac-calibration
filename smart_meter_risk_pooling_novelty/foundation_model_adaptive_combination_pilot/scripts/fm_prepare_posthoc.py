"""POST-HOC pools (not preregistered; added after the singles showed the Chronos-2 median is a poor MSE point):
  P4q = P0 + Chronos-2 quantile-average proxy (mean of the 19 levels 0.05..0.95)
  P6q = P0 + Chronos-2 quantile-average proxy + TimesFM-2.5 (mean head)
Built from the singles caches written by fm_prepare.py; same households / windows / origins / meta. New directories
only (nothing existing is overwritten). The P0 / P6 evaluations are linked into eval_pools_posthoc for the summary.
  python scripts/fm_prepare_posthoc.py -> results/cache_pools/{P4q,P6q}/, configs/{P4q,P6q}.yaml,
                                          results/eval_pools_posthoc/{P0,P6} -> ../eval_pools/{P0,P6}
"""
import os, sys
import numpy as np
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'scripts'))
from fm_prepare import BASE, CELLS, P0, TF  # noqa: E402

QA = 'fm:Chronos-2 (quantile-average proxy)'
PO = {'P4q': P0 + [QA], 'P6q': P0 + [QA, TF]}
EV = os.path.join(HERE, 'results/eval_pools_posthoc')
os.makedirs(EV, exist_ok=True)
for p in ('P0', 'P6'):
    if not os.path.exists(os.path.join(EV, p)):
        os.symlink(os.path.join('..', 'eval_pools', p), os.path.join(EV, p))
for ds, ws in CELLS.items():
    for w in ws:
        s = np.load(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
        ref = np.load(os.path.join(HERE, 'results/cache_pools', 'P6', f'{ds}_w{w}.npz'), allow_pickle=True)
        assert (s['ids'] == ref['ids']).all()
        names = [str(x) for x in s['names']]
        meta = {k: ref[k] for k in ref.files if k not in ('E', 'names', 'ids')}
        for p, cand in PO.items():
            cdir = os.path.join(HERE, 'results/cache_pools', p)
            os.makedirs(cdir, exist_ok=True)
            fn = os.path.join(cdir, f'{ds}_w{w}.npz')
            assert not os.path.exists(fn), f'{fn} exists; refusing to overwrite'
            E = np.stack([s['E'][:, :, names.index(n)] for n in cand], 2).astype(np.float32)
            # identical P0 / TimesFM columns to the preregistered P6 cache
            for j, n in enumerate(cand):
                if n in [str(x) for x in ref['names']]:
                    assert np.array_equal(E[:, :, j], ref['E'][:, :, [str(x) for x in ref['names']].index(n)])
            np.savez(fn, E=E, ids=s['ids'], names=np.array(cand), **meta)
            cfg = dict(BASE, cache_dir=f'results/cache_pools/{p}', out_dir=f'results/eval_pools_posthoc/{p}',
                       datasets={k: dict(windows=v) for k, v in CELLS.items()})
            yaml.safe_dump(cfg, open(os.path.join(HERE, 'configs', f'{p}.yaml'), 'w'), sort_keys=False)
        print(ds, w, 'ok', flush=True)
