"""Unified results database for the Applied Energy revision (read-only use of completed outputs).

Reads the stored per-(test day, unit) outputs written by final_validation/scripts/fv_cell.py
(fvlib.compact2: half-hour sums per day and unit) for
  base : results/fv/<cell>/<bb>_<lev>.npz                         London-200, Ausgrid, SSEN
  full : full_london_validation/results/cfgA/fv/<cell>/<bb>_<lev>.npz   full London, Config A (primary)
  ptst : applied_energy_revision/results/hcal/fv/<cell>/F09_<lev>.npz  PatchTST (added backbone)
and writes, per root, to applied_energy_revision/results/extract/:
  day_<root>.parquet    one row per (cell, bb, level, method, test day): means over units of the half-hour sums
                        (wk = Winkler, wd = width, dl = decision loss [kWh], sh_n = shortage half-hours,
                         sh / ex = shortage / surplus [kWh], pl / ph = pinball of lower / upper bound,
                         mlo / mhi = lower / upper misses) and N
  unit_<root>.parquet   one row per (cell, bb, level, method, unit): sums over the 28 test days of the same
                        quantities (+ mean_load, sd_load, unit id)
  strata_<root>.parquet one row per (cell, bb, level, method, stratum family, bin, test day): coverage and Winkler
                        sums and point counts (forecast-time strata: disagreement deciles s_d, level, ramp, ...)
  miss_<root>.npz       (day, unit) total misses (int16) for the core arms, for unit-calibration bootstraps
No metric is recomputed from raw forecasts; nothing in the source folders is written.
"""
import glob, os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, 'applied_energy_revision', 'results', 'extract')
ROOTS = {'base': os.path.join(HERE, 'results', 'fv'),
         'full': os.path.join(HERE, 'full_london_validation', 'results', 'cfgA', 'fv'),
         'ptst': os.path.join(HERE, 'applied_energy_revision', 'results', 'hcal', 'fv')}
IDS = {'base': os.path.join(HERE, 'results', 'cache_pools'),
       'full': os.path.join(HERE, 'full_london_validation', 'results', 'cfgA', 'cache_pools'),
       'ptst': os.path.join(HERE, 'results', 'cache_pools')}
MET = ['wk', 'wd', 'dl', 'sh_n', 'sh', 'ex', 'pl', 'ph', 'mlo', 'mhi']
CORE = ['M00', 'M01', 'M03', 'M04', 'M09', 'M12', 'S-fitd', 'S-fitd+B', 'S-fitnu', 'S-fitnu+B']
UNIT_FULL = CORE + ['CC+B', 'AgACI', 'M05', 'M06', 'PID-SC', 'M07', 'CC', 'A1+B', 'M14']
STRATA = ['d', 'level', 'ramp', 'vol', 'slot', 'weekend', 'realised']


def unit_ids(root, cell, n):
    f = os.path.join(IDS[root], f'singles_{cell}.npz')
    if os.path.exists(f):
        ids = np.load(f, allow_pickle=True)['ids']
        if len(ids) == n:
            return np.array([str(x) for x in ids])
    return np.array([f'{cell}#{i}' for i in range(n)])


def main(root):
    os.makedirs(OUT, exist_ok=True)
    files = sorted(glob.glob(os.path.join(ROOTS[root], '*', '*.npz')))
    D, U, ST, MISS, LOG = [], [], [], {}, []
    for f in files:
        cell = os.path.basename(os.path.dirname(f))
        if '_smoke' in cell:
            continue
        ds, w = cell.split('_w')
        bb, lev = os.path.basename(f)[:-4].rsplit('_', 1)
        z = np.load(f)
        keys = list(z.keys())
        methods = sorted({k.split('|')[0] for k in keys if '|' in k and not k.startswith('nstrat')})
        ref = z[f'{methods[0]}|wk']
        nd, n = ref.shape
        ids = unit_ids(root, cell, n)
        ml, sl = z['mean_load'], z['sd_load']
        nstrat = {k.split('|')[1]: z[k] for k in keys if k.startswith('nstrat|')}
        keep_unit = methods if root != 'full' else [m for m in methods if m in UNIT_FULL]
        for m in methods:
            arr = {k: z[f'{m}|{k}'].astype(np.float64) for k in MET if f'{m}|{k}' in keys}
            dd = pd.DataFrame({k: v.mean(1) for k, v in arr.items()})
            dd['day'] = np.arange(nd); dd['N'] = n
            dd['cell'], dd['ds'], dd['w'], dd['bb'], dd['lev'], dd['method'] = cell, ds, int(w), bb, float(lev), m
            D.append(dd)
            if m in keep_unit:
                uu = pd.DataFrame({k: v.sum(0).astype(np.float32) for k, v in arr.items()})
                uu['unit'] = ids; uu['mean_load'] = ml.astype(np.float32); uu['sd_load'] = sl.astype(np.float32)
                uu['ndays'] = nd
                uu['cell'], uu['ds'], uu['w'], uu['bb'], uu['lev'], uu['method'] = cell, ds, int(w), bb, float(lev), m
                U.append(uu)
            if m in (CORE + ['CC+B', 'AgACI', 'M14'] if root != 'full' else ['M01', 'M03', 'M09', 'M12']) and 'mlo' in arr:
                MISS[f'{cell}|{bb}|{lev}|{m}'] = (arr['mlo'] + arr['mhi']).astype(np.int16)
            for s in STRATA:
                kc = f'{m}|s_{s}|cov'
                if kc not in keys or s not in nstrat:
                    continue
                cv, wk_, cnt = z[kc], z[f'{m}|s_{s}|wk'], nstrat[s]
                nb = cv.shape[1]
                for b in range(nb):
                    ST.append(pd.DataFrame({'cell': cell, 'ds': ds, 'w': int(w), 'bb': bb, 'lev': float(lev),
                                            'method': m, 'family': s, 'bin': b, 'day': np.arange(nd),
                                            'cov': cv[:, b], 'wk': wk_[:, b], 'n': cnt[:nd, b]}))
        LOG.append(dict(file=f, cell=cell, bb=bb, lev=lev, N=n, days=nd, methods=len(methods)))
        print(cell, bb, lev, n, len(methods), flush=True)
    pd.concat(D).to_parquet(os.path.join(OUT, f'day_{root}.parquet'), index=False)
    pd.concat(U).to_parquet(os.path.join(OUT, f'unit_{root}.parquet'), index=False)
    if ST:
        pd.concat(ST).to_parquet(os.path.join(OUT, f'strata_{root}.parquet'), index=False)
    np.savez_compressed(os.path.join(OUT, f'miss_{root}.npz'), **MISS)
    pd.DataFrame(LOG).to_csv(os.path.join(OUT, f'files_{root}.csv'), index=False)


if __name__ == '__main__':
    main(sys.argv[1])
