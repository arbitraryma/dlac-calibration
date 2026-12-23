"""Temperature-leakage sensitivity (FINAL_DATA_LEAKAGE_AUDIT.md, item L1).

The stage-1 features of ../../../ibex_run/common.py use the REALISED temperature at the target half-hour (an oracle
for a midnight day-ahead forecast). This variant replaces it by a forecast-time-available proxy: persistence, i.e. the
temperature at the same half-hour 24 h earlier (fully observed at the forecast origin). Nothing else changes.

  python leak_prepare.py temps      # results/leak/data/<ds>_temp_lag48.npy + final_validation/configs/config_leak.yaml
  python leak_prepare.py singles    # results/leak/cache_pools/singles_<cell>.npz: original singles with the 10
                                    #   stage-1 columns (lin:*, lgbm:*) replaced by the persistence-temperature refit
Original caches and results are never modified; the variant's outputs live under results/leak/ (HCAL_RESULTS).
"""
import os
import sys
import numpy as np
import yaml

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
IB = '/ibex/user/USER/ra_ms_sap/ibex_run'
CONF = {'london': [0, 1, 3, 4, 5, 7], 'ausgrid': [0, 1, 2, 4, 5, 7]}
LD = os.path.join(HERE, 'results/leak')


def temps():
    cfg = yaml.safe_load(open(os.path.join(IB, 'config.yaml')))
    os.makedirs(os.path.join(LD, 'data'), exist_ok=True)
    for ds in CONF:
        src = os.path.join(IB, cfg['datasets'][ds]['temp'])
        t = np.load(src).astype(np.float64)
        lag = np.empty_like(t)
        lag[48:] = t[:-48]
        lag[:48] = t[:48]                    # first day (never in a training window: training starts >= day 29)
        out = os.path.join(LD, 'data', f'{ds}_temp_lag48.npy')
        np.save(out, lag.astype(np.float32))
        cfg['datasets'][ds]['temp'] = out
        print(ds, src, '->', out, 'corr(t, lag48) =', round(float(np.corrcoef(t[48:], lag[48:])[0, 1]), 3))
    cfg['paths']['candidates'] = os.path.join(LD, 'candidates')
    for k in ('npz', 'hol'):
        for ds in CONF:
            p = cfg['datasets'][ds][k]
            if p and not os.path.isabs(str(p)):
                cfg['datasets'][ds][k] = os.path.join(IB, p)
    yaml.safe_dump(cfg, open(os.path.join(FV, 'configs/config_leak.yaml'), 'w'), sort_keys=False)
    L = [f'cd {IB} && python fit_candidates.py --config {FV}/configs/config_leak.yaml --dataset {ds} --window {w} '
         f'--n-jobs 8' for ds, ws in CONF.items() for w in ws]
    open(os.path.join(FV, 'configs/tasks_leak_stage1.txt'), 'w').write('\n'.join(L) + '\n')


def singles():
    sys.path.insert(0, os.path.join(HERE, 'scripts'))
    from prepare_cells import P0, C2, TF            # noqa: F401  (P6 = P0 + [C2, TF])
    od = os.path.join(LD, 'cache_pools')
    os.makedirs(od, exist_ok=True)
    rows = []
    for ds, ws in CONF.items():
        for w in ws:
            sg = np.load(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
            st = np.load(os.path.join(LD, 'candidates', f'{ds}_w{w}.npz'), allow_pickle=True)
            names = [str(x) for x in sg['names']]
            ev = np.array([str(x) for x in sg['ids']])
            pos = {str(k): i for i, k in enumerate(st['ids'])}
            sel = np.array([pos[k] for k in ev])
            assert np.allclose(st['mean_load'][sel], sg['mean_load'], rtol=1e-5), (ds, w)
            E = sg['E'].copy()
            snames = [str(x) for x in st['names']]
            rep = []
            for j, nm in enumerate(names):
                if nm in snames:
                    new = st['E'][sel][:, :, snames.index(nm)]
                    rows.append((ds, w, nm, float((E[:, :28 * 48, j] ** 2).mean()), float((new[:, :28 * 48] ** 2).mean()),
                                 float((E[:, 28 * 48:, j] ** 2).mean()), float((new[:, 28 * 48:] ** 2).mean())))
                    E[:, :, j] = new
                    rep.append(nm)
            assert len(rep) == 10, rep
            f = os.path.join(od, f'singles_{ds}_w{w}.npz')
            assert not os.path.exists(f), f
            np.savez(f, E=E, **{k: sg[k] for k in sg.files if k != 'E'})
            print(ds, w, 'replaced', rep, flush=True)
    import pandas as pd
    pd.DataFrame(rows, columns=['dataset', 'window', 'candidate', 'val_mse_oracle', 'val_mse_persist',
                                'test_mse_oracle', 'test_mse_persist']).to_csv(
        os.path.join(HERE, 'results/tables/fv_leak_stage1_mse.csv'), index=False)


if __name__ == '__main__':
    {'temps': temps, 'singles': singles}[sys.argv[1]]()
