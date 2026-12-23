"""Build rpool caches for every cell (EXPERIMENT_DESIGN.md §2-3) from read-only stage-1 Ridge/LightGBM errors, N-HiTS
(dev cells, seed 0) and FM caches (dev: FM pilot; confirmatory: this project). Same layout and alignment checks as
../foundation_model_adaptive_combination_pilot/scripts/fm_prepare.py.
  python scripts/prepare_cells.py [--cells london_w0 ...]
-> results/cache_pools/<pool>/<ds>_w<k>.npz, results/cache_pools/singles_<ds>_w<k>.npz, configs/<pool>.yaml,
   results/tables/alignment_checks.csv
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, 'scripts'))
import infer_fm  # noqa: E402  (patches fm_infer.window_data; London pilot ids live in the window, Ausgrid all live)
from infer_fm import window_data, OLD  # noqa: E402
from fm_infer import DAY  # noqa: E402

NOV = os.path.dirname(HERE)
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
DEV = {'london': [2, 6], 'ausgrid': [3, 6]}
CONF = {'london': [0, 1, 3, 4, 5, 7], 'ausgrid': [0, 1, 2, 4, 5, 7]}
ALL = {ds: sorted(DEV[ds] + CONF[ds]) for ds in DEV}
ST1 = os.path.join(IBEX_RUN, 'results/candidates')
NH = os.path.join(IBEX_RUN, 'results/candidates_nhits')
P0 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']
P1 = ['lgbm:Global', 'lgbm:K2', 'lgbm:K4', 'lgbm:K8', 'lgbm:Local']
C2, C2Q, TF = 'fm:Chronos-2', 'fm:Chronos-2 (quantile-average proxy)', 'fm:TimesFM-2.5'
NHC = ['nhits:Global#s0', 'nhits:L-ft#s0']
POOLS = {'P0': P0, 'P1': P1, 'P3': [C2, TF], 'P4': P0 + [C2], 'P5': P0 + [TF], 'P6': P0 + [C2, TF],
         'P6q': P0 + [C2Q, TF], 'P2': P0 + NHC, 'P7': P0 + NHC + [C2, TF]}
DEV_ONLY = {'P2', 'P7'}
BASE = dict(V_grid=[3, 7, 14, 28], family_chunk=12,
            families_subset=['ew', 'sap', 'slot_sap', 'shr_diag', 'tw|global|cur'], save_weights=True,
            vfree_opts=dict(fgc_static=False, ewa=False, online=True, orig_weights=True))


def fm_path(mdl, ds, w):
    d = OLD if w in DEV[ds] else HERE
    return os.path.join(d, 'results/fm_raw', f'{mdl}_{ds}_w{w}_pilot.npz')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cells', nargs='*')
    a = ap.parse_args()
    cells = [(ds, w) for ds in ALL for w in ALL[ds] if not a.cells or f'{ds}_w{w}' in a.cells]
    os.makedirs(os.path.join(HERE, 'configs'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'results/tables'), exist_ok=True)
    checks = []
    for ds, w in cells:
        d = window_data(ds, w, 'pilot')
        # household order = the FM cache's order (dev cells: FM-pilot CSV order); same set required
        ev = np.array([str(x) for x in np.load(fm_path('chronos2', ds, w), allow_pickle=True)['ids']])
        ids_d = np.array([str(x) for x in d['ids']])
        assert set(ev) == set(ids_d) and len(ev) == len(ids_d), (ds, w, len(ev), len(ids_d))
        pd_ = {k: i for i, k in enumerate(ids_d)}
        o = np.array([pd_[k] for k in ev])
        d = dict(d, Y=d['Y'][o], m=d['m'][o], sd=d['sd'][o], ids=ev)
        N = len(ev)
        st1 = np.load(os.path.join(ST1, f'{ds}_w{w}.npz'), allow_pickle=True)
        ids1 = np.array([str(x) for x in st1['ids']])
        pos = {k: i for i, k in enumerate(ids1)}
        sel = np.array([pos[k] for k in ev])
        cols = {str(nm): st1['E'][sel][:, :, j] for j, nm in enumerate(st1['names'])}
        dev = w in DEV[ds]
        if dev:
            nh = np.load(os.path.join(NH, f'{ds}_w{w}_s0.npz'), allow_pickle=True)
            assert not bool(nh['smoke']) and not np.isnan(nh['E']).any()
            hp = {str(k): i for i, k in enumerate(nh['ids'])}
            ni = np.array([hp[k] for k in ev])
            cols.update({f'{str(nm)}#s0': nh['E'][ni][:, :, j] for j, nm in enumerate(nh['names'])})
        fmz = {}
        for mdl, nm in (('chronos2', C2), ('timesfm25', TF)):
            f = np.load(fm_path(mdl, ds, w), allow_pickle=True)
            assert (np.array([str(x) for x in f['ids']]) == ev).all(), (mdl, ds, w)
            assert np.isfinite(f['E']).all() and np.isfinite(f['Zq']).all()
            assert np.allclose(f['mean_load'], st1['mean_load'][sel], rtol=1e-5)
            cols[nm] = f['E']
            fmz[mdl] = f
        cols['fm:TimesFM-2.5 (median)'] = fmz['timesfm25']['E_alt']
        zq = fmz['chronos2']['Zq'].astype(np.float64)
        lv = [round(float(x), 2) for x in fmz['chronos2']['levels']]
        inner = [lv.index(round(0.05 * i, 2)) for i in range(1, 20)]
        cols[C2Q] = (fmz['chronos2']['Z'].astype(np.float64) - zq[..., inner].mean(-1)).reshape(N, -1)
        Zfull = (d['Y'] - d['m'][:, None]) / d['sd'][:, None]
        Zev = Zfull[:, d['v0']: d['v0'] + 56 * DAY]
        zf = fmz['chronos2']['Z'].reshape(N, -1)
        zt = fmz['timesfm25']['Z'].reshape(N, -1)
        te = Zev[:, 28 * DAY:]
        ck = dict(dataset=ds, window=w, role='dev' if dev else 'confirmatory', N=N, N_full=len(ids1),
                  fm_Z_vs_data_maxabs=float(max(np.abs(zf - Zev).max(), np.abs(zt - Zev).max())),
                  tvar_vs_stage1_maxrel=float(np.abs(te.var(1) / st1['tvar'][sel] - 1).max()),
                  chronos_val_mse=float((cols[C2][:, :28 * DAY] ** 2).mean()),
                  timesfm_val_mse=float((cols[TF][:, :28 * DAY] ** 2).mean()),
                  lgbmG_val_mse=float((cols['lgbm:Global'][:, :28 * DAY] ** 2).mean()),
                  chronos_crossing=float((np.diff(zq, axis=-1) < -1e-6).mean()))
        checks.append(ck)
        assert ck['fm_Z_vs_data_maxabs'] < 1e-3 and ck['tvar_vs_stage1_maxrel'] < 1e-3, ck
        meta = dict(lab4=st1['lab4'][sel], tvar=st1['tvar'][sel], tmad=st1['tmad'][sel],
                    mean_load=st1['mean_load'][sel], sd_load=st1['sd_load'][sel], td=st1['td'], t0=st1['t0'],
                    window=w, dataset=ds, val_days=st1['val_days'], test_days=st1['test_days'], N_full=len(ids1))
        for pname, names in POOLS.items():
            if pname in DEV_ONLY and not dev:
                continue
            cdir = os.path.join(HERE, 'results/cache_pools', pname)
            os.makedirs(cdir, exist_ok=True)
            E = np.stack([cols[nm] for nm in names], 2).astype(np.float32)
            np.savez(os.path.join(cdir, f'{ds}_w{w}.npz'), E=E, ids=ev, names=np.array(names), **meta)
        allnames = sorted(cols)
        np.savez(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'),
                 E=np.stack([cols[k] for k in allnames], 2).astype(np.float32), names=np.array(allnames),
                 ids=ev, **meta)
        print(json.dumps(ck), flush=True)
    for pname in POOLS:
        cl = DEV if pname in DEV_ONLY else ALL
        cfg = dict(BASE, cache_dir=f'results/cache_pools/{pname}', out_dir=f'results/eval_pools/{pname}',
                   datasets={k: dict(windows=v) for k, v in cl.items()})
        yaml.safe_dump(cfg, open(os.path.join(HERE, 'configs', f'{pname}.yaml'), 'w'), sort_keys=False)
    out = os.path.join(HERE, 'results/tables/alignment_checks.csv')
    df = pd.DataFrame(checks)
    if a.cells and os.path.exists(out):
        old = pd.read_csv(out)
        df = pd.concat([old[~old.set_index(['dataset', 'window']).index.isin(df.set_index(['dataset', 'window']).index)], df])
    df.to_csv(out, index=False)


if __name__ == '__main__':
    main()
