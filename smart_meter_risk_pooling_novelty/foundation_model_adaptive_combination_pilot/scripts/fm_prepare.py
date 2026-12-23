"""Build the rpool caches (prepare.py / nhits_prepare.py layout) for every candidate pool and pilot cell, from
read-only stage-1 Ridge/LightGBM errors, the no-temperature refit, N-HiTS (seed s) and the FM caches.
Also adds seasonal-naive references and runs the data-alignment checks.  (EXPERIMENTAL_DESIGN.md §5)

  python scripts/fm_prepare.py [--nhits-seeds 0]
-> results/cache_pools/<pool>/<dataset>_w<k>.npz, results/cache_pools/singles_<dataset>_w<k>.npz,
   configs/<pool>.yaml, results/tables/alignment_checks.csv
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import yaml

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
sys.path.insert(0, os.path.join(HERE, 'scripts'))
from fm_infer import window_data, DAY  # noqa: E402

CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
ST1 = os.path.join(IBEX_RUN, 'results/candidates')
NOT = os.path.join(HERE, 'results/candidates_noT')
NH = os.path.join(IBEX_RUN, 'results/candidates_nhits')
FM = os.path.join(HERE, 'results/fm_raw')
P0 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']
C2, TF = 'fm:Chronos-2', 'fm:TimesFM-2.5'
NHC = ['nhits:Global', 'nhits:L-ft']
NT_ = lambda xs: [x + '|noT' if x in P0 else x for x in xs]


def pools(nseeds):
    p = {'P0': P0, 'P3': [C2, TF], 'P4': P0 + [C2], 'P5': P0 + [TF], 'P6': P0 + [C2, TF],
         'P0noT': NT_(P0), 'P6noT': NT_(P0) + [C2, TF]}
    for s in nseeds:
        sfx = '' if s == 0 else f'_s{s}'
        p['P7' + sfx] = P0 + [f'{n}#s{s}' for n in NHC]
        p['P8' + sfx] = P0 + [f'{n}#s{s}' for n in NHC] + [C2, TF]
    return p


BASE = dict(V_grid=[3, 7, 14, 28], family_chunk=12,
            families_subset=['ew', 'sap', 'slot_sap', 'shr_diag', 'tw|global|cur'], save_weights=True,
            vfree_opts=dict(fgc_static=False, ewa=False, online=True, orig_weights=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nhits-seeds', type=int, nargs='*', default=[0])
    a = ap.parse_args()
    PO = pools(a.nhits_seeds)
    os.makedirs(os.path.join(HERE, 'configs'), exist_ok=True)
    checks, manifest = [], {}
    for ds, ws in CELLS.items():
        for w in ws:
            d = window_data(ds, w, 'pilot')
            ev = np.array([str(x) for x in d['ids']])
            N = len(ev)
            st1 = np.load(os.path.join(ST1, f'{ds}_w{w}.npz'), allow_pickle=True)
            nt = np.load(os.path.join(NOT, f'{ds}_w{w}.npz'), allow_pickle=True)
            ids1 = np.array([str(x) for x in st1['ids']])
            assert (ids1 == np.array([str(x) for x in nt['ids']])).all()
            pos = {k: i for i, k in enumerate(ids1)}
            sel = np.array([pos[k] for k in ev])
            n1 = [str(x) for x in st1['names']]
            cols = {nm: st1['E'][sel][:, :, j] for j, nm in enumerate(n1)}
            cols.update({nm + '|noT': nt['E'][sel][:, :, j] for j, nm in enumerate(n1)})
            for s in a.nhits_seeds:
                nh = np.load(os.path.join(NH, f'{ds}_w{w}_s{s}.npz'), allow_pickle=True)
                assert not bool(nh['smoke']) and not np.isnan(nh['E']).any()
                hp = {str(k): i for i, k in enumerate(nh['ids'])}
                missing = [k for k in ev if k not in hp]
                assert not missing, f'{ds} w{w}: {len(missing)} evaluation households lack N-HiTS forecasts'
                ni = np.array([hp[k] for k in ev])
                cols.update({f'{str(nm)}#s{s}': nh['E'][ni][:, :, j] for j, nm in enumerate(nh['names'])})
            fmz = {}
            for mdl, nm in (('chronos2', C2), ('timesfm25', TF)):
                f = np.load(os.path.join(FM, f'{mdl}_{ds}_w{w}_pilot.npz'), allow_pickle=True)
                assert (np.array([str(x) for x in f['ids']]) == ev).all()
                assert np.isfinite(f['E']).all()
                cols[nm] = f['E']
                fmz[mdl] = f
            cols['fm:TimesFM-2.5 (median)'] = fmz['timesfm25']['E_alt']
            zq = fmz['chronos2']['Zq'].astype(np.float64)
            lv = [round(float(x), 2) for x in fmz['chronos2']['levels']]
            inner = [lv.index(round(0.05 * i, 2)) for i in range(1, 20)]
            cols['fm:Chronos-2 (quantile-average proxy)'] = (fmz['chronos2']['Z'].astype(np.float64)
                                                           - zq[..., inner].mean(-1)).reshape(N, -1)
            # seasonal naive from the full standardised series (history before each day only)
            Zfull = (d['Y'] - d['m'][:, None]) / d['sd'][:, None]
            ev_sl = slice(d['v0'], d['v0'] + 56 * DAY)
            Zev = Zfull[:, ev_sl]
            cols['snaive:week'] = Zev - Zfull[:, d['v0'] - 7 * DAY: d['v0'] + 49 * DAY]
            cols['snaive:day'] = Zev - Zfull[:, d['v0'] - DAY: d['v0'] + 55 * DAY]
            # ---- alignment checks: FM realised Z == standardised data on the same days; stage-1 tvar reproduced
            zf = fmz['chronos2']['Z'].reshape(N, -1)
            zt = fmz['timesfm25']['Z'].reshape(N, -1)
            te = Zev[:, 28 * DAY:]
            checks.append(dict(dataset=ds, window=w, N=N,
                               fm_Z_vs_data_maxabs=float(max(np.abs(zf - Zev).max(), np.abs(zt - Zev).max())),
                               tvar_vs_stage1_maxrel=float(np.abs(te.var(1) / st1['tvar'][sel] - 1).max()),
                               mean_load_vs_stage1_maxrel=float(np.abs(d['m'] / st1['mean_load'][sel] - 1).max()),
                               chronos_val_mse=float((cols[C2][:, :28 * DAY] ** 2).mean()),
                               timesfm_val_mse=float((cols[TF][:, :28 * DAY] ** 2).mean()),
                               lgbmG_val_mse=float((cols['lgbm:Global'][:, :28 * DAY] ** 2).mean()),
                               snaive_week_val_mse=float((cols['snaive:week'][:, :28 * DAY] ** 2).mean())))
            assert checks[-1]['fm_Z_vs_data_maxabs'] < 1e-3 and checks[-1]['tvar_vs_stage1_maxrel'] < 1e-3, checks[-1]
            meta = dict(lab4=st1['lab4'][sel], tvar=st1['tvar'][sel], tmad=st1['tmad'][sel],
                        mean_load=st1['mean_load'][sel], sd_load=st1['sd_load'][sel], td=st1['td'], t0=st1['t0'],
                        window=w, dataset=ds, val_days=st1['val_days'], test_days=st1['test_days'],
                        N_full=len(ids1))
            for pname, names in PO.items():
                cdir = os.path.join(HERE, 'results/cache_pools', pname)
                os.makedirs(cdir, exist_ok=True)
                E = np.stack([cols[nm] for nm in names], 2).astype(np.float32)
                np.savez(os.path.join(cdir, f'{ds}_w{w}.npz'), E=E, ids=ev, names=np.array(names), **meta)
                manifest[f'{pname}/{ds}_w{w}'] = dict(N=N, M=len(names), names=names)
                cfg = dict(BASE, cache_dir=f'results/cache_pools/{pname}', out_dir=f'results/eval_pools/{pname}',
                           datasets={k: dict(windows=v) for k, v in CELLS.items()})
                yaml.safe_dump(cfg, open(os.path.join(HERE, 'configs', f'{pname}.yaml'), 'w'), sort_keys=False)
            allnames = sorted(cols)
            np.savez(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'),
                     E=np.stack([cols[k] for k in allnames], 2).astype(np.float32), names=np.array(allnames),
                     ids=ev, **meta)
            print(ds, w, 'N', N, json.dumps(checks[-1]), flush=True)
    pd.DataFrame(checks).to_csv(os.path.join(HERE, 'results/tables/alignment_checks.csv'), index=False)
    json.dump(manifest, open(os.path.join(HERE, 'results/cache_pools/manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
