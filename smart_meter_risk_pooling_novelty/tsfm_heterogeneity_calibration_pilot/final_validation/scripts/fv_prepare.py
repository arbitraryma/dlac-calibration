"""Final-validation caches (same layout and checks as scripts/prepare_cells.py; existing caches are never rewritten).

  python final_validation/scripts/fv_prepare.py nhits_conf   # held-out N-HiTS -> results/cache_pools/nhits_<cell>.npz,
                                                            #   P2 / P7 pool caches for the 12 held-out cells
  python final_validation/scripts/fv_prepare.py ext          # external SSEN cells -> singles + pools P0 P2 P3 P6 P7
-> configs/fv_<pool>_<mode>.yaml (rpool) and configs/fv_tasks_rpool_<mode>.txt
"""
import json, os, sys
import numpy as np
import pandas as pd
import yaml

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FV)
sys.path.insert(0, os.path.join(HERE, 'scripts'))
from prepare_cells import P0, NHC, C2, C2Q, TF, BASE  # noqa: E402

DAY = 48
CONF = {'london': [0, 1, 3, 4, 5, 7], 'ausgrid': [0, 1, 2, 4, 5, 7]}
EXT = {'ssen': [0, 1, 3, 4, 5]}
NHD = os.path.join(HERE, 'results/candidates_nhits')
NHD_EXT = os.path.join(HERE, 'results/external/candidates_nhits')
POOLS_EXT = {'P0': P0, 'P3': [C2, TF], 'P6': P0 + [C2, TF], 'P2': P0 + NHC, 'P7': P0 + NHC + [C2, TF]}
META = ('lab4', 'tvar', 'tmad', 'mean_load', 'sd_load', 'td', 't0', 'window', 'dataset', 'val_days', 'test_days',
        'N_full')


def nhits_cols(path, ev, seeds=(0, 1, 2), base=NHD, tag=None):
    """{name#s: (N, 56*48)} in the order ev; seed 0: Global + L-ft, seeds 1, 2: Global (if present)."""
    cols = {}
    for s in seeds:
        f = os.path.join(base, f'{tag}_s{s}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f, allow_pickle=True)
        assert not bool(z['smoke'])
        pos = {str(k): i for i, k in enumerate(z['ids'])}
        sel = np.array([pos[k] for k in ev])
        names = [str(x) for x in z['names']]
        for nm in (['nhits:Global', 'nhits:L-ft'] if s == 0 else ['nhits:Global']):
            E = z['E'][sel][:, :, names.index(nm)]
            assert np.isfinite(E).all(), (f, nm)
            cols[f'{nm}#s{s}'] = E.astype(np.float32)
    return cols


def write_pool(pname, names, cols, ev, meta, ds, w):
    cdir = os.path.join(HERE, 'results/cache_pools', pname)
    os.makedirs(cdir, exist_ok=True)
    f = os.path.join(cdir, f'{ds}_w{w}.npz')
    assert not os.path.exists(f), f'refusing to overwrite {f}'
    np.savez(f, E=np.stack([cols[nm] for nm in names], 2).astype(np.float32), ids=ev, names=np.array(names), **meta)


def rpool_configs(mode, pools, cells):
    L = []
    for p in pools:
        cfg = dict(BASE, cache_dir=f'results/cache_pools/{p}', out_dir=f'results/eval_pools/{p}',
                   datasets={k: dict(windows=v) for k, v in cells.items()})
        fn = os.path.join(HERE, 'configs', f'fv_{p}_{mode}.yaml')
        yaml.safe_dump(cfg, open(fn, 'w'), sort_keys=False)
        n = sum(len(v) for v in cells.values()) * 5
        L += [f'python scripts/run_pool_task.py --config configs/fv_{p}_{mode}.yaml --task {t}' for t in range(n)]
    out = os.path.join(HERE, 'configs', f'fv_tasks_rpool_{mode}.txt')
    open(out, 'w').write('\n'.join(L) + '\n')
    print(out, len(L))


def nhits_conf(part='pools'):
    rows = []
    for ds, ws in CONF.items():
        for w in ws:
            sg = np.load(os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
            ev = np.array([str(x) for x in sg['ids']])
            names = [str(x) for x in sg['names']]
            cols = nhits_cols(None, ev, tag=f'{ds}_w{w}', seeds=(0,) if part == 'pools' else (0, 1, 2))
            assert 'nhits:Global#s0' in cols and 'nhits:L-ft#s0' in cols, (ds, w, list(cols))
            if part == 'singles':                      # all seeds (Global s1, s2 for the seed sensitivity)
                assert 'nhits:Global#s1' in cols and 'nhits:Global#s2' in cols, (ds, w, list(cols))
                out = os.path.join(HERE, 'results/cache_pools', f'nhits_{ds}_w{w}.npz')
                np.savez(out, E=np.stack(list(cols.values()), 2), names=np.array(list(cols)), ids=ev)
                continue
            meta = {k: sg[k] for k in META if k in sg.files}
            allc = {nm: sg['E'][:, :, names.index(nm)] for nm in names}
            allc.update(cols)
            for p, nm in (('P2', P0 + NHC), ('P7', P0 + NHC + [C2, TF])):
                write_pool(p, nm, allc, ev, meta, ds, w)
            rows.append(dict(dataset=ds, window=w, N=len(ev), cols=list(cols),
                             nhitsG_val_mse=float((cols['nhits:Global#s0'][:, :28 * DAY] ** 2).mean()),
                             nhitsG_test_mse=float((cols['nhits:Global#s0'][:, 28 * DAY:] ** 2).mean()),
                             lgbmG_val_mse=float((allc['lgbm:Global'][:, :28 * DAY] ** 2).mean())))
            print(rows[-1], flush=True)
    if part == 'pools':
        pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results/tables/fv_nhits_conf_checks.csv'), index=False)
        rpool_configs('conf', ['P2', 'P7'], CONF)


def ext():
    sys.path.insert(0, '/ibex/user/USER/ra_ms_sap/ibex_run')
    rows = []
    for ds, ws in EXT.items():
        for w in ws:
            st1 = np.load(os.path.join(HERE, 'results/external/candidates', f'{ds}_w{w}.npz'), allow_pickle=True)
            ev = np.array([str(x) for x in st1['ids']])
            N = len(ev)
            cols = {str(nm): st1['E'][:, :, j] for j, nm in enumerate(st1['names'])}
            cols.update(nhits_cols(None, ev, seeds=(0,), base=NHD_EXT, tag=f'{ds}_w{w}'))
            fmz = {}
            for mdl, nm in (('chronos2', C2), ('timesfm25', TF)):
                f = np.load(os.path.join(HERE, 'results/fm_raw', f'{mdl}_{ds}_w{w}_pilot.npz'), allow_pickle=True)
                assert (np.array([str(x) for x in f['ids']]) == ev).all(), (mdl, ds, w)
                assert np.isfinite(f['E']).all() and np.isfinite(f['Zq']).all()
                assert np.allclose(f['mean_load'], st1['mean_load'], rtol=1e-5)
                cols[nm] = f['E']; fmz[mdl] = f
            cols['fm:TimesFM-2.5 (median)'] = fmz['timesfm25']['E_alt']
            zq = fmz['chronos2']['Zq'].astype(np.float64)
            lv = [round(float(x), 2) for x in fmz['chronos2']['levels']]
            inner = [lv.index(round(0.05 * i, 2)) for i in range(1, 20)]
            cols[C2Q] = (fmz['chronos2']['Z'].astype(np.float64) - zq[..., inner].mean(-1)).reshape(N, -1)
            zf = fmz['chronos2']['Z'].reshape(N, -1); zt = fmz['timesfm25']['Z'].reshape(N, -1)
            yl = cols['lgbm:Global']                                  # truth check via the stage-1 errors' target
            ck = dict(dataset=ds, window=w, role='external', N=N, td=int(st1['td']),
                      fm_Z_c2_vs_tf_maxabs=float(np.abs(zf - zt).max()),
                      tvar_vs_stage1_maxrel=float(np.abs(zf[:, 28 * DAY:].var(1) / st1['tvar'] - 1).max()),
                      chronos_val_mse=float((cols[C2][:, :28 * DAY] ** 2).mean()),
                      timesfm_val_mse=float((cols[TF][:, :28 * DAY] ** 2).mean()),
                      lgbmG_val_mse=float((yl[:, :28 * DAY] ** 2).mean()),
                      nhitsG_val_mse=float((cols['nhits:Global#s0'][:, :28 * DAY] ** 2).mean())
                      if 'nhits:Global#s0' in cols else np.nan,
                      chronos_crossing=float((np.diff(zq, axis=-1) < -1e-6).mean()))
            assert ck['fm_Z_c2_vs_tf_maxabs'] < 1e-3 and ck['tvar_vs_stage1_maxrel'] < 1e-3, ck
            rows.append(ck); print(json.dumps(ck), flush=True)
            meta = dict(lab4=st1['lab4'], tvar=st1['tvar'], tmad=st1['tmad'], mean_load=st1['mean_load'],
                        sd_load=st1['sd_load'], td=st1['td'], t0=st1['t0'], window=w, dataset=ds,
                        val_days=st1['val_days'], test_days=st1['test_days'], N_full=N)
            for p, nm in POOLS_EXT.items():
                if all(n in cols for n in nm):
                    write_pool(p, nm, cols, ev, meta, ds, w)
            allnames = sorted(cols)
            f = os.path.join(HERE, 'results/cache_pools', f'singles_{ds}_w{w}.npz')
            assert not os.path.exists(f)
            np.savez(f, E=np.stack([cols[k] for k in allnames], 2).astype(np.float32), names=np.array(allnames),
                     ids=ev, **meta)
    pd.DataFrame(rows).to_csv(os.path.join(HERE, 'results/tables/fv_external_alignment.csv'), index=False)
    rpool_configs('ext', list(POOLS_EXT), EXT)


if __name__ == '__main__':
    if sys.argv[1] == 'nhits_conf':
        nhits_conf(sys.argv[2] if len(sys.argv) > 2 else 'pools')
    else:
        ext()
