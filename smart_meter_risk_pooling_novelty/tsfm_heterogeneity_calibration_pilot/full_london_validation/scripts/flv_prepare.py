"""Stage 2: full-population caches for the full-London validation (protocol §2-5, §10).

For config A (persistence temperature: results/leak/candidates) and B (oracle: ibex_run/results/candidates), per
window: the singles cache (10 stage-1 candidates + Chronos-2 median / quantile average + TimesFM-2.5 mean / median),
the AdaptV pool caches (A: P0, P6; B: P0, P3, P6), rpool configs and task lists, alignment checks; nested household
lists (seed 20261210). Same layout and checks as scripts/prepare_cells.py and the FM pilot's fm_prepare_full.py.
  python full_london_validation/scripts/flv_prepare.py --mode B --windows 2 6
-> full_london_validation/results/cfg<mode>/cache_pools/..., configs/rpool_<mode>_<pool>.yaml, configs/nested/,
   results/tables/alignment_<mode>.csv
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import yaml

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)
NOV = os.path.dirname(HERE)
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
P0 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']
C2, C2Q, TF = 'fm:Chronos-2', 'fm:Chronos-2 (quantile-average proxy)', 'fm:TimesFM-2.5'
POOLS = {'P0': P0, 'P3': [C2, TF], 'P6': P0 + [C2, TF]}
BASE = dict(V_grid=[3, 7, 14, 28], family_chunk=12,
            families_subset=['ew', 'sap', 'slot_sap', 'shr_diag', 'tw|global|cur'], save_weights=True,
            vfree_opts=dict(fgc_static=False, ewa=False, online=True, orig_weights=True))
SEED = 20261210
NESTED = [200, 500, 1000, 2000]
DAY = 48


def st1_path(mode, w):
    if mode == 'A':
        return os.path.join(HERE, 'results/leak/candidates', f'london_w{w}.npz')
    return os.path.join(IBEX_RUN, 'results/candidates', f'london_w{w}.npz')


def fm_path(m, w):
    d = OLD if w in (2, 6) else FLV
    return os.path.join(d, 'results/fm_raw', f'{m}_london_w{w}_all.npz')


def nested(w, ids):
    od = os.path.join(FLV, 'configs', 'nested')
    os.makedirs(od, exist_ok=True)
    sub = pd.read_csv(os.path.join(HERE, f'results/households/london_w{w}.csv')).id.astype(str).values
    assert len(sub) == 200 and set(sub) <= set(ids), w
    rest = np.array(sorted(set(ids) - set(sub)))
    perm = rest[np.random.default_rng(SEED).permutation(len(rest))]
    order = np.concatenate([sub, perm])
    for n in NESTED:
        f = os.path.join(od, f'london_w{w}_n{n}.csv')
        df = pd.DataFrame(dict(id=order[:n]))
        if os.path.exists(f):
            assert (pd.read_csv(f).id.astype(str).values == df.id.values).all(), f
        else:
            df.to_csv(f, index=False)
    pd.DataFrame(dict(id=order)).to_csv(os.path.join(od, f'london_w{w}_order.csv'), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', required=True, choices=['A', 'B'])
    ap.add_argument('--windows', type=int, nargs='+', required=True)
    a = ap.parse_args()
    root = os.path.join(FLV, 'results', f'cfg{a.mode}')
    pools = ['P0', 'P6'] + (['P3'] if a.mode == 'B' else [])
    checks = []
    for w in a.windows:
        st1 = np.load(st1_path(a.mode, w), allow_pickle=True)
        assert not bool(st1['smoke'])
        ids = np.array([str(x) for x in st1['ids']])
        N = len(ids)
        cols = {str(nm): st1['E'][:, :, j] for j, nm in enumerate(st1['names'])}
        fmz = {}
        for mdl in ('chronos2', 'timesfm25'):
            f = np.load(fm_path(mdl, w), allow_pickle=True)
            assert (np.array([str(x) for x in f['ids']]) == ids).all(), (mdl, w)
            assert np.isfinite(f['E']).all() and np.isfinite(f['Zq']).all() and np.isfinite(f['Z']).all()
            assert np.allclose(f['mean_load'], st1['mean_load'], rtol=1e-5)
            fmz[mdl] = f
        cols[C2] = fmz['chronos2']['E']
        cols[TF] = fmz['timesfm25']['E']
        cols['fm:TimesFM-2.5 (median)'] = fmz['timesfm25']['E_alt']
        zq = fmz['chronos2']['Zq'].astype(np.float64)
        lv = [round(float(x), 2) for x in fmz['chronos2']['levels']]
        inner = [lv.index(round(0.05 * i, 2)) for i in range(1, 20)]
        cols[C2Q] = (fmz['chronos2']['Z'].astype(np.float64) - zq[..., inner].mean(-1)).reshape(N, -1)
        Z = fmz['chronos2']['Z'].reshape(N, -1).astype(np.float64)
        zt = fmz['timesfm25']['Z'].reshape(N, -1).astype(np.float64)
        st1_nan = {k: int((~np.isfinite(v)).sum()) for k, v in cols.items()}
        ck = dict(mode=a.mode, window=w, N=N, fm_Z_c2_vs_tf_maxabs=float(np.abs(Z - zt).max()),
                  tvar_vs_stage1_maxrel=float(np.abs(Z[:, 28 * DAY:].var(1) / st1['tvar'] - 1).max()),
                  nonfinite_total=int(sum(st1_nan.values())),
                  chronos_crossing=float((np.diff(zq, axis=-1) < -1e-6).mean()),
                  td=int(st1['td']), t0=str(st1['t0']))
        checks.append(ck)
        assert ck['fm_Z_c2_vs_tf_maxabs'] < 1e-3 and ck['tvar_vs_stage1_maxrel'] < 1e-3 and ck['nonfinite_total'] == 0, ck
        meta = dict(lab4=st1['lab4'], tvar=st1['tvar'], tmad=st1['tmad'], mean_load=st1['mean_load'],
                    sd_load=st1['sd_load'], td=st1['td'], t0=st1['t0'], window=w, dataset='london',
                    val_days=st1['val_days'], test_days=st1['test_days'], N_full=N)
        cp = os.path.join(root, 'cache_pools')
        for p in pools:
            os.makedirs(os.path.join(cp, p), exist_ok=True)
            f = os.path.join(cp, p, f'london_w{w}.npz')
            assert not os.path.exists(f), f
            np.savez(f, E=np.stack([cols[nm] for nm in POOLS[p]], 2).astype(np.float32), ids=ids,
                     names=np.array(POOLS[p]), **meta)
        allnames = sorted(cols)
        f = os.path.join(cp, f'singles_london_w{w}.npz')
        assert not os.path.exists(f), f
        np.savez(f, E=np.stack([cols[k] for k in allnames], 2).astype(np.float32), names=np.array(allnames),
                 ids=ids, **meta)
        nested(w, ids)
        print(json.dumps(ck), flush=True)
    for p in pools:
        cfgf = os.path.join(FLV, 'configs', f'rpool_{a.mode}_{p}.yaml')
        ws = sorted(set(a.windows) | set(yaml.safe_load(open(cfgf))['datasets']['london']['windows'])) \
            if os.path.exists(cfgf) else sorted(a.windows)
        cfg = dict(BASE, cache_dir=os.path.join(root, 'cache_pools', p), out_dir=os.path.join(root, 'eval_pools', p),
                   datasets={'london': dict(windows=ws)})
        yaml.safe_dump(cfg, open(cfgf, 'w'), sort_keys=False)
        tasks = [f'cd {NOV} && python {OLD}/scripts/fm_run_task.py --config {cfgf} --task {i}'
                 for i, (w, V) in enumerate((w, V) for w in ws for V in [0] + BASE['V_grid']) if w in a.windows]
        with open(os.path.join(FLV, 'configs', f'tasks_rpool_{a.mode}.txt'), 'a') as fh:
            fh.write('\n'.join(tasks) + '\n')
    od = os.path.join(FLV, 'results', 'tables')
    os.makedirs(od, exist_ok=True)
    out = os.path.join(od, f'alignment_{a.mode}.csv')
    df = pd.DataFrame(checks)
    if os.path.exists(out):
        df = pd.concat([pd.read_csv(out), df])
    df.to_csv(out, index=False)


def nhits(windows):
    """config B: N-HiTS seed-0 columns (G, L-ft) for all households -> cache_pools/nhits_london_w<k>.npz (layout of
    the final validation's held-out N-HiTS cache) and pools P2 = P0 + N-HiTS, P7 = P2 + both FMs; rpool tasks."""
    root = os.path.join(FLV, 'results', 'cfgB')
    nhc = ['nhits:Global#s0', 'nhits:L-ft#s0']
    pools = {'P2': P0 + nhc, 'P7': P0 + nhc + [C2, TF]}
    for w in windows:
        sg = np.load(os.path.join(root, 'cache_pools', f'singles_london_w{w}.npz'), allow_pickle=True)
        ids = np.array([str(x) for x in sg['ids']])
        nh = np.load(os.path.join(FLV, 'results/candidates_nhits', f'london_w{w}_s0.npz'), allow_pickle=True)
        assert not bool(nh['smoke'])
        pos = {str(k): i for i, k in enumerate(nh['ids'])}
        r = np.array([pos[k] for k in ids])
        nn = [str(x) for x in nh['names']]
        X = np.stack([nh['E'][r][:, :, nn.index('nhits:Global')], nh['E'][r][:, :, nn.index('nhits:L-ft')]], 2)
        assert np.isfinite(X).all(), w
        assert np.allclose(nh['mean_load'][r], sg['mean_load'], rtol=1e-5)
        f = os.path.join(root, 'cache_pools', f'nhits_london_w{w}.npz')
        assert not os.path.exists(f), f
        np.savez(f, E=X.astype(np.float32), names=np.array(nhc), ids=ids)
        names = [str(x) for x in sg['names']]
        cols = {n: sg['E'][:, :, names.index(n)] for n in P0 + [C2, TF]}
        cols.update({nhc[0]: X[:, :, 0], nhc[1]: X[:, :, 1]})
        meta = {k: sg[k] for k in sg.files if k not in ('E', 'names', 'ids')}
        for p, nm in pools.items():
            os.makedirs(os.path.join(root, 'cache_pools', p), exist_ok=True)
            np.savez(os.path.join(root, 'cache_pools', p, f'london_w{w}.npz'),
                     E=np.stack([cols[n] for n in nm], 2).astype(np.float32), ids=ids, names=np.array(nm), **meta)
        print('nhits', w, X.shape, 'val mse G', float((X[:, :28 * DAY, 0] ** 2).mean()), flush=True)
    for p in pools:
        cfgf = os.path.join(FLV, 'configs', f'rpool_B_{p}.yaml')
        cfg = dict(BASE, cache_dir=os.path.join(root, 'cache_pools', p), out_dir=os.path.join(root, 'eval_pools', p),
                   datasets={'london': dict(windows=sorted(windows))})
        yaml.safe_dump(cfg, open(cfgf, 'w'), sort_keys=False)
        tasks = [f'cd {NOV} && python {OLD}/scripts/fm_run_task.py --config {cfgf} --task {i}'
                 for i in range(len(windows) * 5)]
        with open(os.path.join(FLV, 'configs', 'tasks_rpool_B_nhits.txt'), 'a') as fh:
            fh.write('\n'.join(tasks) + '\n')


if __name__ == '__main__':
    if sys.argv[1] == 'nhits':
        nhits([0, 1, 3, 4, 5, 7])
    else:
        main()
