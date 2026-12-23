"""N-HiTS strong-candidates pilot (docs/strong_candidates/00_PLAN.md): build the rpool caches and configs per
candidate set and seed from the COMPLETED stage-1 files (lin / lgbm, read-only) and the merged N-HiTS files
(../ibex_run/results/candidates_nhits/<dataset>_w<k>_s<seed>.npz), restricted to the evaluation households.

  python scripts/nhits_prepare.py

-> results/cache_nhits/<set>_s<seed>/<dataset>_w<k>.npz (prepare.py layout) and configs/nhits/<set>_s<seed>.yaml.
Ref (lin G, lin L, lgbm G, lgbm K4, lgbm L) does not depend on the seed and is built once (s0).
"""
import json, os
import numpy as np
import yaml

ST1 = '../ibex_run/results/candidates'
NH = '../ibex_run/results/candidates_nhits'
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
SEEDS = [0, 1, 2]
SETS = {'A': ['nhits:Global', 'nhits:K2', 'nhits:K4', 'nhits:K8', 'nhits:L-ft'],
        'B': ['lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'nhits:Global', 'nhits:K4', 'nhits:L-ft'],
        'C': ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'nhits:Global', 'nhits:L-ft'],
        'Ref': ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']}
BASE = dict(V_grid=[3, 7, 14, 28], family_chunk=12,
            families_subset=['ew', 'sap', 'slot_sap', 'shr_diag', 'tw|global|cur'], save_weights=True,
            vfree_opts=dict(fgc_static=False, ewa=False, online=True, orig_weights=True))


def main():
    os.makedirs('configs/nhits', exist_ok=True)
    manifest = {}
    for ds, ws in CELLS.items():
        for w in ws:
            st1 = np.load(os.path.join(ST1, f'{ds}_w{w}.npz'), allow_pickle=True)
            ids1 = np.array([str(x) for x in st1['ids']])
            n1 = [str(x) for x in st1['names']]
            for s in SEEDS:
                nh = np.load(os.path.join(NH, f'{ds}_w{w}_s{s}.npz'), allow_pickle=True)
                assert not bool(nh['smoke']) and not np.isnan(nh['E']).any(), f'{ds} w{w} s{s}: incomplete N-HiTS file'
                ev = np.array([str(x) for x in nh['ids']])
                pos = {k: i for i, k in enumerate(ids1)}
                sel = np.array([pos[k] for k in ev])
                cols = {nm: st1['E'][sel][:, :, j] for j, nm in enumerate(n1)}
                cols.update({str(nm): nh['E'][:, :, j] for j, nm in enumerate(nh['names'])})
                for st, names in SETS.items():
                    if st == 'Ref' and s > 0:
                        continue
                    tag = f'{st}_s{s}'
                    cdir = f'results/cache_nhits/{tag}'
                    os.makedirs(cdir, exist_ok=True)
                    E = np.stack([cols[nm] for nm in names], 2).astype(np.float32)
                    np.savez(os.path.join(cdir, f'{ds}_w{w}.npz'), E=E, ids=ev, names=np.array(names),
                             lab4=st1['lab4'][sel], tvar=st1['tvar'][sel], tmad=st1['tmad'][sel],
                             mean_load=st1['mean_load'][sel], sd_load=st1['sd_load'][sel], td=st1['td'], t0=st1['t0'],
                             window=w, dataset=ds, val_days=st1['val_days'], test_days=st1['test_days'],
                             N_full=len(ids1))
                    manifest[f'{tag}/{ds}_w{w}'] = dict(N=len(ev), M=len(names), names=names)
                    cfg = dict(BASE, cache_dir=cdir, out_dir=f'results/nhits_eval/{tag}',
                               datasets={d: dict(windows=v) for d, v in CELLS.items()})
                    yaml.safe_dump(cfg, open(f'configs/nhits/{tag}.yaml', 'w'), sort_keys=False)
                # all 16 candidates (best single overall) and the L-head single model
                np.savez(f'results/cache_nhits/all16_{ds}_w{w}_s{s}.npz',
                         E=np.stack([cols[k] for k in n1 + [str(x) for x in nh['names']]], 2).astype(np.float32),
                         names=np.array(n1 + [str(x) for x in nh['names']]), ids=ev,
                         tvar=st1['tvar'][sel], tmad=st1['tmad'][sel])
                print(ds, w, s, 'N', len(ev), flush=True)
    json.dump(manifest, open('results/cache_nhits/manifest.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
