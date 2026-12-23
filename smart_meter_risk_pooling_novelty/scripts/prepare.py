"""Build the pilot caches from the COMPLETED stage-1 candidate files (read-only; nothing is refitted).

  python scripts/prepare.py --config configs/pilot.yaml

For each pilot (dataset, window): columns of the primary candidate set (linG, linL, gbmG, gbmK4, gbmL), the
pilot household sample, labels, scales -> results/cache/<dataset>_w<k>.npz (+ sampling manifest).
London sample: households present (live) in every pilot window, stratified by the K = 4 profile cluster of the
FIRST pilot window (proportional allocation, seed from config). Ausgrid: all live households of each window.
"""
import argparse, json, os, sys
import numpy as np
import yaml

ap = argparse.ArgumentParser()
ap.add_argument('--config', default='configs/pilot.yaml')
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
cand_dir = cfg['candidates_dir']
out_dir = cfg['cache_dir']
os.makedirs(out_dir, exist_ok=True)
cols = cfg['candidate_cols']
manifest = {}
for ds, spec in cfg['datasets'].items():
    files = {w: os.path.join(cand_dir, f'{ds}_w{w}.npz') for w in spec['windows']}
    data = {w: np.load(f, allow_pickle=True) for w, f in files.items()}
    names = [str(x) for x in data[spec['windows'][0]]['names']]
    sel_names = [names[c] for c in cols]
    n_target = spec.get('n_households')
    if n_target:
        common = set.intersection(*[set(map(str, data[w]['ids'])) for w in spec['windows']])
        w0 = spec['windows'][0]
        ids0 = np.array(list(map(str, data[w0]['ids'])))
        lab0 = data[w0]['lab4']
        rng = np.random.default_rng(cfg['sample_seed'])
        pool = np.array([i for i, x in enumerate(ids0) if x in common])
        labp = lab0[pool]
        chosen = []
        for c in np.unique(labp):
            members = pool[labp == c]
            k = int(round(n_target * len(members) / len(pool)))
            chosen += list(rng.choice(members, min(k, len(members)), replace=False))
        sample_ids = set(ids0[sorted(chosen)])
    else:
        sample_ids = None
    for w, d in data.items():
        ids = np.array(list(map(str, d['ids'])))
        keep = np.ones(len(ids), bool) if sample_ids is None else np.isin(ids, list(sample_ids))
        E = d['E'][keep][:, :, cols].astype(np.float32)
        out = os.path.join(out_dir, f'{ds}_w{w}.npz')
        np.savez(out, E=E, ids=ids[keep], names=np.array(sel_names), lab4=d['lab4'][keep],
                 tvar=d['tvar'][keep], tmad=d['tmad'][keep], mean_load=d['mean_load'][keep],
                 sd_load=d['sd_load'][keep], td=d['td'], t0=d['t0'], window=w, dataset=ds,
                 val_days=d['val_days'], test_days=d['test_days'], N_full=len(ids))
        manifest[f'{ds}_w{w}'] = dict(N=int(keep.sum()), N_full=int(len(ids)), td=int(d['td']), t0=str(d['t0']),
                                      cluster_sizes=np.bincount(d['lab4'][keep], minlength=4).tolist())
        print(ds, w, manifest[f'{ds}_w{w}'], flush=True)
json.dump(manifest, open(os.path.join(out_dir, 'manifest.json'), 'w'), indent=1)
