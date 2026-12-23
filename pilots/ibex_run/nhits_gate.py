"""N-HiTS pilot sanity gate (00_PLAN.md): test nMSE (mean over evaluation households of test MSE / test variance) of
N-HiTS G (seed mean) vs LightGBM G (stage-1 column 5) on the same households; geo-mean over the 2 windows; FAIL if
the ratio > 1.02 in either dataset."""
import json, os
import numpy as np
from common import load_config, DAY

cfg = load_config('config.yaml')
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
out, ok = {}, True
for ds, ws in CELLS.items():
    rat = []
    for w in ws:
        st1 = np.load(os.path.join(cfg['paths']['candidates'], f'{ds}_w{w}.npz'), allow_pickle=True)
        ids = np.array([str(x) for x in st1['ids']]); pos = {k: i for i, k in enumerate(ids)}
        nv = int(st1['val_days']); names = list(st1['names']); jg = names.index('lgbm:Global')
        nm = []
        for s in range(3):
            g = np.load(f'results/candidates_nhits/{ds}_w{w}_s{s}/G.npz', allow_pickle=True)
            sel = [pos[str(k)] for k in g['ids']]
            tv = st1['tvar'][sel].astype(np.float64)
            nm.append(float(((g['E'][:, nv * DAY:].astype(np.float64) ** 2).mean(1) / tv).mean()))
            inf = json.load(open(f'results/candidates_nhits/{ds}_w{w}_s{s}/G_info.json'))
            out[f'{ds}_w{w}_s{s}'] = dict(nmse=nm[-1], steps=inf['steps'], seconds=inf['seconds'])
        Eg = st1['E'][sel][:, nv * DAY:, jg].astype(np.float64)
        lg = float(((Eg ** 2).mean(1) / tv).mean())
        r = np.mean(nm) / lg; rat.append(r)
        out[f'{ds}_w{w}'] = dict(nhits_seed_nmse=nm, nhits_mean=float(np.mean(nm)), lgbm=lg, ratio=r, N=len(sel))
        print(f'{ds} w{w}: N={len(sel)} nhits G nMSE seeds {np.round(nm, 4)} mean {np.mean(nm):.4f}  lgbm G {lg:.4f}  ratio {r:.4f}')
    g = float(np.exp(np.mean(np.log(rat))))
    out[ds] = dict(geo_ratio=g, pass_=g <= 1.02); ok &= g <= 1.02
    print(f'{ds}: geo-mean ratio {g:.4f} -> {"PASS" if g <= 1.02 else "FAIL"}')
out['gate'] = 'PASS' if ok else 'FAIL'
json.dump(out, open('results/candidates_nhits/sanity_gate.json', 'w'), indent=1)
print('GATE', out['gate'])
