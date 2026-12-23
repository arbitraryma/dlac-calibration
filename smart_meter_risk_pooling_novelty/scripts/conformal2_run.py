"""Run conformal pilot 02 (docs/conformal/02_PILOT2_PLAN.md) for given windows / point forecasts / W.
  python scripts/conformal2_run.py --only ausgrid_w3 [--pf pf1 pf2] [--W 7 14 28 0]   (W = 0: expanding)
-> results/conformal2/raw/<ds>_w<k>_<pf>_W<W>.pkl"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.localised import run

ap = argparse.ArgumentParser()
ap.add_argument('--only', nargs='*')
ap.add_argument('--pf', nargs='*', default=['pf1', 'pf2'])
ap.add_argument('--W', nargs='*', type=int, default=[7, 14, 28, 0])
ap.add_argument('--task', type=int, help='SLURM array index -> one (window, pf, W) of 16 x 2 x 4')
ap.add_argument('--taus7', nargs='*', type=float, help='C7 / C7-own tau grid (deviation D2); default: full grid')
a = ap.parse_args()
if a.task is not None:
    tg = [f'{ds}_w{w}' for ds in ('london', 'ausgrid') for w in range(8)]     # London first: longest tasks
    combos = [(t, pf, W) for t in tg for pf in ('pf1', 'pf2') for W in (7, 14, 28, 0)]
    t, pf, W = combos[a.task]
    a.only, a.pf, a.W = [t], [pf], [W]
P1 = pickle.load(open('results/conformal2/pilot1_c4_sel.pkl', 'rb'))
TAUS7 = {'ausgrid': [0.25, 0.5, 1.0, 2.0], 'london': [1.0, 2.0]}    # deviation D3 (exactness check, B = 2048)
os.makedirs('results/conformal2/raw', exist_ok=True)
tags = a.only or [f'{ds}_w{w}' for ds in ('ausgrid', 'london') for w in range(8)]
for tag in tags:
    d = np.load(f'results/conformal/points/{tag}.npz')
    st = dict(np.load(f'results/conformal2/states/{tag}.npz'))
    for pf in a.pf:
        R = d[pf].astype(np.float64)
        for W in a.W:
            out = f'results/conformal2/raw/{tag}_{pf}_W{W}.pkl'
            if os.path.exists(out):
                continue
            p1 = P1[f'{tag}_{pf}_W{W}']
            taus7 = a.taus7 or TAUS7[tag.split('_')[0]]
            t0 = time.time()
            res, sel = run(R, st['Z'].astype(np.float64), st, d['lab4'], tag.split('_')[0], None if W == 0 else W, p1,
                           log=lambda s: print(tag, pf, f'{time.time() - t0:.0f}s', s, flush=True), taus7=taus7)
            pickle.dump(dict(res=res, sel=sel, N=len(R), secs=time.time() - t0, taus7=taus7,
                             B=int(os.environ.get('CONF2_B', 256))), open(out, 'wb'))
            print(f'{tag} {pf} W={W}: {time.time() - t0:.0f}s', flush=True)
