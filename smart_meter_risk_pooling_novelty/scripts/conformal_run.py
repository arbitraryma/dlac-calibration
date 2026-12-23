"""Run the conformal pilot for given windows (all point forecasts and W).
  python scripts/conformal_run.py --only ausgrid_w3 [--pf pf1 pf2] [--W 7 14 28 0]   (W = 0: expanding)
-> results/conformal/raw/<ds>_w<k>_<pf>_W<W>.pkl"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.engine import run, run_cdf

ap = argparse.ArgumentParser()
ap.add_argument('--only', nargs='*')
ap.add_argument('--pf', nargs='*', default=['pf1', 'pf2'])
ap.add_argument('--W', nargs='*', type=int, default=[7, 14, 28, 0])
ap.add_argument('--cdf', action='store_true', help='C4-cdf only (secondary) -> ..._cdf.pkl')
a = ap.parse_args()
os.makedirs('results/conformal/raw', exist_ok=True)
tags = a.only or [f'{ds}_w{w}' for ds in ('ausgrid', 'london') for w in range(8)]
for tag in tags:
    d = np.load(f'results/conformal/points/{tag}.npz')
    for pf in a.pf:
        R = d[pf].astype(np.float64)
        for W in a.W:
            out = f'results/conformal/raw/{tag}_{pf}_W{W}' + ('_cdf' if a.cdf else '') + '.pkl'
            if os.path.exists(out):
                continue
            t0 = time.time()
            res, sel = (run_cdf if a.cdf else run)(R, d['lab4'], None if W == 0 else W, log=lambda s: print(tag, pf, s, flush=True))
            pickle.dump(dict(res=res, sel=sel, N=len(R), secs=time.time() - t0), open(out, 'wb'))
            print(f'{tag} {pf} W={W}: {time.time() - t0:.0f}s', flush=True)
