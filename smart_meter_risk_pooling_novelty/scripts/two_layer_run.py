"""Exploratory two-layer conformal check (docs/conformal/09_TWO_LAYER_RESULTS.md), one window per call.
EXPLORATORY years only (London 2013, Ausgrid 2012-13); refuses to run when the confirmatory data switch is set.
Needs the 05 CQR fit (results/moe_followup/cqr/<tag>.npz).
  python scripts/two_layer_run.py --tag ausgrid_w3 [--W 7 14]
-> results/two_layer/raw/<tag>_W<W>.pkl"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.two_layer import run

assert os.environ.get('MOE_CONFIRM_DATA', '') == '' and 'ra_ms_sap_y2' not in os.getcwd(), 'exploratory years only'
ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--W', nargs='*', type=int, default=[7, 14])
a = ap.parse_args()
RAW = 'results/two_layer/raw'
os.makedirs(RAW, exist_ok=True)
ds, w = a.tag.split('_'); w = int(w[1:])
t0 = time.time()
log = lambda s: print(a.tag, f'{time.time() - t0:.0f}s', s, flush=True)
P = np.load(f'results/conformal/points/{a.tag}.npz')
St = np.load(f'results/conformal2/states/{a.tag}.npz')
C = np.load(f'results/cache_confirm/{a.tag}.npz')
cq = dict(np.load(f'results/moe_followup/cqr/{a.tag}.npz'))
assert (cq['ids'] == C['ids']).all() and cq['zchk'] < 1e-4, cq['zchk']
E = C['E'].astype(np.float64)
e, Zy = P['pf1'].astype(np.float64), St['Z'].astype(np.float64)
for W in a.W:
    res, info, lb = run(e, Zy, E, cq, St['off'], C['mean_load'].astype(float), C['sd_load'].astype(float), ds, W, log)
    pickle.dump(dict(res=res, info=info, lb=lb, N=len(e), mean_load=C['mean_load'].astype(np.float32)),
                open(f'{RAW}/{a.tag}_W{W}.pkl', 'wb'))
    log(f'W={W} saved')
