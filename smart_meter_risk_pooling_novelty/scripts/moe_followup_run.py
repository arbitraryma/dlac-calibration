"""Exploratory MoE follow-up (docs/conformal/05_MOE_FOLLOWUP.md), one window per call (needs the CQR fit first).
  python scripts/moe_followup_run.py --tag ausgrid_w3 [--W 7 14]
-> results/moe_followup/raw/<tag>_W<W>.pkl"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.moe_signal import risk_signal
from conformal.moe_followup import run

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--W', nargs='*', type=int, default=[7, 14])
ap.add_argument('--confirm', action='store_true', help='06 plan: + M4-sd, CC, B2 grid; -> results/moe_confirm/raw')
a = ap.parse_args()
RAW = 'results/moe_confirm/raw' if a.confirm else 'results/moe_followup/raw'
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
r, chk = risk_signal(E, np.load('results/conformal/tw_global_choices.npz'), ds, w, P['choice'], St['W'])
log(f'risk signal; w check {chk:.1e}')
for W in a.W:
    res, info = run(e, Zy, E, r, cq, St['off'], C['mean_load'].astype(float), C['sd_load'].astype(float), ds, W, log, confirm=a.confirm)
    pickle.dump(dict(res=res, info=info, N=len(e)), open(f'{RAW}/{a.tag}_W{W}.pkl', 'wb'))
    log(f'W={W} saved')
