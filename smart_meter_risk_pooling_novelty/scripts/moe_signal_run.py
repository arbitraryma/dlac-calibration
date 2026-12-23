"""Exploratory MoE-signal conformal check (docs/conformal/04_MOE_SIGNAL_CHECK.md), one window per call.
  python scripts/moe_signal_run.py --tag ausgrid_w3 [--W 7 14] [--exact]
-> results/moe_signal/raw/<tag>_W<W>.pkl"""
import argparse, os, pickle, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.moe_signal import risk_signal, run

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--W', nargs='*', type=int, default=[7, 14])
ap.add_argument('--exact', action='store_true')
ap.add_argument('--sub', type=int, default=0, help='random household subsample (local smoke only)')
a = ap.parse_args()
os.makedirs('results/moe_signal/raw', exist_ok=True)
ds, w = a.tag.split('_'); w = int(w[1:])
t0 = time.time()
log = lambda s: print(a.tag, f'{time.time() - t0:.0f}s', s, flush=True)
P = np.load(f'results/conformal/points/{a.tag}.npz')
St = np.load(f'results/conformal2/states/{a.tag}.npz')
E = np.load(f'results/cache_confirm/{a.tag}.npz')['E'].astype(np.float64)
choices = np.load('results/conformal/tw_global_choices.npz')
e, Zy, ch, Wst = P['pf1'].astype(np.float64), St['Z'].astype(np.float64), P['choice'], St['W']
if a.sub:
    idx = np.sort(np.random.default_rng(0).choice(len(e), a.sub, replace=False))
    e, Zy, ch, Wst, E = e[idx], Zy[idx], ch[idx], Wst[idx], E[idx]
r, chk = risk_signal(E, choices, ds, w, ch, None if a.sub else Wst)
log(f'risk signal done; max |w - stored AdaptV w| = {chk:.2e}')
for W in a.W:
    out = f'results/moe_signal/raw/{a.tag}_W{W}' + (f'_sub{a.sub}' if a.sub else '') + '.pkl'
    res, info = run(e, Zy, E, r, W, log=log, exact_check=a.exact and W == 14)
    info['w_check'] = chk
    pickle.dump(dict(res=res, info=info, N=len(e)), open(out, 'wb'))
    log(f'W={W} saved')
