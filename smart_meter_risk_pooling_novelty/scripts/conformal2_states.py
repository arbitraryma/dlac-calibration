"""Build pilot-02 state features for all windows -> results/conformal2/states/<ds>_w<k>.npz (+ check csv)."""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from conformal.states import build_states

ap = argparse.ArgumentParser(); ap.add_argument('--only', nargs='*'); a = ap.parse_args()
ch = np.load('results/conformal/tw_global_choices.npz')
os.makedirs('results/conformal2/states', exist_ok=True)
rows = []
for ds in ('ausgrid', 'london'):
    for w in range(8):
        tag = f'{ds}_w{w}'
        if a.only and tag not in a.only:
            continue
        t0 = time.time()
        pts = np.load(f'results/conformal/points/{tag}.npz')
        st = build_states(f'results/cache_confirm/{tag}.npz', ch, pts, ds, w)
        # check: AdaptV residuals recomputed from the stored weights equal the stored PF1 residuals
        E = np.load(f'results/cache_confirm/{tag}.npz')['E'].astype(np.float64)
        N = E.shape[0]
        Er = E.reshape(N, 56, 8, 6, -1)
        e = np.einsum('ndsrm,ndsm->ndsr', Er[:, 1:], st['W'][:, 1:].astype(np.float64)).reshape(N, 55, 48)
        werr = float(np.nanmax(np.abs(e - pts['pf1'][:, 1:])))
        np.savez_compressed(f'results/conformal2/states/{tag}.npz', **{k: v for k, v in st.items() if k != 'tvar_maxrel'})
        rows.append(dict(window=tag, N=N, tvar_maxrel=st['tvar_maxrel'], weights_resid_maxabs=werr,
                         secs=round(time.time() - t0, 1)))
        print(rows[-1], flush=True)
fn = 'results/conformal2/states_check.csv'
out = pd.DataFrame(rows)
if os.path.exists(fn) and a.only:
    out = pd.concat([pd.read_csv(fn)[lambda x: ~x.window.isin(out.window)], out])
out.to_csv(fn, index=False)
