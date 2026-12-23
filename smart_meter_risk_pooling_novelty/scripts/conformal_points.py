"""Build the point-forecast residuals for every window and verify them against the confirmatory run.
  python scripts/conformal_points.py [--only london_w0 ...]
-> results/conformal/points/<ds>_w<k>.npz (pf1, pf2 float32, lab4); results/conformal/points_check.csv"""
import argparse, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from conformal.pointfc import build, VS

ap = argparse.ArgumentParser(); ap.add_argument('--only', nargs='*'); a = ap.parse_args()
ch = np.load('results/conformal/tw_global_choices.npz')
per = pd.read_csv('results/tables_confirm/confirm_per_window.csv')
os.makedirs('results/conformal/points', exist_ok=True)
rows = []
for ds in ('london', 'ausgrid'):
    for w in range(8):
        tag = f'{ds}_w{w}'
        if a.only and tag not in a.only:
            continue
        t0 = time.time()
        r = build(f'results/cache_confirm/{tag}.npz', ch, ds, w)
        row = dict(window=tag, N=len(r['tvar']))
        for V, R in zip(VS, r['Rs']):                       # stored daily SSE, days 14..55
            ref = ch[f'{tag}_V{V}|sse_d'].astype(float)
            new = (R[:, 14:] ** 2).sum(2)
            row[f'tw_V{V}_maxrel'] = float(np.max(np.abs(new - ref) / np.maximum(ref, 1e-12)))
        nm = lambda R: ((R[:, 28:] ** 2).sum((1, 2)) / (28 * 48) / r['tvar']).mean()
        g = lambda m: per[(per.dataset == ds) & (per.window == w) & (per.method == m)].nmse.iloc[0]
        row['adaptv_nmse_new'], row['adaptv_nmse_ref'] = nm(r['pf1']), g('AdaptV two-way global')
        row['gbmG_nmse_new'] = nm(r['pf2'])
        row['adaptv_relerr'] = abs(row['adaptv_nmse_new'] / row['adaptv_nmse_ref'] - 1)
        row['secs'] = round(time.time() - t0, 1)
        np.savez_compressed(f'results/conformal/points/{tag}.npz', pf1=r['pf1'].astype(np.float32),
                            pf2=r['pf2'].astype(np.float32), lab4=r['lab4'], tvar=r['tvar'], choice=r['choice'])
        rows.append(row)
        print({k: (round(v, 8) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
out = pd.DataFrame(rows)
fn = 'results/conformal/points_check.csv'
if os.path.exists(fn) and a.only:
    out = pd.concat([pd.read_csv(fn)[lambda x: ~x.window.isin(out.window)], out])
out.to_csv(fn, index=False)
