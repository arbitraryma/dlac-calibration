"""Reproduce the completed experiment's baselines from the saved stage-1 candidate errors with the NEW pipeline
(rpool.orig + rpool.core) and compare per household with the stored stage-2 output (../ibex_run/results/eval).

  python scripts/reproduce.py --dataset london --window 2 [--V 3 7 14 28]

Full household set (as the original), primary candidate set linear+lgbm. Prints max abs differences of the
per-household test MSE / tvar for EW, Qin-static, SAP, RA-CV, Slot-SAP, SlotRA-CV and AdaptV-SlotRA, and the
chosen tuning parameters vs the stored JSON. Writes results/reproduction/<dataset>_w<k>.json.
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rpool.core import Cum, DAY, norm_Q, simplex_qp
from rpool.orig import run_original, adaptive_v

ap = argparse.ArgumentParser()
ap.add_argument('--dataset', required=True)
ap.add_argument('--window', type=int, required=True)
ap.add_argument('--V', type=int, nargs='+', default=[3, 7, 14, 28])
ap.add_argument('--cand', default='../ibex_run/results/candidates')
ap.add_argument('--evaldir', default='../ibex_run/results/eval')
ap.add_argument('--out', default='results/reproduction')
a = ap.parse_args()
t0 = time.time()
d = np.load(os.path.join(a.cand, f'{a.dataset}_w{a.window}.npz'), allow_pickle=True)
cols = [0, 4, 5, 7, 9]
E = d['E'][:, :, cols].astype(np.float64)
tvar, lab4 = d['tvar'].astype(np.float64), d['lab4']
ref = np.load(os.path.join(a.evaldir, f'{a.dataset}_w{a.window}.npz'))
refj = json.load(open(os.path.join(a.evaldir, f'{a.dataset}_w{a.window}.json')))
nv, nt = 28, 28
nrow = nt * DAY
cum = Cum(E)
rep = dict(dataset=a.dataset, window=a.window, N=int(len(E)), V={})
te = slice(nv * DAY, (nv + nt) * DAY)
ew = (E[:, te].mean(2) ** 2).mean(1) / tvar
Wq = simplex_qp(norm_Q(cum.Q(0, nv)[1]))
qin = (np.einsum('ntm,nm->nt', E[:, te], Wq) ** 2).mean(1) / tvar
key = lambda V, m: f'linear+lgbm|{V}|{m}|mse'
rep['Equal-wt'] = float(np.abs(ew - ref[key(a.V[0], 'Equal-wt')]).max())
rep['Qin-static'] = float(np.abs(qin - ref[key(a.V[0], 'Qin-static')]).max())
daily = {}
for V in a.V:
    r = run_original(E, lab4, V, cum=cum)
    cvref = refj['sets']['linear+lgbm']['V'][str(V)]['cv']
    row = dict(acv_new=r['acv'], acv_ref=cvref['acv'], ab_new=list(r['abcv']), ab_ref=cvref['ab'])
    for m in ('SAP', 'RA-CV', 'Slot-SAP', 'SlotRA-CV'):
        mse = r['sse_d'][m][:, r['lookback']:].sum(1) / nrow / tvar
        rf = ref[key(V, m)].astype(np.float64)
        row[m] = dict(max_abs_diff=float(np.abs(mse - rf).max()), rel_mean_diff=float(mse.mean() / rf.mean() - 1),
                      mean_new=float(mse.mean()), mean_ref=float(rf.mean()))
    daily[V] = r['sse_d']['SlotRA-CV']
    rep['V'][V] = row
    print(V, json.dumps(row), flush=True)
if len(a.V) == 4:
    ad, _ = adaptive_v(daily)
    mse = ad.sum(1) / nrow / tvar
    rf = ref[key(a.V[0], 'AdaptV-SlotRA')].astype(np.float64)
    rep['AdaptV-SlotRA'] = dict(max_abs_diff=float(np.abs(mse - rf).max()), mean_new=float(mse.mean()),
                                mean_ref=float(rf.mean()))
rep['seconds'] = round(time.time() - t0, 1)
os.makedirs(a.out, exist_ok=True)
json.dump(rep, open(os.path.join(a.out, f'{a.dataset}_w{a.window}.json'), 'w'), indent=1)
print(json.dumps({k: v for k, v in rep.items() if k != 'V'}, indent=1))
