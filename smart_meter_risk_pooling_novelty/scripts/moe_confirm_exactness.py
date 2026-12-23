"""Exactness checks required by docs/conformal/06_MOE_CONFIRMATORY_PLAN.md, run before the main conformal step.
  python scripts/moe_confirm_exactness.py --tag ausgrid_w0 [--W 14] [--no-cc]
CC: full LP vs compressed (Ausgrid window only), all levels, test days.
M4-sd: exact weighted quantile (unquantised states) vs B = 1,024 centroids at the selected (tau, lam), 90 %, with the
       ESS fallback to M3-sd applied to both. Pass: mean |diff| < 1 % of width and coverage difference < 0.2 pp.
-> results/moe_confirm/exactness/<tag>_W<W>.json"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from conformal.engine import H, K0, ND, truth
from conformal.moe_signal import disagreement, deciles, trailing_scale, m4_exact_check
from conformal import moe_followup as mf

ap = argparse.ArgumentParser()
ap.add_argument('--tag', required=True)
ap.add_argument('--W', type=int, default=14)
ap.add_argument('--no-cc', action='store_true')
ap.add_argument('--out', default='results/moe_confirm/exactness')
a = ap.parse_args()
t0 = time.time()
log = lambda s: print(a.tag, f'{time.time() - t0:.0f}s', s, flush=True)
P = np.load(f'results/conformal/points/{a.tag}.npz')
St = np.load(f'results/conformal2/states/{a.tag}.npz')
C = np.load(f'results/cache_confirm/{a.tag}.npz')
e, Zy, E = P['pf1'].astype(np.float64), St['Z'].astype(np.float64), C['E'].astype(np.float64)
mean_load = C['mean_load'].astype(float)
W = a.W
N = e.shape[0]
Y = truth(e)
s_h = np.repeat(trailing_scale(e, W), H, 2)
yhat = Zy - e
out = dict(tag=a.tag, W=W)
if not a.no_cc:
    yv = yhat[:, 1:28]
    ep = np.quantile(yv, np.linspace(0, 1, 11)[1:-1])
    lab_p = np.searchsorted(ep, yhat, 'right')
    out['cc'] = {str(k): v for k, v in mf.cc_exact_check(e, s_h, lab_p, deciles(mean_load), W, Y).items()}
    log(f"CC {out['cc']}")
# ---- M4-sd kernel spot check (90 %)
d, _ = disagreement(E)
c_d = float(np.median(d[:, mf.VAL_FIT]))
sig, beta, r2 = mf.fit_scale(e, [np.ones_like(e), np.log(s_h), np.log(d + c_d)])
base = mf.pooled_scaled(e, sig, W)[0.9]


def stdz(x):
    v = x[:, 1:28]
    o = (x - np.nanmean(v)) / np.nanstd(v)
    o[:, 0] = np.nan
    return o


X2 = np.stack([stdz(d), stdz(yhat)], -1)
allc = mf.kernel_all(e, sig, X2, W, log)
fbk = {cf: (np.where(ess < mf.ESS_MIN, base[0], bd[0.9][0]), np.where(ess < mf.ESS_MIN, base[1], bd[0.9][1]))
       for cf, (bd, ess) in allc.items()}
cf, ok, rows = mf.select(fbk, Y, 0.9)
t, l = cf
(bd, essq) = allc[cf]
loq, hiq = bd[0.9]
lo3, hi3 = base
num = den = 0.0
ce = ca = n = 0
X2f = np.nan_to_num(X2)
for it in m4_exact_check(e, sig, X2f, W, None, None, t, l):
    j = it['k'] - K0
    sl = slice(it['i0'], it['i0'] + len(it['lo']))
    s = it['s']
    al_, ah_ = loq[j][:, s].reshape(-1)[sl], hiq[j][:, s].reshape(-1)[sl]
    fa = essq[j][:, s].reshape(-1)[sl] < mf.ESS_MIN
    fe = it['ess'] < mf.ESS_MIN
    l3, h3 = lo3[j][:, s].reshape(-1)[sl], hi3[j][:, s].reshape(-1)[sl]
    el, eh = np.where(fe, l3, it['lo']), np.where(fe, h3, it['hi'])
    al_, ah_ = np.where(fa, l3, al_), np.where(fa, h3, ah_)
    y = Y[j][:, s].reshape(-1)[sl]
    num += np.abs(al_ - el).sum() + np.abs(ah_ - eh).sum()
    den += 2 * (eh - el).sum()
    ce += ((y >= el) & (y <= eh)).sum()
    ca += ((y >= al_) & (y <= ah_)).sum()
    n += len(y)
out['m4sd'] = dict(cfg=[t, l], mad_rel_width=num / den, cover_exact=ce / n, cover_approx=ca / n)
log(f"M4-sd {out['m4sd']}")
os.makedirs(a.out, exist_ok=True)
json.dump(out, open(f'{a.out}/{a.tag}_W{W}.json', 'w'), indent=1, default=float)
