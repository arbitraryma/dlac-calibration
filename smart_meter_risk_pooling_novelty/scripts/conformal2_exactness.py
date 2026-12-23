"""Preregistered exactness check (02_PILOT2_PLAN.md §4): quantised (B centroids) + 1,000-point CDF grid vs exact
weighted conformal quantile (unquantised states, exact scores), for C6 and C7 pooled bounds.
Ausgrid w3 (all households) and a 200-household London w3 subsample; PF1, W = 14, 90 %, test days 28-55,
every tau in the grid at lambda in {0.95, 1.0}. Compared before and after the ESS < 100 -> C2 fallback (each side
uses its own ESS: exact weights vs quantised weights); the post-fallback comparison decides (user, 6 Dec 2026).
-> results/conformal2/tables/exactness.csv"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, pandas as pd
from conformal import localised as L
from conformal.engine import Cal, S, H

W, LEV = 14, 0.9
KINDS = sys.argv[1].split(',') if len(sys.argv) > 1 else ['C7', 'C6']
TAG = sys.argv[2] if len(sys.argv) > 2 else 'exactness'
TL, TH = (1 - LEV) / 2, 1 - (1 - LEV) / 2
rows = []
SETS = [x for x in (('ausgrid_w3', None), ('london_w3', 200)) if x[0].split('_')[0] in os.environ.get('CONF2_DS', 'ausgrid,london')]
for tag, sub in SETS:
    d = np.load(f'results/conformal/points/{tag}.npz')
    st = dict(np.load(f'results/conformal2/states/{tag}.npz'))
    R = d['pf1'].astype(np.float64)
    idx = np.arange(len(R))
    if sub:
        idx = np.sort(np.random.default_rng(0).choice(len(R), sub, replace=False))
    R = R[idx]
    st = {k: (v[idx] if v.shape[0] == len(d['pf1']) else v) for k, v in st.items()}
    N = len(R)
    Zy = st['Z'].astype(np.float64)
    s = L.trailing_scale(R, W)
    for kind in KINDS:
        X = L.make_states(kind, st, R, Zy, s, tag.split('_')[0])
        cents, cidx = L.quantise(X)
        D2 = ((cents[:, None] - cents[None]) ** 2).sum(-1)
        acc = {}
        t0 = time.time()
        for k in range(28, 56):
            lo = max(1, k - W); nd = k - lo; ages = (k - np.arange(lo, k)).astype(float)
            c = Cal(R, k, W, np.zeros(N, int))
            Yk = R[:, k].reshape(N, S, H)
            c2lo, c2hi = c.q2(TL, 'lo'), c.q2(TH, 'hi')
            for slot in range(S):
                z = R[:, lo:k].reshape(N, nd, S, H)[:, :, slot] / c.sc[:, slot, None, None]
                pool = L.SlotPool(z, cidx[:, lo:k, slot], nd)
                bt = cidx[:, k, slot]
                zf = z.reshape(-1)
                order = np.argsort(zf)
                zs = zf[order]
                Xg = np.repeat(X[:, lo:k, slot].reshape(N * nd, -1), H, 0)[order]      # states of sorted scores
                ag = np.tile(np.repeat(ages, H), N)[order]
                Xt = X[:, k, slot]
                d2 = ((Xt ** 2).sum(1)[:, None] + (Xg ** 2).sum(1)[None] - 2 * Xt @ Xg.T)
                d2 = np.maximum(d2, 0)
                for tau in L.TAUS:
                    Kx = np.exp(-d2 / (2 * tau ** 2))
                    Kc, Kc2 = np.exp(-D2 / (2 * tau ** 2)), np.exp(-D2 / tau ** 2)
                    for lam in (0.95, 1.0):
                        w = Kx * (lam ** ag)[None]
                        el = L.weighted_sorted_quantile(np.broadcast_to(zs, w.shape), w, TL, 'lo') * c.sc[:, slot]
                        eh = L.weighted_sorted_quantile(np.broadcast_to(zs, w.shape), w, TH, 'hi') * c.sc[:, slot]
                        Mb, Tb, Sq = pool.mix(Kc, Kc2, ages, lam)
                        al_ = L.grid_quantile(Mb, Tb, pool.grid, TL, 'lo')[bt] * c.sc[:, slot]
                        ah_ = L.grid_quantile(Mb, Tb, pool.grid, TH, 'hi')[bt] * c.sc[:, slot]
                        fe = w.sum(1) ** 2 / np.maximum((w ** 2).sum(1), 1e-300) < L.ESS_MIN
                        fa = (Tb ** 2 / np.maximum(Sq, 1e-300))[bt] < L.ESS_MIN
                        c2l, c2h = c2lo[:, slot], c2hi[:, slot]
                        el2, eh2 = np.where(fe, c2l, el), np.where(fe, c2h, eh)
                        al2, ah2 = np.where(fa, c2l, al_), np.where(fa, c2h, ah_)
                        y = Yk[:, slot]
                        cov = lambda l, h: ((y >= l[:, None]) & (y <= h[:, None])).sum()
                        a = acc.setdefault((tau, lam), np.zeros(12))
                        a += [np.abs(al_ - el).sum() + np.abs(ah_ - eh).sum(), (eh - el).sum() * 2,
                              cov(el, eh), cov(al_, ah_), y.size,
                              np.abs(al2 - el2).sum() + np.abs(ah2 - eh2).sum(), (eh2 - el2).sum() * 2,
                              cov(el2, eh2), cov(al2, ah2), fe.sum(), fa.sum(), N]
        for (tau, lam), a in acc.items():
            rows.append(dict(B=L.B, window=tag, households=N, state=kind, tau=tau, lam=lam,
                             mad_rel_width=a[0] / a[1], cover_exact=a[2] / a[4], cover_approx=a[3] / a[4],
                             cover_diff_pp=100 * (a[3] - a[2]) / a[4],
                             fb_mad_rel_width=a[5] / a[6], fb_cover_exact=a[7] / a[4], fb_cover_approx=a[8] / a[4],
                             fb_cover_diff_pp=100 * (a[8] - a[7]) / a[4],
                             fallback_exact=a[9] / a[11], fallback_approx=a[10] / a[11]))
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items()}, flush=True)
        print(tag, kind, f'{time.time() - t0:.0f}s', flush=True)
p = pd.DataFrame(rows)
os.makedirs('results/conformal2/tables', exist_ok=True)
p['pass_raw'] = (p.mad_rel_width < 0.01) & (p.cover_diff_pp.abs() < 0.2)
p['pass'] = (p.fb_mad_rel_width < 0.01) & (p.fb_cover_diff_pp.abs() < 0.2)
p.to_csv(f'results/conformal2/tables/{TAG}.csv', index=False)
print(p.to_string())
print('ALL PASS' if p['pass'].all() else 'SOME FAIL')
