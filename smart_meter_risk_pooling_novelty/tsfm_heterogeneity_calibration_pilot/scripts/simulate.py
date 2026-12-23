"""Simulation study (EXPERIMENT_DESIGN.md §12): known calibration, same engine / selection / Layer B as the real runs.

Panel: N series x 56 days x 8 slots x 6 steps. The forecaster issues a Gaussian 90 % (80 %) interval +-z * 1 around 0
(predictive sd 1); the truth is y = sigma_i * sigma_t * eps (+ shocks), so calibration depends on the setting.
Track II scores with u = 1: R+ = y - U, R- = L - y.
  python scripts/simulate.py --reps 20 [--N 50 200] [--settings S1 ...]
-> results/sim/sim_<tag>.csv (one row per setting x N x rep x method x level)
"""
import argparse, os, sys, time
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal.engine import Calibrator, make_grid, K0, ND, S, H
from hcal import online as OL, metrics as MT
from hcal.shrink import ha_rho

SETTINGS = ['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']
KAPPAS = [3, 10, 30, 100]
RHOGRID = [round(0.1 * i, 1) for i in range(11)]


def gen(st, N, rng):
    """returns y (ND, N, S, H), state z (ND, N, S, H, 1) or None, true per-obs sd (ND, N, S, H), feedback start (N,)."""
    shp = (ND, N, S, H)
    sig_i = np.ones(N)
    if st == 'S2':
        sig_i = np.exp(rng.normal(0, 0.1, N))
    if st in ('S3', 'S10'):
        sig_i = np.exp(rng.normal(0, 0.4, N))
    if st == 'S4':
        sig_i = np.array([0.7, 0.9, 1.1, 1.4])[rng.integers(0, 4, N)]
    sd = np.broadcast_to(sig_i[None, :, None, None], shp).copy()
    z = None
    if st == 'S5':
        zz = rng.standard_normal(shp)
        sd = sd * np.exp(0.35 * zz)
        z = zz[..., None]
    if st == 'S7':
        sd[40:] *= 1.5
    if st == 'S8':
        jump = rng.random(N) < 0.2
        sd[35:, jump] *= 2.0
    if st == 'S9':
        a = np.zeros((ND, N))
        com = rng.normal(0, 0.15, ND)
        for d in range(1, ND):
            a[d] = 0.5 * a[d - 1] + rng.normal(0, 0.2, N)
        sd = sd * np.exp(a + com[:, None])[:, :, None, None]
    eps = rng.standard_normal(shp)
    if st == 'S6':                                           # right-skewed, mean 0, sd 1
        g = rng.gamma(2.0, 1.0, shp)
        eps = (g - 2.0) / np.sqrt(2.0)
    y = sd * eps
    start = np.ones(N, int)
    if st == 'S10':                                          # 30 % short-history series: own feedback from day 25
        start[rng.random(N) < 0.3] = 25
    return y, z, sd, start


def evaluate(lo, hi, Y, lev, sub=None):
    inf = float((~np.isfinite(lo[MT.JTEST]) | ~np.isfinite(hi[MT.JTEST])).mean())
    lo, hi, _ = MT.cap_infinite(lo, hi)
    L, U, Yt = lo[MT.JTEST], hi[MT.JTEST], Y[MT.JTEST]
    if sub is not None:
        L, U, Yt = L[:, sub], U[:, sub], Yt[:, sub]
    cov = (Yt >= L) & (Yt <= U)
    ch = cov.mean((0, 2, 3))
    return dict(cover=float(cov.mean()), rmsce=float(np.sqrt(((ch - lev) ** 2).mean())),
                within5=float((np.abs(ch - lev) <= 0.05).mean()), wink=float(MT.winkler(L, U, Yt, lev).mean()), inf=inf)


def run_one(st, N, rep, lev, W=14):
    rng = np.random.default_rng(1000 + rep + 7919 * SETTINGS.index(st) + 31 * N)
    y, z, sd, start = gen(st, N, rng)
    zq = norm.ppf(1 - (1 - lev) / 2)
    p = 1 - (1 - lev) / 2
    Rm, Rp = (-zq - y), (y - zq)                             # u = 1, base +-zq
    for R in (Rm, Rp):
        R[0] = np.nan
        for i in np.flatnonzero(start > 1):
            R[:start[i], i] = np.nan                         # short histories: no own scores before the start day
    Yi = y[K0:]
    out = {}
    q = {}
    for side, R in (('m', Rm), ('p', Rp)):
        grid = make_grid(R)
        rm, ri, _ = ha_rho(R, W, p, B=32)
        ri = np.where(np.isfinite(ri), ri, 1.0); rm = np.where(np.isfinite(rm), rm, 1.0)
        specs = RHOGRID + [('kappa', k) for k in KAPPAS]
        qq, _ = Calibrator(R, grid, W, 1.0).quantiles(p, specs, rho_arrays={'HA': rm})
        if z is not None:
            cents = [np.linspace(-2.5, 2.5, 32)[:, None] for _ in range(S)]
            cidx = np.abs(z[..., 0][..., None] - cents[0][:, 0]).argmin(-1)
            ql, _ = Calibrator(R, grid, W, 1.0, tau=0.5, Z=z, cents=cents, cidx=cidx).quantiles(p, [1.0, ('kappa', 30)])
            qq['loc'] = ql[1.0]; qq['loc_pp'] = ql[('kappa', 30)]
        q[side] = qq
        q[side + '_rho'] = rm
    bnd = lambda k: (np.full_like(Yi, -zq) - q['m'][k][K0:], np.full_like(Yi, zq) + q['p'][k][K0:])
    meth = {'raw': (np.full_like(Yi, -zq), np.full_like(Yi, zq)), 'global': bnd(1.0), 'individual': bnd(0.0),
            'HA': bnd('HA')}
    rv, _, _ = MT.select({r: bnd(r) for r in RHOGRID}, Yi, lev)
    meth['PP-val'] = bnd(rv)
    kv, _, _ = MT.select({k: bnd(('kappa', k)) for k in KAPPAS}, Yi, lev)
    meth['PP-n'] = bnd(('kappa', kv))
    if z is not None:
        meth['loc-global'] = bnd('loc'); meth['loc-PP'] = bnd('loc_pp')
    qm = np.where(np.isfinite(q['m'][0.0]), (1 - q['m_rho'][..., None]) * q['m'][0.0] + q['m_rho'][..., None] * q['m'][1.0], q['m'][1.0])
    qp = np.where(np.isfinite(q['p'][0.0]), (1 - q['p_rho'][..., None]) * q['p'][0.0] + q['p_rho'][..., None] * q['p'][1.0], q['p'][1.0])
    meth['EBq'] = (-zq - qm[K0:], zq + qp[K0:])
    # oracles: true conditional quantiles; best fixed rho in hindsight (test RMSCE)
    meth['oracle-q'] = (norm.ppf((1 - lev) / 2) * sd[K0:], norm.ppf(p) * sd[K0:]) if st != 'S6' else (
        np.quantile((rng.gamma(2, 1, 200000) - 2) / np.sqrt(2), (1 - lev) / 2) * sd[K0:],
        np.quantile((rng.gamma(2, 1, 200000) - 2) / np.sqrt(2), p) * sd[K0:])
    orr = min(RHOGRID, key=lambda r: evaluate(*bnd(r), Yi, lev)['rmsce'])
    meth['oracle-rho'] = bnd(orr)
    rows = []
    short = np.flatnonzero(start > 1) if st == 'S10' else None
    for nm, (lo, hi) in meth.items():
        variants = [(nm, lo, hi)]
        if not nm.startswith('oracle') and nm != 'raw':
            cands = {e: OL.layer_b(lo, hi, Yi, np.ones_like(Yi), lev, e,
                                   start=np.maximum(start - K0, 0))[:2] for e in OL.ETAS}
            e, _, _ = MT.select(cands, Yi, lev)
            variants.append((nm + '+B', *cands[e]))
        for vn, l, h in variants:
            r = evaluate(l, h, Yi, lev)
            r.update(setting=st, N=N, rep=rep, level=lev, method=vn, oracle_rho=orr if nm == 'oracle-rho' else np.nan,
                     ha_rho_med=float(np.median(q['p_rho'][K0:])))
            if short is not None and len(short):
                rs = evaluate(l, h, Yi, lev, short)
                r.update(rmsce_short=rs['rmsce'], cover_short=rs['cover'])
            rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--rep0', type=int, default=0)
    ap.add_argument('--N', type=int, nargs='*', default=[50, 200])
    ap.add_argument('--settings', nargs='*', default=SETTINGS)
    ap.add_argument('--levels', type=float, nargs='*', default=[0.9])
    ap.add_argument('--tag', default='pilot')
    a = ap.parse_args()
    t0 = time.time()
    rows = []
    for st in a.settings:
        for N in a.N:
            for rep in range(a.rep0, a.rep0 + a.reps):
                for lev in a.levels:
                    rows += run_one(st, N, rep, lev)
            print(f'[{time.time() - t0:6.0f}s] {st} N={N} done', flush=True)
    od = os.path.join(HERE, 'results/sim'); os.makedirs(od, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, f'sim_{a.tag}.csv'), index=False)
    g = df.groupby(['setting', 'N', 'method'])[['cover', 'rmsce', 'wink']].mean().round(4)
    print(g.to_string())


if __name__ == '__main__':
    main()
