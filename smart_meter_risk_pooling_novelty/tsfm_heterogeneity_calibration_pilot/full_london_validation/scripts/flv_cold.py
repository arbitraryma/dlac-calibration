# FLV: verbatim copy of final_validation/scripts/fv_cold.py with path-only changes (3 lines, marked); outputs under CL.RES.
"""[final_validation copy of scripts/cold_start.py, extended] Cold-start experiment (EXPERIMENT_DESIGN.md §11). Targets (30 %, seed 20261210) have own forecast-outcome feedback
only from calendar day 28 - D; donors have full feedback. Hyper-parameters (W, kappa, tau, lam, eta) are the ones the
main run selected for the cell (read from its json), so nothing is tuned on targets.
  python scripts/cold_start.py --cell london_w0 --bb C2N --level 0.9
-> results/cold/<cell>_<bb>_<lev>.csv (method x D x horizon rows, target households only)
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

FVD = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'final_validation')  # FLV path-only change
HERE = os.path.dirname(FVD)
sys.path.insert(0, FVD)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, 'scripts'))
from hcal import cell as CL, metrics as MT, online as OL
from hcal.engine import Calibrator, make_grid, deff_icc, K0, ND, S, H, ESS_MIN
from hcal.shrink import ha_rho
from run_cell import Task, iv, KAPPAS
import fvlib as FL

DS = [0, 1, 3, 7, 14, 28, 'none']        # 'none': no own feedback in the whole test period (unseen)
HOR = [1, 3, 7, 14, 28]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--bb', default='C2N')
    ap.add_argument('--level', type=float, default=0.9)
    ap.add_argument('--K', type=int, default=256)
    a = ap.parse_args()
    a.smoke, a.set = 0, 'core'
    T = Task(a)
    info = json.load(open(os.path.join(HERE, CL.RES, 'raw', a.cell, f'{a.bb}_{a.level}.json')))
    W = int(info['W'][0]); kap = info['M10_kappa'][0]; kap11 = info['M11_kappa'][0]
    tau, lam = info['loc']['M09']['choice']
    eta = {k: v[0] for k, v in info['eta'].items()}
    c, lev, p = T.c, T.lev, T.p
    N = c['N']
    rng = np.random.default_rng(20261210)
    tgt = np.sort(rng.choice(N, int(round(0.3 * N)), replace=False))
    deff = info['deff']
    rows = []
    e0 = T.e.copy()                                       # unmasked errors (never overwritten)
    comp = {}
    for D in DS:
        s0 = ND if D == 'none' else 28 - D                                       # first calendar day with own feedback for targets
        e = e0.copy()
        e[:s0, tgt] = np.nan
        hist = CL.trailing_hist(e, W)
        don = np.setdiff1d(np.arange(N), tgt)
        med = np.nanmedian(hist[:, don], axis=1, keepdims=True)
        # hist from < 1 own day (or NaN-contaminated window) -> donors' median for that slot-day
        ownd = np.arange(ND)[:, None] - s0                # own feedback days available before day k
        bad = np.zeros_like(hist, bool)
        bad[:, tgt] = (ownd[:, :, None, None] < 1) | ~np.isfinite(hist[:, tgt])
        hist = np.where(bad, np.broadcast_to(med, hist.shape), hist)
        # partial own windows: trailing_hist averaged NaN as 0 -> recompute target scale from available own days
        for k in range(s0 + 1, ND):
            lo = max(1, k - W, s0)
            if lo < k:
                hist[k, tgt] = np.nanmean(np.abs(e[lo:k, tgt]), axis=(0, 3))[..., None]
        hist = np.where(np.isfinite(hist), hist, np.broadcast_to(med, hist.shape))
        assert np.isfinite(hist[1:]).all()
        uh = CL.floor_scale(hist)
        T.e = e
        Rm, Rp = T.scores(uh)
        Rm[:s0, tgt] = np.nan; Rp[:s0, tgt] = np.nan
        start = np.zeros(N, int); start[tgt] = max(0, s0 - K0)    # (s0 = ND -> Layer B never moves for targets)
        res = {}
        lo0, hi0 = T.base
        if T.track == 'II':
            res['M00'] = (iv(lo0), iv(hi0)); res['M04'] = ('B', 'M00', iv(uh))
        qs = {}
        for side, R in (('m', Rm), ('p', Rp)):
            g = make_grid(R)
            q, _ = Calibrator(R, g, W).quantiles(p, [1.0, 0.0, ('kappa', kap)], kappa_deff=deff)
            qs[side] = {k: np.where(np.isinf(v) & (v > 0), q[1.0], v) for k, v in q.items()}
        res['M01'] = T.bounds(qs['m'][1.0], qs['p'][1.0], uh)
        g5 = info['M05_gamma'][0]
        res['M05'] = FL.aci_start(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, g5, np.where(np.isin(np.arange(N), tgt), max(0, s0 - K0), 0))
        if D != 'none' and D >= 3:
            res['M02'] = T.bounds(qs['m'][0.0], qs['p'][0.0], uh)
        res['M10'] = T.bounds(qs['m'][('kappa', kap)], qs['p'][('kappa', kap)], uh)
        res['M13'] = ('B', 'M10', iv(uh))
        res['M03'] = ('B', 'M01', iv(uh))
        # M09-type scale and states (as in the main run) with the main run's (tau, lam)
        dpos = c['d'] + np.nanmedian(c['d'][1:28])
        fm = T.nat is not None
        feats = [uh, T.nat, dpos] if fm else [uh, dpos]
        u9 = CL.floor_scale(CL.fit_scale(e, feats)[0])
        comps = {'nu': np.log(T.nat), 'd': c['d'], 'y': T.yhat} if fm else {'d': c['d'], 'y': T.yhat}
        Z = CL.states(c, comps); cc = CL.centroids(Z, K=a.K)
        R9m, R9p = T.scores(u9)
        R9m[:s0, tgt] = np.nan; R9p[:s0, tgt] = np.nan
        q9 = {}
        for side, R in (('m', R9m), ('p', R9p)):
            g = make_grid(R)
            hr = ha_rho(R, W, p)[0]
            qa, d = Calibrator(R, g, W, lam, tau=tau, Z=Z, cents=cc[0], cidx=cc[1]).quantiles(
                p, [1.0, ('kappa', kap11)], rho_arrays={'HA': hr}, kappa_deff=deff)
            qu, _ = Calibrator(R, g, W, lam).quantiles(p, [1.0, ('kappa', kap11)], rho_arrays={'HA': hr},
                                                       kappa_deff=deff)
            fb = d['ess_g'] < ESS_MIN
            q9[side] = {k: np.where(fb, qu[k], qa[k]) for k in qa}
            q9[side] = {k: np.where(np.isinf(v) & (v > 0), qu[1.0], v) for k, v in q9[side].items()}
        res['M11'] = T.bounds(q9['m'][('kappa', kap11)], q9['p'][('kappa', kap11)], u9)
        res['M09'] = T.bounds(q9['m'][1.0], q9['p'][1.0], u9)
        res['M14'] = ('B', 'M11', iv(u9))
        res['M12'] = ('B', 'M09', iv(u9))
        res['M15'] = ('B', 'M15b', iv(u9))
        res['M15b'] = T.bounds(q9['m']['HA'], q9['p']['HA'], u9)
        etamap = {'M04': eta.get('M00', 0), 'M03': eta.get('M01', 0), 'M13': eta.get('M10', 0),
                  'M14': eta.get('M11', 0), 'M12': eta.get('M09', 0), 'M15': eta.get('M15', 0)}
        Yi = T.Yi
        for m, v in res.items():
            if isinstance(v, tuple) and len(v) == 3 and isinstance(v[0], str):
                lo, hi = res[v[1]]
                lo, hi, _ = OL.layer_b(lo, hi, Yi, v[2], lev, etamap[m], start=start)
            else:
                lo, hi = v
            if m == 'M15b':
                continue
            lo, hi, _ = MT.cap_infinite(lo, hi)
            Lt, Ut, Ytt = lo[20:48][:, tgt], hi[20:48][:, tgt], Yi[20:48][:, tgt]
            comp[f'{D}|{m}|mlo'] = (Ytt < Lt).sum((2, 3)).astype(np.int16)
            comp[f'{D}|{m}|mhi'] = (Ytt > Ut).sum((2, 3)).astype(np.int16)
            comp[f'{D}|{m}|wk'] = MT.winkler(Lt, Ut, Ytt, lev).sum((2, 3)).astype(np.float32)
            for hz in HOR:
                sl = slice(20, 20 + hz)
                L, U, Yt = lo[sl][:, tgt], hi[sl][:, tgt], Yi[sl][:, tgt]
                cov = (Yt >= L) & (Yt <= U)
                ch = cov.mean((0, 2, 3))
                rows.append(dict(cell=a.cell, bb=a.bb, level=lev, D=D, horizon=hz, method=m,
                                 cover=float(cov.mean()), rmsce=float(np.sqrt(((ch - lev) ** 2).mean())),
                                 within5=float((np.abs(ch - lev) <= 0.05 + 1e-12).mean()),
                                 wink=float(MT.winkler(L, U, Yt, lev).mean()), n_targets=len(tgt)))
        T.log(f'D = {D} done')
    od = os.path.join(HERE, CL.RES, 'fv_cold'); os.makedirs(od, exist_ok=True)
    np.savez_compressed(os.path.join(od, f'{a.cell}_{a.bb}_{a.level}.npz'), tgt=tgt, **comp)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(od, f'{a.cell}_{a.bb}_{a.level}.csv'), index=False)
    print(df[df.horizon == 28].pivot_table(index='method', columns='D', values='rmsce').round(4).to_string())
    print('lev', lev)


if __name__ == '__main__':
    main()
