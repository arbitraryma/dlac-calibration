"""Uncertainty quantification for the FM pilot (EXPERIMENTAL_DESIGN.md §9), one pilot cell per call. EXPLORATORY.

(1) FM-native intervals on each FM's own point residual e = Z - yhat_FM (residual scale = standardised scale shift):
    raw native interval; CQR on the native quantiles (moe_followup.cqr, pooled, scale-normalised); raw + Layer B
    (two_layer.layer_b: household online correction, separate tails, daily batched updates); CQR + Layer B.
    Chronos-2 90 % = [q0.05, q0.95] (native); TimesFM 2.5 has no native 0.05 / 0.95, so its raw interval is evaluated
    at 80 % ([q0.1, q0.9]) and the TimesFM 90 % / 95 % rows exist only after calibration (CQR base = q0.1 / q0.9).
    eta for Layer B chosen on validation days 14..27 by moe_followup.select (as 09).
(2) Combined forecasts: conformal.two_layer.run unchanged on AdaptV(P) residuals for P in {P0, P6, P8}, W = 14
    (and 7), with the pool's own candidate errors for the disagreement d (pool-specific), the existing pooled
    LightGBM CQR base (results/moe_followup/cqr, subset to the evaluation households).
Every interval evaluation is wrapped to add: per-tail miss, Winkler score, household coverage distribution, top
forecast-load decile, top pool-specific disagreement decile, a COMMON subset (P0's top disagreement decile), by slot.

  python scripts/fm_uq.py --tag ausgrid_w3 [--W 14 7]
-> results/uq_raw/<tag>_W<W>.pkl
"""
import argparse, itertools, json, os, pickle, sys, time
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
sys.path.insert(0, NOV); sys.path.insert(0, os.path.join(HERE, 'scripts'))
import numpy as np
import rpool.core as core
for _m in (7, 8, 9):
    core._SUPS[_m] = [list(c) for r in range(1, _m + 1) for c in itertools.combinations(range(_m), r)]
from rpool.core import Cum
import conformal.two_layer as TL
from conformal.engine import S, H, DAY, K0, NDAYS, JTEST, truth
from conformal.moe_signal import disagreement, deciles, trailing_scale
from conformal.moe_followup import cqr, select, LEVELS, QS
from conformal.pointfc import tw_global_residuals, adaptv, VS

ND = 56
POOLS = ['P0', 'P6', 'P8']
CTX = {}                                   # evaluation context used by the evaluate wrapper


def extra_metrics(lo, hi, Y, lev):
    al = 1 - lev
    L, U, Yt = lo[JTEST], hi[JTEST], Y[JTEST]
    below, above = Yt < L, Yt > U
    cov = ~(below | above)
    wk = (U - L) + (2 / al) * ((L - Yt) * below + (Yt - U) * above)
    hh = cov.mean((0, 2, 3))
    out = dict(cover=float(cov.mean()), miss_lo=float(below.mean()), miss_hi=float(above.mean()),
               width=float((U - L).mean()), wink=float(wk.mean()), hh_cover=hh.astype(np.float32),
               hh_within2=float(np.mean(np.abs(hh - lev) <= 0.02 + 1e-12)),
               hh_within5=float(np.mean(np.abs(hh - lev) <= 0.05 + 1e-12)),
               hh_cover_sd=float(hh.std()), hh_wink=wk.mean((0, 2, 3)).astype(np.float32))
    for nm, mask in CTX['masks'].items():
        out[f'cover_{nm}'] = float(cov[mask].mean())
        out[f'width_{nm}'] = float((U - L)[np.broadcast_to(mask, cov.shape)].mean())
    out['cover_by_slot'] = cov.mean((0, 1, 3)).astype(np.float32)
    out['cover_by_ydec'] = np.bincount(CTX['ydec'].ravel(), cov.ravel(), 10) / np.bincount(CTX['ydec'].ravel(), minlength=10)
    out['cover_by_ddec'] = np.bincount(CTX['ddec'].ravel(), cov.ravel(), 10) / np.bincount(CTX['ddec'].ravel(), minlength=10)
    out['cover_by_ddec_common'] = np.bincount(CTX['ddec0'].ravel(), cov.ravel(), 10) / np.bincount(CTX['ddec0'].ravel(), minlength=10)
    return out


_eval2 = TL.evaluate2


def evaluate2_plus(lo, hi, Y, lev, axes):
    r = _eval2(lo, hi, Y, lev, axes)
    r.update({'x_' + k: v for k, v in extra_metrics(lo, hi, Y, lev).items()})
    return r


TL.evaluate2 = evaluate2_plus


def set_ctx(yhat, d, d0):
    N = yhat.shape[0]
    T = lambda x: np.ascontiguousarray(x[:, 28:].reshape(N, 28, S, H).transpose(1, 0, 2, 3))
    yd, dd, dd0 = T(_dec_full(yhat)), T(_dec_full(d)), T(_dec_full(d0))
    CTX.update(ydec=yd, ddec=dd, ddec0=dd0, masks=dict(top_yhat=yd == 9, top_d=dd == 9, top_d_common=dd0 == 9))


def _dec_full(x):
    out = np.zeros(x.shape, int)
    out[:, 28:] = deciles(x[:, 28:])
    return out


def adaptv_residuals(pool, ds, w):
    c = np.load(os.path.join(HERE, 'results/cache_pools', pool, f'{ds}_w{w}.npz'), allow_pickle=True)
    E = c['E'].astype(np.float64)
    cum = Cum(E)
    Rs = []
    for V in VS:
        f = np.load(os.path.join(HERE, 'results/eval_pools', pool, f'{ds}_w{w}', f'V{V}', 'fam_tw__global__cur.npz'))
        ab = eval(str(f['grid'][f['glob|choice'][0, 0]]))
        Rs.append(tw_global_residuals(cum, ab, V))
    e, ch = adaptv(Rs)
    return e, E, c


def native_block(e, lo_n, hi_n, base_lev, Y, U, W, s_h, axes):
    """lo_n / hi_n {lev: (N, 56, 48)} native bounds on the residual scale (None = level not native)."""
    res, diag = {}, {}
    Qb = {lev: (lo_n[lev], hi_n[lev]) for lev in LEVELS}
    cq = cqr(e, s_h, Qb, W)
    for lev in LEVELS:
        bases = {'CQR': tuple(x.astype(np.float64) for x in cq[lev])}
        if base_lev[lev]:
            bases['raw'] = (truth(lo_n[lev]), truth(hi_n[lev]))
        for nm, (lo, hi) in bases.items():
            res[(nm, lev)] = TL.evaluate2(lo, hi, Y, lev, axes)
            cands, paths = {}, {}
            for eta in TL.ETAS:
                lo2, hi2, th = TL.layer_b(lo, hi, Y, U, lev, eta)
                cands[eta] = (lo2, hi2); paths[eta] = th
            eta, ok, rows = select(cands, Y, lev)
            lo2, hi2 = cands[eta]
            res[(nm + '+B', lev)] = TL.evaluate2(lo2, hi2, Y, lev, axes)
            diag[(nm, lev)] = dict(eta=eta, ok=ok, **TL.b_diagnostics(lo, hi, lo2, hi2, paths[eta], Y, U, lev, eta, axes))
            if lev == 0.9 or (lev == 0.8 and nm == 'raw'):
                diag[(nm, lev)]['bounds_test'] = dict(base=(lo[JTEST].astype(np.float16), hi[JTEST].astype(np.float16)),
                                                      B=(lo2[JTEST].astype(np.float16), hi2[JTEST].astype(np.float16)))
    return res, diag


def pinball(Zq, Z, levels):
    """mean pinball loss on test days per level, standardised scale."""
    Zt, Qt = Z[:, 28:], Zq[:, 28:]
    out = {}
    for j, q in enumerate(levels):
        u = Zt - Qt[..., j]
        out[round(float(q), 3)] = float(np.mean(np.maximum(q * u, (q - 1) * u)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--W', nargs='*', type=int, default=[14, 7])
    a = ap.parse_args()
    ds, w = a.tag.split('_'); w = int(w[1:])
    t0 = time.time()
    log = lambda s: print(a.tag, f'{time.time() - t0:.0f}s', s, flush=True)
    os.makedirs(os.path.join(HERE, 'results/uq_raw'), exist_ok=True)
    fm = {m: np.load(os.path.join(HERE, 'results/fm_raw', f'{m}_{ds}_w{w}_pilot.npz'), allow_pickle=True)
          for m in ('chronos2', 'timesfm25')}
    ids = np.array([str(x) for x in fm['chronos2']['ids']])
    N = len(ids)
    Zy = fm['chronos2']['Z'].reshape(N, ND, DAY).astype(np.float64)     # standardised truth, days 0..55
    cqf = dict(np.load(os.path.join(NOV, f'results/moe_followup/cqr/{a.tag}.npz'), allow_pickle=True))
    pos = {str(k): i for i, k in enumerate(cqf['ids'])}
    sel = np.array([pos[k] for k in ids])
    cq = dict(Q=cqf['Q'][sel], temp=cqf['temp'], qs=cqf['qs'])
    assert np.allclose(cqf['mean_load'][sel], fm['chronos2']['mean_load'])
    st = np.load(os.path.join(NOV, f'results/conformal2/states/{a.tag}.npz'))
    st_off = st['off']
    # pool AdaptV residuals (all 56 days) + check against the rpool test-day AdaptV used in the point evaluation
    pools = {}
    out = dict(N=N, ids=ids, pinball={}, native={}, combined={}, info={})
    for p in POOLS:
        e, E, c = adaptv_residuals(p, ds, w)
        assert (np.array([str(x) for x in c['ids']]) == ids).all()
        dg = np.load(os.path.join(HERE, 'results/diag_raw', f'{p}_{ds}_w{w}.npz'))
        # rpool stores test weights in float16, so the point-evaluation AdaptV errors carry ~1e-3 rounding;
        # check SSE agreement (as rpool's own rebuild checks) and the mean absolute difference
        ea, eb = e[:, 28:], dg['e_adapt'].astype(np.float64)
        rel = float(abs((ea ** 2).sum() - (eb ** 2).sum()) / (eb ** 2).sum())
        mad = float(np.abs(ea - eb).mean())
        log(f'{p}: AdaptV rebuild vs point evaluation: rel SSE diff {rel:.2e}, mean abs diff {mad:.2e}, '
            f'max abs diff {np.abs(ea - eb).max():.2e}')
        assert rel < 5e-3 and mad < 2e-3, (rel, mad)
        out['info'][f'rebuild_{p}'] = dict(rel_sse=rel, mean_abs=mad)
        pools[p] = (e, E, c)
    d0, _ = disagreement(pools['P0'][1])                 # common disagreement axis (P0 candidates)
    for m, f in fm.items():
        lv = [round(float(x), 3) for x in f['levels']]
        out['pinball'][m] = pinball(f['Zq'].astype(np.float64), f['Z'].astype(np.float64), lv)
    for W in a.W:
        # ---------------- (1) FM-native
        for m, f in fm.items():
            e = f['E'].reshape(N, ND, DAY).astype(np.float64)
            yhat = Zy - e
            lv = [round(float(x), 3) for x in f['levels']]
            Zq = f['Zq'].reshape(N, ND, DAY, -1).astype(np.float64)
            res_q = lambda q: Zq[..., lv.index(q)] - yhat                             # native bound on residual scale
            if m == 'chronos2':
                pairs = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95), 0.95: (0.05, 0.95)}
                native = {0.8: True, 0.9: True, 0.95: False}           # 0.025 / 0.975 are not native levels
            else:
                pairs = {lev: (0.1, 0.9) for lev in LEVELS}
                native = {0.8: True, 0.9: False, 0.95: False}
            lo_n = {lev: res_q(pairs[lev][0]) for lev in LEVELS}
            hi_n = {lev: res_q(pairs[lev][1]) for lev in LEVELS}
            ef = e
            s_h = np.repeat(trailing_scale(ef, W), H, 2)
            U = truth(s_h)
            Y = truth(ef)
            d6, _ = disagreement(pools['P6'][1])
            set_ctx(yhat, d6, d0)
            axes = dict(yhat=CTX['ydec'], d=CTX['ddec'], slot=np.broadcast_to(np.arange(S)[None, None, :, None], (28, N, S, H)),
                        hhload=np.broadcast_to(deciles(f['mean_load'])[None, :, None, None], (28, N, S, H)))
            res, diag = native_block(ef, lo_n, hi_n, native, Y, U, W, s_h, axes)
            out['native'][(m, W)] = dict(res=res, diag=diag, pairs=pairs, native=native)
            log(f'native {m} W={W} done')
        # ---------------- (2) combined forecasts, two-layer
        for p, (e, E, c) in pools.items():
            d, _ = disagreement(E)
            set_ctx(Zy - e, d, d0)
            res, info, lb = TL.run(e, Zy, E, cq, st_off, c['mean_load'].astype(float), c['sd_load'].astype(float),
                                   ds, W, log)
            out['combined'][(p, W)] = dict(res=res, info=info, diag=lb['diag'], curves=lb['curves'])
            log(f'combined {p} W={W} done')
        pickle.dump(out, open(os.path.join(HERE, 'results/uq_raw', f'{a.tag}.pkl'), 'wb'))
    log('saved')


if __name__ == '__main__':
    main()
