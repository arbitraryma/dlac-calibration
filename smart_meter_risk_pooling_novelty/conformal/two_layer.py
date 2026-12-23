"""Exploratory two-layer conformal check (docs/conformal/08_TWO_LAYER_THEORY.md, 09_TWO_LAYER_RESULTS.md).

Layer A: a pooled base method (M4-sd, or a comparator: C2, B1 Mondrian-by-load, B4 CQR, CC conditional conformal).
Layer B: per household and per tail, scale-free quantile tracking of the base bound with daily batched, delayed
feedback:
    L_k = L^A_k - theta^lo_k * u,   U_k = U^A_k + theta^hi_k * u        (u = the household's trailing slot scale s)
    theta_{k+1} = theta_k + eta * (mean over day k's 48 half-hours of 1{miss in that tail} - alpha/2),  theta_8 = 0.
theta_k only uses outcomes of days < k, so the day-ahead issue at midnight is respected (48-step delay).
eta chosen on validation days 14..27 by the usual selection rule. PF1, one (window, W) per call, 80 / 90 / 95 %.
EXPLORATORY years only (London 2013, Ausgrid 2012-13). Not a preregistered test.
"""
import numpy as np
from .engine import S, H, DAY, K0, NDAYS, JTUNE, JTEST, truth
from .moe_signal import disagreement, deciles, trailing_scale
from .moe_followup import (LEVELS, ESS_MIN, QS, tails, pooled_scaled, mondrian, cqr, cc_bounds, kernel_all,
                           select, tune_stats, evaluate, fit_scale)

ND = 56
ETAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
BASES = ['M4-sd', 'C2', 'B1', 'B4', 'CC']
KEEP_THETA = {('M4-sd', 0.9), ('C2', 0.9)}          # full theta paths kept for these (figures)


def layer_b(lo, hi, Y, u, lev, eta):
    """lo, hi, Y, u (NDAYS, N, S, H). Returns corrected (lo, hi) and theta (NDAYS + 1, 2, N); theta[j] is used on
    interval day j (= calendar day K0 + j) and theta[NDAYS] is the state after the last day."""
    al2 = (1 - lev) / 2
    N = lo.shape[1]
    th = np.zeros((NDAYS + 1, 2, N))
    lo2, hi2 = np.empty_like(lo), np.empty_like(hi)
    for j in range(NDAYS):
        lo2[j] = lo[j] - th[j, 0][:, None, None] * u[j]
        hi2[j] = hi[j] + th[j, 1][:, None, None] * u[j]
        ml = (Y[j] < lo2[j]).mean((1, 2))                 # day j's batch of 48 outcomes, seen only after the day
        mu = (Y[j] > hi2[j]).mean((1, 2))
        th[j + 1, 0] = th[j, 0] + eta * (ml - al2)
        th[j + 1, 1] = th[j, 1] + eta * (mu - al2)
    return lo2, hi2, th


def test_summary(lo, hi, Y, lev):
    """quick test-day summary used for the fixed-eta sensitivity curves."""
    al = 1 - lev
    L, U, Yt = lo[JTEST], hi[JTEST], Y[JTEST]
    below, above = Yt < L, Yt > U
    cov = ~(below | above)
    wk = ((U - L) + (2 / al) * ((L - Yt) * below + (Yt - U) * above)).mean()
    hh = cov.mean((0, 2, 3))
    return dict(cover=float(cov.mean()), wink=float(wk), width=float((U - L).mean()),
                hh5=float(np.mean(np.abs(hh - lev) <= 0.05 + 1e-12)), hh2=float(np.mean(np.abs(hh - lev) <= 0.02 + 1e-12)))


def evaluate2(lo, hi, Y, lev, axes):
    """moe_followup.evaluate + per-household, per-tail miss rates (test days and all interval days 8..55)."""
    r = evaluate(lo, hi, Y, lev, axes)
    below, above = Y < lo, Y > hi
    r.update(hh_below=below[JTEST].mean((0, 2, 3)), hh_above=above[JTEST].mean((0, 2, 3)),
             hh_below_all=below.mean((0, 2, 3)), hh_above_all=above.mean((0, 2, 3)),
             hh_width=(hi - lo)[JTEST].mean((0, 2, 3)))
    return r


def b_diagnostics(lo, hi, lo2, hi2, th, Y, u, lev, eta, axes):
    """Layer-B diagnostics for one (base, level) at the chosen eta: T1 bound and identity, stability, T3 flip rates."""
    al2 = (1 - lev) / 2
    K = NDAYS
    rl = ((lo - Y) / u).reshape(K, lo.shape[1], -1)       # base scores per tail: miss iff score > theta
    rh = ((Y - hi) / u).reshape(K, lo.shape[1], -1)
    out = {}
    for t, (r, sgn) in enumerate(((rl, 'lo'), (rh, 'hi'))):
        rmax, rmin = r.max((0, 2)), r.min((0, 2))
        miss = (Y < lo2) if sgn == 'lo' else (Y > hi2)
        m_all = miss.mean((0, 2, 3))
        m_test = miss[JTEST].mean((0, 2, 3))
        d = dict(rmax=rmax.astype(np.float32), rmin=rmin.astype(np.float32),
                 dev_all=(m_all - al2).astype(np.float32), dev_test=(m_test - al2).astype(np.float32),
                 th_test_start=th[JTEST.start, t].astype(np.float32), th_end=th[K, t].astype(np.float32),
                 th_absmax=np.abs(th[:, t]).max(0).astype(np.float32),
                 th_absmean_test=np.abs(th[JTEST.start:JTEST.stop, t]).mean(0).astype(np.float32),
                 dth_absmean=np.abs(np.diff(th[:, t], axis=0)).mean(0).astype(np.float32))
        if eta > 0:
            # T1: deterministic bound over all K interval days, and the exact identity
            d['t1_bound'] = ((np.maximum(rmax, 0) - np.minimum(rmin, 0) + eta) / (eta * K)).astype(np.float32)
            d['t1_identity_err'] = float(np.abs((m_all - al2) - (th[K, t] - th[0, t]) / (eta * K)).max())
            d['t1_identity_err_test'] = float(np.abs((m_test - al2) - (th[JTEST.stop, t] - th[JTEST.start, t])
                                                     / (eta * (JTEST.stop - JTEST.start))).max())
        out[sgn] = d
    # correction size relative to the base half-width (test days)
    corr = 0.5 * (np.abs(lo2 - lo) + np.abs(hi2 - hi))[JTEST]
    out['corr_rel_halfwidth'] = float(corr.mean() / (0.5 * (hi - lo)[JTEST]).mean())
    out['corr_abs_su'] = float((corr / u[JTEST]).mean())
    # T3: per-bin coverage change and the share of half-hours whose coverage status flips
    ca = ~((Y < lo) | (Y > hi))
    cb = ~((Y < lo2) | (Y > hi2))
    flip = (ca != cb)[JTEST]
    for nm in ('yhat', 'd', 'hhload'):
        lab = axes[nm].ravel()
        cnt = np.maximum(np.bincount(lab), 1)
        out[f'flip_{nm}'] = np.bincount(lab, flip.ravel()) / cnt
        out[f'dcov_{nm}'] = (np.bincount(lab, cb[JTEST].ravel()) - np.bincount(lab, ca[JTEST].ravel())) / cnt
    return out


def run(e, Zy, E, cq, st_off, mean_load, sd_load, ds, W, log=print):
    N = e.shape[0]
    Y = truth(e)
    d, _ = disagreement(E)
    yhat = Zy - e
    s_h = np.repeat(trailing_scale(e, W), H, 2)
    U = truth(s_h)                                       # Layer-B unit: trailing household slot scale (NDAYS, N, S, H)
    one = np.ones_like(e)
    c_d = float(np.median(d[:, K0:28]))
    T = lambda x: np.ascontiguousarray(x[:, 28:].reshape(N, 28, S, H).transpose(1, 0, 2, 3))
    axes = dict(yhat=T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(yhat[:, 28:])], 1)),
                d=T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(d[:, 28:])], 1)),
                slot=np.broadcast_to(np.arange(S)[None, None, :, None], (28, N, S, H)),
                off=np.broadcast_to(st_off[28:].astype(int)[:, None, None, None], (28, N, S, H)),
                hhload=np.broadcast_to(deciles(mean_load)[None, :, None, None], (28, N, S, H)))
    if ds == 'london':
        tmp = np.broadcast_to(cq['temp'].reshape(ND, DAY)[None], (N, ND, DAY))
        axes['temp'] = T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(tmp[:, 28:])], 1))
    B, info = {}, dict(c_d=c_d)

    def put(name, dct):
        for lev, (lo, hi) in dct.items():
            B[(name, lev)] = (lo, hi)
    # ---- Layer A: base methods (identical to 05 / 06 code paths)
    put('C2', pooled_scaled(e, s_h, W, own_scale=False))
    yv = yhat[:, 1:28]
    ep = np.quantile(yv, np.linspace(0, 1, 11)[1:-1])
    lab_p = np.searchsorted(ep, yhat, 'right')
    ys = yv.reshape(N, 27, S, H)
    es = np.stack([np.quantile(ys[:, :, s], np.linspace(0, 1, 11)[1:-1]) for s in range(S)])
    lab_s = np.empty_like(lab_p)
    yr = yhat.reshape(N, ND, S, H)
    for s in range(S):
        lab_s.reshape(N, ND, S, H)[:, :, s] = np.searchsorted(es[s], yr[:, :, s], 'right')
    b1 = {'pooled': mondrian(e, s_h, lab_p, W), 'per-slot': mondrian(e, s_h, lab_s, W)}
    for lev in LEVELS:
        cf, ok, rows = select({k: v[lev] for k, v in b1.items()}, Y, lev)
        B[('B1', lev)] = tuple(b1[cf][lev])
        info[f'sel_B1_{lev}'] = dict(cfg=cf, ok=ok, rows=rows)
    del b1
    Qr = cq['Q'].astype(np.float64)
    Qb = {lev: (Qr[..., QS.index(round(tails(lev)[0], 3))] - yhat, Qr[..., QS.index(round(tails(lev)[1], 3))] - yhat)
          for lev in LEVELS}
    put('B4', cqr(e, s_h, Qb, W))
    del Qr, Qb
    log('  C2, B1, B4')
    put('CC', cc_bounds(e, s_h, lab_p, deciles(mean_load), W))
    log('  CC')
    sig, beta, r2 = fit_scale(e, [one, np.log(s_h), np.log(d + c_d)])
    info['beta_M3-sd'] = dict(beta=beta, r2=r2)
    put('M3-sd', pooled_scaled(e, sig, W))

    def stdz(x):
        v = x[:, 1:28]
        out = (x - np.nanmean(v)) / np.nanstd(v)
        out[:, 0] = np.nan
        return out
    allc = kernel_all(e, sig, np.stack([stdz(d), stdz(yhat)], -1), W, log)
    for lev in LEVELS:
        fbk = {}
        for cf, (bd, ess) in allc.items():
            fb = ess < ESS_MIN
            fbk[cf] = (np.where(fb, B[('M3-sd', lev)][0], bd[lev][0]), np.where(fb, B[('M3-sd', lev)][1], bd[lev][1]))
        cf, ok, rows = select(fbk, Y, lev)
        B[('M4-sd', lev)] = fbk[cf]
        info[f'sel_M4-sd_{lev}'] = dict(cfg=cf, ok=ok, rows=rows, fallback=float((allc[cf][1][JTEST] < ESS_MIN).mean()))
    del allc
    log('  M4-sd')
    # ---- Layer B on every base
    res, curves, diag, thetas = {}, [], {}, {}
    for m in BASES:
        for lev in LEVELS:
            lo, hi = (x.astype(np.float64) for x in B[(m, lev)])
            res[(m, lev)] = evaluate2(lo, hi, Y, lev, axes)
            cands, paths = {}, {}
            for eta in ETAS:
                lo2, hi2, th = layer_b(lo, hi, Y, U, lev, eta)
                cands[eta] = (lo2, hi2)
                wk_v, cv_v = tune_stats(lo2, hi2, Y, lev)
                curves.append(dict(method=m, level=lev, eta=eta, val_wink=wk_v, val_cover=cv_v,
                                   **{f'test_{k}': v for k, v in test_summary(lo2, hi2, Y, lev).items()}))
                paths[eta] = th
            eta, ok, rows = select(cands, Y, lev)
            lo2, hi2 = cands[eta]
            th = paths[eta]
            del cands, paths
            res[(m + '+B', lev)] = evaluate2(lo2, hi2, Y, lev, axes)
            info[f'sel_{m}+B_{lev}'] = dict(cfg=eta, ok=ok, rows=rows)
            diag[(m, lev)] = dict(eta=eta, **b_diagnostics(lo, hi, lo2, hi2, th, Y, U, lev, eta, axes))
            if (m, lev) in KEEP_THETA:
                thetas[(m, lev)] = th.astype(np.float32)
        log(f'  layer B on {m}')
    return res, info, dict(curves=curves, diag=diag, thetas=thetas)
