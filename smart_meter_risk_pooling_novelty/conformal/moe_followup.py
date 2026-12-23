"""Exploratory MoE follow-up (docs/conformal/05_MOE_FOLLOWUP.md): expert disagreement vs load-conditioned baselines.
PF1, one (window, W) per call, levels 80 / 90 / 95 %, asymmetric signed scores. Not a preregistered test.
"""
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from .engine import S, H, DAY, K0, NDAYS, JTUNE, JTEST, oidx, truth
from .moe_signal import disagreement, deciles, grid_quantile, trailing_scale, PGRID, G

ND = 56
LEVELS = [0.8, 0.9, 0.95]
TAUS_K = [0.5, 1.0, 2.0]
LAMS_K = [0.95, 1.0]
BK = 1024
ESS_MIN = 100
VAL_FIT = slice(K0, 28)
B2_C = [0.05, 0.1, 0.25, 0.5, 1.0]
B2_C_CONFIRM = [0.01, 0.02, 0.05, 0.1, 0.25]
QS = [0.025, 0.05, 0.1, 0.9, 0.95, 0.975]


def tails(lev):
    al = 1 - lev
    return al / 2, 1 - al / 2


def window(k, W):
    a = 1 if W is None else max(1, k - W)
    return a, k - a


# ------------------------------------------------------------------ pooled, normalised split conformal (C2, M3, B2 ...)
def pooled_scaled(e, sig, W, own_scale=True):
    """{lev: (lo, hi)} with arrays (NDAYS, N, S, H). own_scale=False: C2 (target-day scale for every window score)."""
    N = e.shape[0]
    out = {lev: [np.empty((NDAYS, N, S, H), np.float32) for _ in range(2)] for lev in LEVELS}
    for j, k in enumerate(range(K0, ND)):
        a, nd = window(k, W)
        X = e[:, a:k].reshape(N, nd, S, H)
        sg = sig[:, a:k].reshape(N, nd, S, H) if own_scale else sig[:, k].reshape(N, 1, S, H)[..., :1]
        Z = np.sort((X / sg).transpose(2, 0, 1, 3).reshape(S, -1), 1)
        n = Z.shape[1]
        st = sig[:, k].reshape(N, S, H)
        for lev in LEVELS:
            tl, th = tails(lev)
            out[lev][0][j] = Z[:, oidx(n, tl, 'lo')][None, :, None] * st
            out[lev][1][j] = Z[:, oidx(n, th, 'hi')][None, :, None] * st
    return out


def mondrian(e, s_h, binlab, W):
    """B1: C2 within bins. binlab (N, 56, 48) bin of each half-hour (own forecast level)."""
    N = e.shape[0]
    out = {lev: [np.empty((NDAYS, N, S, H), np.float32) for _ in range(2)] for lev in LEVELS}
    nb = int(binlab.max()) + 1
    for j, k in enumerate(range(K0, ND)):
        a, nd = window(k, W)
        X = e[:, a:k].reshape(N, nd, S, H) / s_h[:, k].reshape(N, 1, S, H)[..., :1]
        Lb = binlab[:, a:k].reshape(N, nd, S, H)
        st = s_h[:, k].reshape(N, S, H)
        lt = binlab[:, k].reshape(N, S, H)
        for s in range(S):
            z, lb = X[:, :, s].ravel(), Lb[:, :, s].ravel()
            qs = {lev: np.zeros((2, nb)) for lev in LEVELS}
            zall = np.sort(z)
            for b in range(nb):
                zb = np.sort(z[lb == b])
                if len(zb) < 50:                                         # tiny bin: pooled C2 quantile
                    zb = zall
                n = len(zb)
                for lev in LEVELS:
                    tl, th = tails(lev)
                    qs[lev][0, b], qs[lev][1, b] = zb[oidx(n, tl, 'lo')], zb[oidx(n, th, 'hi')]
            for lev in LEVELS:
                out[lev][0][j][:, s] = qs[lev][0][lt[:, s]] * st[:, s]
                out[lev][1][j][:, s] = qs[lev][1][lt[:, s]] * st[:, s]
    return out


def cqr(e, s_h, Qb, W):
    """B4: per-tail CQR adjustment. Qb {lev: (lo_base, hi_base)} on the residual scale (N, 56, 48)."""
    N = e.shape[0]
    out = {lev: [np.empty((NDAYS, N, S, H), np.float32) for _ in range(2)] for lev in LEVELS}
    for lev in LEVELS:
        lb, hb = Qb[lev]
        _, th = tails(lev)
        for j, k in enumerate(range(K0, ND)):
            a, nd = window(k, W)
            sc = s_h[:, k].reshape(N, 1, S, H)[..., :1]
            El = ((lb[:, a:k] - e[:, a:k]).reshape(N, nd, S, H) / sc).transpose(2, 0, 1, 3).reshape(S, -1)
            Eh = ((e[:, a:k] - hb[:, a:k]).reshape(N, nd, S, H) / sc).transpose(2, 0, 1, 3).reshape(S, -1)
            n = El.shape[1]
            ql = np.sort(El, 1)[:, oidx(n, th, 'hi')]
            qh = np.sort(Eh, 1)[:, oidx(n, th, 'hi')]
            st = s_h[:, k].reshape(N, S, H)
            out[lev][0][j] = lb[:, k].reshape(N, S, H) - ql[None, :, None] * st
            out[lev][1][j] = hb[:, k].reshape(N, S, H) + qh[None, :, None] * st
    return out


# ------------------------------------------------------------------ CC: conditional conformal (Gibbs, Cherian & Candes 2023)
CC_K = 200


def _qr_lp(X, z, w, tau):
    """weighted linear quantile regression min sum w * rho_tau(z - X b), solved through its LP dual
    (max z'a s.t. X'a = (1 - tau) X'w, 0 <= a <= w; b = the equality multipliers) with HiGHS dual simplex.
    Identical optimum to the primal LP (checked to 1e-15), ~80x faster."""
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix
    r = linprog(-z, A_eq=csr_matrix(X.T), b_eq=(1 - tau) * (X.T @ w), bounds=np.c_[np.zeros(len(z)), w],
                method='highs-ds')
    assert r.status == 0, r.message
    return -r.eqlin.marginals


def _design(yl, hl):
    X = np.zeros((len(yl), 19))
    X[:, 0] = 1
    m = yl > 0
    X[np.where(m)[0], yl[m]] = 1                    # columns 1..9: yhat deciles 2..10
    m = hl > 0
    X[np.where(m)[0], 9 + hl[m]] = 1                # columns 10..18: household-load deciles 2..10
    return X


def _compress(z, yl, hl, K):
    cell = yl * 10 + hl
    o = np.lexsort((z, cell))
    zs, cs = z[o], cell[o]
    starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1]
    ends = np.r_[starts[1:], len(cs)]
    zc, cc, wc = [], [], []
    for b0, b1 in zip(starts, ends):
        n_c = b1 - b0
        kk = min(K, n_c)
        zc.append(zs[b0:b1][np.minimum(((np.arange(kk) + 0.5) / kk * n_c).astype(int), n_c - 1)])
        cc.append(np.full(kk, cs[b0]))
        wc.append(np.full(kk, n_c / kk))
    cc = np.concatenate(cc)
    return np.concatenate(zc), cc // 10, cc % 10, np.concatenate(wc)


def _cc_slot(z, yl, hl, ylt, hlt, taus, K, exact):
    if exact:
        zc, ylc, hlc, wc = z, yl, hl, np.ones_like(z)
    else:
        zc, ylc, hlc, wc = _compress(z, yl, hl, K)
    X, Xt = _design(ylc, hlc), _design(ylt, hlt)
    return {t: Xt @ _qr_lp(X, zc, wc, t) for t in taus}


def cc_bounds(e, s_h, ylab, hlab, W, K=CC_K, exact=False, days=None, n_jobs=None):
    """CC with F = span{1, yhat-decile indicators, household mean-load decile indicators} on C2 scores, per slot.
    ylab (N, 56, 48) yhat decile 0..9; hlab (N,) household mean-load decile 0..9. Cells are compressed to K
    weighted quantile points (exact=True: no compression). days: subset of target days (default 8..55)."""
    from joblib import Parallel, delayed
    import os
    n_jobs = n_jobs or int(os.environ.get('SLURM_CPUS_PER_TASK', 4))
    N = e.shape[0]
    out = {lev: [np.full((NDAYS, N, S, H), np.nan, np.float32) for _ in range(2)] for lev in LEVELS}
    taus = sorted({t for lev in LEVELS for t in tails(lev)})
    hl_full = np.broadcast_to(hlab[:, None, None], (N, ND, DAY))
    with Parallel(n_jobs=min(n_jobs, S)) as par:
        for k in (days if days is not None else range(K0, ND)):
            j = k - K0
            a, nd = window(k, W)
            Z = e[:, a:k].reshape(N, nd, S, H) / s_h[:, k].reshape(N, 1, S, H)[..., :1]
            YL = ylab[:, a:k].reshape(N, nd, S, H)
            HL = hl_full[:, a:k].reshape(N, nd, S, H)
            st = s_h[:, k].reshape(N, S, H)
            ylt, hlt = ylab[:, k].reshape(N, S, H), hl_full[:, k].reshape(N, S, H)
            fits = par(delayed(_cc_slot)(Z[:, :, s].ravel(), YL[:, :, s].ravel(), HL[:, :, s].ravel(),
                                         ylt[:, s].ravel(), hlt[:, s].ravel(), taus, K, exact) for s in range(S))
            for s, fit in enumerate(fits):
                for lev in LEVELS:
                    tl, th = tails(lev)
                    out[lev][0][j][:, s] = fit[tl].reshape(N, H) * st[:, s]
                    out[lev][1][j][:, s] = fit[th].reshape(N, H) * st[:, s]
    return out


def cc_exact_check(e, s_h, ylab, hlab, W, Y, days=range(28, ND)):
    """06 plan: full LP vs compressed on the test days: mean |bound diff| / mean width and coverage difference."""
    full = cc_bounds(e, s_h, ylab, hlab, W, exact=True, days=days)
    comp = cc_bounds(e, s_h, ylab, hlab, W, days=days)
    jj = np.array(list(days)) - K0
    out = {}
    for lev in LEVELS:
        (lf, hf), (lc, hc) = full[lev], comp[lev]
        lf, hf, lc, hc, y = lf[jj], hf[jj], lc[jj], hc[jj], Y[jj]
        out[lev] = dict(mad_rel_width=float((np.abs(lf - lc).mean() + np.abs(hf - hc).mean()) / (2 * (hf - lf).mean())),
                        cover_full=float(((y >= lf) & (y <= hf)).mean()), cover_comp=float(((y >= lc) & (y <= hc)).mean()))
    return out


# ------------------------------------------------------------------ kernel-localised weighted conformal (M4, B3, M5)
def kernel_all(e, sig, Xst, W, log=print, B=BK):
    """weighted conformal on own-scale scores e / sig, Gaussian kernel on quantised states Xst (N, 56, 48, dim).
    Returns {(tau, lam): ({lev: (lo, hi)}, ess)}, no fallback applied."""
    N, dim = e.shape[0], Xst.shape[-1]
    V = Xst[:, 1:28].reshape(-1, dim)
    V = V[np.all(np.isfinite(V), 1)]
    V = V[np.random.default_rng(0).choice(len(V), min(len(V), 200_000), replace=False)]
    km = MiniBatchKMeans(n_clusters=B, random_state=0, n_init=3, batch_size=8192).fit(V)
    flat = Xst.reshape(-1, dim)
    ok = np.all(np.isfinite(flat), 1)
    lab = np.zeros(len(flat), np.int64)
    lab[ok] = km.predict(flat[ok])
    lab = lab.reshape(N, ND, DAY)
    C = km.cluster_centers_
    D2 = ((C[:, None] - C[None]) ** 2).sum(-1)
    K = {t: (np.exp(-D2 / (2 * t ** 2)), np.exp(-D2 / t ** 2)) for t in TAUS_K}
    out = {(t, l): ({lev: [np.empty((NDAYS, N, S, H), np.float32) for _ in range(2)] for lev in LEVELS},
                    np.empty((NDAYS, N, S, H), np.float32)) for t in TAUS_K for l in LAMS_K}
    for j, k in enumerate(range(K0, ND)):
        a, nd = window(k, W)
        Z = (e[:, a:k] / sig[:, a:k]).reshape(N, nd, S, H)
        Lb = lab[:, a:k].reshape(N, nd, S, H)
        ag = np.broadcast_to((k - np.arange(a, k)).astype(float)[None, :, None], (N, nd, H)).ravel()
        st = sig[:, k].reshape(N, S, H)
        lt = lab[:, k].reshape(N, S, H)
        for s in range(S):
            z = Z[:, :, s].ravel()
            grid = np.quantile(z, PGRID)
            idx = Lb[:, :, s].ravel() * G + np.searchsorted(grid, z, 'left')
            cb = Lb[:, :, s].ravel()
            bt = lt[:, s]
            for l in LAMS_K:
                wa = l ** ag
                Hl = np.cumsum(np.bincount(idx, wa, B * G).reshape(B, G), 1)
                n2 = np.bincount(cb, wa ** 2, B)
                for t in TAUS_K:
                    Kc, Kc2 = K[t]
                    Mb = Kc @ Hl
                    Tb = Mb[:, -1].copy()
                    bounds, ess = out[(t, l)]
                    ess[j][:, s] = (Tb ** 2 / np.maximum(Kc2 @ n2, 1e-300))[bt]
                    for lev in LEVELS:
                        tl, th = tails(lev)
                        bounds[lev][0][j][:, s] = grid_quantile(Mb, Tb, grid, tl, 'lo')[bt] * st[:, s]
                        bounds[lev][1][j][:, s] = grid_quantile(Mb, Tb, grid, th, 'hi')[bt] * st[:, s]
        if j % 16 == 0:
            log(f'      kernel day {k}')
    return out


# ------------------------------------------------------------------ selection and evaluation
def tune_stats(lo, hi, Y, lev):
    al = 1 - lev
    L, U, Yt = lo[JTUNE], hi[JTUNE], Y[JTUNE]
    below, above = Yt < L, Yt > U
    wk = ((U - L) + (2 / al) * ((L - Yt) * below + (Yt - U) * above)).mean()
    return float(wk), float((~(below | above)).mean())


def select(cands, Y, lev):
    """cands {cfg: (lo, hi)} -> chosen cfg, ok flag, rows."""
    rows = [(cf, *tune_stats(lo, hi, Y, lev)) for cf, (lo, hi) in cands.items()]
    ok = [r for r in rows if abs(r[2] - lev) <= 0.01]
    best = min(ok, key=lambda r: r[1]) if ok else min(rows, key=lambda r: abs(r[2] - lev))
    return best[0], bool(ok), rows


def evaluate(lo, hi, Y, lev, axes):
    al = 1 - lev
    below, above = Y < lo, Y > hi
    cover = ~(below | above)
    width = hi - lo
    wink = width + (2 / al) * ((lo - Y) * below + (Y - hi) * above)
    ax = (1, 2, 3)
    ct, wt = cover[JTEST], width[JTEST]
    r = dict(d_cover=cover.mean(ax), d_width=width.mean(ax), d_wink=wink.mean(ax), hh_cover=ct.mean((0, 2, 3)))
    for nm, lab in axes.items():
        cnt = np.bincount(lab.ravel())
        r[f'ax_{nm}_cover'] = np.bincount(lab.ravel(), ct.ravel(), len(cnt)) / np.maximum(cnt, 1)
        r[f'ax_{nm}_width'] = np.bincount(lab.ravel(), wt.ravel(), len(cnt)) / np.maximum(cnt, 1)
    return r


def fit_scale(e, cols, sl=VAL_FIT):
    """log|e| ~ cols (list of (N, 56, 48) log-features incl. constant); returns sigma (N, 56, 48), beta, R2."""
    Xf = np.stack([c[:, sl] for c in cols], -1).reshape(-1, len(cols))
    yf = np.log(np.abs(e[:, sl])).reshape(-1)
    ok = np.isfinite(yf) & np.all(np.isfinite(Xf), 1)
    beta = np.linalg.lstsq(Xf[ok], yf[ok], rcond=None)[0]
    sig = np.full_like(e, np.nan)
    sig[:, 1:] = np.exp(np.stack([c[:, 1:] for c in cols], -1) @ beta)
    r2 = 1 - np.var(yf[ok] - Xf[ok] @ beta) / np.var(yf[ok])
    return sig, beta, float(r2)


# ------------------------------------------------------------------ main
def run(e, Zy, E, r, cq, st_off, mean_load, sd_load, ds, W, log=print, confirm=False):
    """e PF1 residuals, Zy standardised y, E candidate errors, r risk signal (N, 56, S) (from moe_signal.risk_signal),
    cq the CQR npz dict, st_off (56,) weekend/holiday flag.
    confirm=True (06_MOE_CONFIRMATORY_PLAN.md): adds M4-sd and CC, and uses B2's extended c grid."""
    N = e.shape[0]
    Y = truth(e)
    d, _ = disagreement(E)
    yhat = Zy - e
    ypos = np.maximum(mean_load[:, None, None] + (sd_load[:, None, None] + 1e-6) * yhat, 0)   # kWh
    s_h = np.repeat(trailing_scale(e, W), H, 2)
    r_h = np.repeat(r, H, 2)
    one = np.ones_like(e)
    c_d = float(np.median(d[:, VAL_FIT]))
    c_y = float(np.median(ypos[:, VAL_FIT]))
    ls, lr, ld, ly = np.log(s_h), np.log(r_h), np.log(d + c_d), np.log(ypos + c_y)
    # ---- conditioning axes (test days), shapes (28, N, S, H)
    T = lambda x: np.ascontiguousarray(x[:, 28:].reshape(N, 28, S, H).transpose(1, 0, 2, 3))
    axes = dict(yhat=T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(yhat[:, 28:])], 1)),
                d=T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(d[:, 28:])], 1)),
                slot=np.broadcast_to(np.arange(S)[None, None, :, None], (28, N, S, H)),
                off=np.broadcast_to(st_off[28:].astype(int)[:, None, None, None], (28, N, S, H)),
                hhload=np.broadcast_to(deciles(mean_load)[None, :, None, None], (28, N, S, H)))
    if ds == 'london':
        tmp = np.broadcast_to(cq['temp'].reshape(ND, DAY)[None], (N, ND, DAY))
        axes['temp'] = T(np.concatenate([np.zeros((N, 28, DAY), int), deciles(tmp[:, 28:])], 1))
    B, info = {}, {}                                        # B[(method, lev)] = (lo, hi)

    def put(name, dct):
        for lev, (lo, hi) in dct.items():
            B[(name, lev)] = (lo, hi)
    put('C2', pooled_scaled(e, s_h, W, own_scale=False))
    log('  C2')
    # ---- scale models (unlocalised)
    sc = {}
    for nm, cols in (('M3', [one, ls, lr, ld]), ('M3-sd', [one, ls, ld]), ('B3-0', [one, ls, ly]),
                     ('M5-0', [one, ls, ly, ld])):
        sig, beta, r2 = fit_scale(e, cols)
        sc[nm] = sig
        info[f'beta_{nm}'] = dict(beta=beta, r2=r2)
        put(nm, pooled_scaled(e, sig, W))
    info['c_d'], info['c_y'] = c_d, c_y
    log('  scale models')
    # ---- B1 Mondrian by forecast level (edges from validation days 1..27, per slot or pooled)
    yv = yhat[:, 1:28]
    ep = np.quantile(yv, np.linspace(0, 1, 11)[1:-1])
    lab_p = np.searchsorted(ep, yhat, 'right')
    ys = yv.reshape(yv.shape[0], 27, S, H)
    es = np.stack([np.quantile(ys[:, :, s], np.linspace(0, 1, 11)[1:-1]) for s in range(S)])
    lab_s = np.empty_like(lab_p)
    yr = yhat.reshape(N, ND, S, H)
    for s in range(S):
        lab_s.reshape(N, ND, S, H)[:, :, s] = np.searchsorted(es[s], yr[:, :, s], 'right')
    b1 = {'pooled': mondrian(e, s_h, lab_p, W), 'per-slot': mondrian(e, s_h, lab_s, W)}
    # ---- B2 load-normalised
    med = float(np.median(ypos[:, 1:28]))
    b2 = {c: pooled_scaled(e, (ypos + c * med) / (sd_load[:, None, None] + 1e-6), W)
          for c in (B2_C_CONFIRM if confirm else B2_C)}
    # ---- B4 CQR
    Qr = cq['Q'].astype(np.float64)                         # (N, 56, 48, 6) standardised y quantiles
    Qb = {lev: (Qr[..., QS.index(round(tails(lev)[0], 3))] - yhat, Qr[..., QS.index(round(tails(lev)[1], 3))] - yhat)
          for lev in LEVELS}
    put('B4', cqr(e, s_h, Qb, W))
    log('  B1, B2, B4')
    if confirm:
        put('CC', cc_bounds(e, s_h, lab_p, deciles(mean_load), W))
        log('  CC')
    for lev in LEVELS:
        for nm, cands in (('B1', b1), ('B2', b2)):
            cf, ok, rows = select({k: v[lev] for k, v in cands.items()}, Y, lev)
            B[(nm, lev)] = tuple(cands[cf][lev])
            info[f'sel_{nm}_{lev}'] = dict(cfg=cf, ok=ok, rows=rows)
    del b1, b2
    # ---- kernel-localised: M4 (M3 scale; d, yhat), B3 (B3-0 scale; yhat), M5 (M5-0 scale; d, yhat)
    def stdz(x):
        v = x[:, 1:28]
        out = (x - np.nanmean(v)) / np.nanstd(v)
        out[:, 0] = np.nan
        return out
    Sd, Sy = stdz(d), stdz(yhat)
    kern = [('M4', 'M3', np.stack([Sd, Sy], -1)), ('B3', 'B3-0', Sy[..., None]), ('M5', 'M5-0', np.stack([Sd, Sy], -1))]
    if confirm:
        kern.insert(0, ('M4-sd', 'M3-sd', np.stack([Sd, Sy], -1)))
    for nm, base, Xst in kern:
        allc = kernel_all(e, sc[base], Xst, W, log)
        for lev in LEVELS:
            fbk = {}
            for cf, (bd, ess) in allc.items():
                fb = ess < ESS_MIN
                fbk[cf] = (np.where(fb, B[(base, lev)][0], bd[lev][0]), np.where(fb, B[(base, lev)][1], bd[lev][1]))
            cf, ok, rows = select(fbk, Y, lev)
            B[(nm, lev)] = fbk[cf]
            info[f'sel_{nm}_{lev}'] = dict(cfg=cf, ok=ok, rows=rows,
                                           fallback=float((allc[cf][1][JTEST] < ESS_MIN).mean()))
        del allc
        log(f'  {nm}')
    res = {(m, lev): evaluate(lo, hi, Y, lev, axes) for (m, lev), (lo, hi) in B.items()}
    return res, info
