"""Exploratory signal check (docs/conformal/04_MOE_SIGNAL_CHECK.md): expert-combination signals for conformal
calibration. PF1 only, W in {7, 14}, 90 %, asymmetric signed scores. Not a preregistered test.

Arrays: e (N, 56, 48) PF1 residuals (day 0 NaN); Zy (N, 56, 48) standardised y; E (N, 2688, 5) candidate errors.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.cluster import MiniBatchKMeans
from rpool.core import Cum, norm_Q, simplex_qp, loo_group_mean, trace_scale
from .pointfc import VS, ND
from .engine import S, H, DAY, K0, NDAYS, JTUNE, JTEST, oidx, truth


# ---- helpers copied verbatim from conformal/localised.py (pilot 02), so this module stands alone
PGRID = np.concatenate([np.linspace(0, 0.1, 300, endpoint=False), np.linspace(0.1, 0.9, 400, endpoint=False),
                        np.linspace(0.9, 1, 300)])
G = len(PGRID)


def trailing_scale(R, W):
    """s_d(i, slot) = mean |e| over days [max(1, d - W), d) for d = 2..55; d = 1 copies d = 2. (N, 56, S)"""
    N = R.shape[0]
    A = np.abs(R).reshape(N, ND, S, H).mean(3)
    A[:, 0] = 0
    C = np.cumsum(A, 1)                                             # C[:, t] = sum of days 0..t (day 0 = 0)
    s = np.full((N, ND, S), np.nan)
    for d in range(2, ND):
        lo = 1 if W is None else max(1, d - W)
        s[:, d] = (C[:, d - 1] - C[:, lo - 1]) / (d - lo)
    s[:, 1] = s[:, 2]
    return np.maximum(s, 1e-8)


def grid_quantile(M, T, grid, tau, side):
    """M (R, G) cumulative weight of scores <= grid[t]; T (R,) total weight; test-point mass 1 at +/-inf.
    Returns the weighted conformal quantile (R,), linear interpolation between grid points, clipped to the grid."""
    if side == 'hi':
        target = tau * (T + 1)
    else:
        target = tau * (T + 1) - 1
    ok = M >= target[:, None] - 1e-12
    t = np.argmax(ok, 1)
    none = ~ok.any(1)
    t0 = np.maximum(t - 1, 0)
    r = np.arange(len(M))
    m1, m0 = M[r, t], np.where(t > 0, M[r, t0], 0.0)
    g1, g0 = grid[t], np.where(t > 0, grid[t0], grid[0])
    frac = np.clip((target - m0) / np.maximum(m1 - m0, 1e-300), 0, 1)
    x = np.where(t > 0, g0 + frac * (g1 - g0), grid[0])
    x = np.where(none, grid[-1], x)
    if side == 'lo':
        x = np.where(target <= 0, grid[0], x)
    return x



LEV = 0.9
AL = 1 - LEV
TL, TH = AL / 2, 1 - AL / 2
TAUS4 = [0.5, 1.0, 2.0]
LAMS4 = [0.95, 1.0]
B4 = 1024
ESS_MIN = 100
VAL_FIT = slice(K0, 28)                  # days 8..27 for the M3 regression


# ------------------------------------------------------------------ signals
def risk_signal(E, choices, ds, w, choice, W_chosen=None):
    """r (N, 56, S) = sqrt(trace_scale(Q_slot) * w' Q~ w) at the AdaptV-chosen V; also the max |w - stored w|."""
    cum = Cum(E)
    N, M = cum.N, E.shape[2]
    glob = np.zeros(N, int)
    r_all = np.full((len(VS), N, ND, S), np.nan)
    w_all = np.full((len(VS), N, ND, S, M), np.nan)
    for vi, V in enumerate(VS):
        a, b = (float(x) for x in choices[f'{ds}_w{w}_V{V}|ab'])
        for k in range(1, ND):
            Qs, Qa = cum.Q(max(0, k - V), k)
            ts = trace_scale(Qs)                                             # (N, S)
            Qs, Qa = norm_Q(Qs), norm_Q(Qa)
            mix = (1 - a - b) * Qs                                           # same expression order as pointfc
            if a > 0:
                mix = mix + a * Qa[:, None]
            if b > 0:
                mix = mix + b * loo_group_mean(Qs, glob)
            wt = simplex_qp(mix)
            q = np.einsum('nsk,nskl,nsl->ns', wt, mix, wt)
            r_all[vi, :, k] = np.sqrt(np.maximum(ts * q, 1e-16))
            w_all[vi, :, k] = wt
    ii = np.clip(choice, 0, None)
    r = r_all[ii, np.arange(N)[:, None], np.arange(ND)[None]]
    wch = w_all[ii, np.arange(N)[:, None], np.arange(ND)[None]]
    r[:, 0] = np.nan
    chk = float(np.nanmax(np.abs(wch[:, 1:] - W_chosen[:, 1:]))) if W_chosen is not None else np.nan
    return r, chk


def disagreement(E):
    Er = E.reshape(E.shape[0], ND, DAY, E.shape[2])
    return Er.std(-1), np.abs(Er[..., 2] - Er[..., 4])        # d, |gbmG - gbmL| (lgbm:Global vs lgbm:Local)


# ------------------------------------------------------------------ evaluation on half-hour bounds
def evaluate(lo, hi, Y, ctx):
    """lo, hi (NDAYS, N, S, H) or (NDAYS, N, S); Y (NDAYS, N, S, H)."""
    if lo.ndim == 3:
        lo, hi = lo[..., None], hi[..., None]
    below, above = Y < lo, Y > hi
    cover = ~(below | above)
    width = np.broadcast_to(hi - lo, Y.shape)
    wink = width + (2 / AL) * ((lo - Y) * below + (Y - hi) * above)
    ax = (1, 2, 3)
    ct = cover[JTEST]
    out = dict(d_cover=cover.mean(ax), d_width=width.mean(ax), d_wink=wink.mean(ax),
               hh_cover=ct.mean((0, 2, 3)), hh_wink=wink[JTEST].mean((0, 2, 3)))
    out['dec_cover'] = np.bincount(ctx['ydec'].ravel(), ct.ravel(), 10) / np.bincount(ctx['ydec'].ravel(), minlength=10)
    out['ddec_cover'] = np.bincount(ctx['ddec'].ravel(), ct.ravel(), 10) / np.bincount(ctx['ddec'].ravel(), minlength=10)
    return out


def deciles(x):
    edges = np.quantile(x, np.linspace(0, 1, 11))
    return np.clip(np.searchsorted(edges, x, 'right') - 1, 0, 9)


def to_eval(a):
    """(N, 56, 48) -> (NDAYS, N, S, H) for days 8..55."""
    N = a.shape[0]
    return np.ascontiguousarray(a[:, K0:].reshape(N, NDAYS, S, H).transpose(1, 0, 2, 3))


# ------------------------------------------------------------------ pooled (unweighted) normalised conformal
def pooled_bounds(e, sig, W, own_scale=True):
    """per day k and slot: pooled scores z = e / sig over the window; bounds = sig(target) * order statistics.
    sig (N, 56, 48). own_scale=False: every calibration score of household i is divided by i's target-day scale
    (as C2 in pilot 01, where sig is constant within (i, slot, day))."""
    N = e.shape[0]
    lo = np.empty((NDAYS, N, S, H), np.float32)
    hi = np.empty((NDAYS, N, S, H), np.float32)
    for j, k in enumerate(range(K0, ND)):
        a = 1 if W is None else max(1, k - W)
        X = e[:, a:k].reshape(N, k - a, S, H)
        sg = sig[:, a:k].reshape(N, k - a, S, H) if own_scale else sig[:, k].reshape(N, 1, S, H)[..., :1]
        Z = (X / sg).transpose(2, 0, 1, 3).reshape(S, -1)
        Z.sort(1)
        n = Z.shape[1]
        st = sig[:, k].reshape(N, S, H)
        lo[j] = Z[:, oidx(n, TL, 'lo')][None, :, None] * st
        hi[j] = Z[:, oidx(n, TH, 'hi')][None, :, None] * st
    return lo, hi


# ------------------------------------------------------------------ M4: kernel-localised on (d, yhat)
def m4_all(e, sig, X4, W, log=print, B=B4):
    """returns {(tau, lam): (lo, hi, ess)} for all days 8..55 (no fallback applied); X4 (N, 56, 48, 2) standardised."""
    N = e.shape[0]
    V = X4[:, 1:28].reshape(-1, 2)
    V = V[np.all(np.isfinite(V), 1)]
    rng = np.random.default_rng(0)
    V = V[rng.choice(len(V), min(len(V), 200_000), replace=False)]
    km = MiniBatchKMeans(n_clusters=B, random_state=0, n_init=3, batch_size=8192).fit(V)
    flat = X4.reshape(-1, 2)
    ok = np.all(np.isfinite(flat), 1)
    lab = np.zeros(len(flat), np.int64)
    lab[ok] = km.predict(flat[ok])
    lab = lab.reshape(N, ND, DAY)
    C = km.cluster_centers_
    D2 = ((C[:, None] - C[None]) ** 2).sum(-1)
    K = {t: (np.exp(-D2 / (2 * t ** 2)), np.exp(-D2 / t ** 2)) for t in TAUS4}
    out = {(t, l): [np.empty((NDAYS, N, S, H), np.float32) for _ in range(2)] + [np.empty((NDAYS, N, S, H), np.float32)]
           for t in TAUS4 for l in LAMS4}
    for j, k in enumerate(range(K0, ND)):
        a = 1 if W is None else max(1, k - W)
        nd = k - a
        Z = (e[:, a:k] / sig[:, a:k]).reshape(N, nd, S, H)
        Lb = lab[:, a:k].reshape(N, nd, S, H)
        ages = np.broadcast_to((k - np.arange(a, k)).astype(float)[None, :, None], (N, nd, H))
        st = sig[:, k].reshape(N, S, H)
        lt = lab[:, k].reshape(N, S, H)
        for s in range(S):
            z = Z[:, :, s].ravel()
            grid = np.quantile(z, PGRID)
            p = np.searchsorted(grid, z, 'left')
            idx = Lb[:, :, s].ravel() * G + p
            cb = Lb[:, :, s].ravel()
            ag = ages.ravel()
            for l in LAMS4:
                wa = l ** ag
                Hl = np.cumsum(np.bincount(idx, wa, B * G).reshape(B, G), 1)
                n2 = np.bincount(cb, wa ** 2, B)
                for t in TAUS4:
                    Kc, Kc2 = K[t]
                    Mb = Kc @ Hl
                    Tb = Mb[:, -1].copy()
                    ess = Tb ** 2 / np.maximum(Kc2 @ n2, 1e-300)
                    ql = grid_quantile(Mb, Tb, grid, TL, 'lo')
                    qh = grid_quantile(Mb, Tb, grid, TH, 'hi')
                    bt = lt[:, s]
                    o = out[(t, l)]
                    o[0][j][:, s] = ql[bt] * st[:, s]
                    o[1][j][:, s] = qh[bt] * st[:, s]
                    o[2][j][:, s] = ess[bt]
        if j % 12 == 0:
            log(f'    M4 day {k}')
    return out, lab, C


def m4_exact_check(e, sig, X4, W, lab, C, tau, lam, days=range(28, 56)):
    """exact weighted quantile (unquantised states) vs the quantised version for one (tau, lam): mean |diff| / width."""
    N = e.shape[0]
    for k in days:
        a = 1 if W is None else max(1, k - W)
        nd = k - a
        Z = (e[:, a:k] / sig[:, a:k]).reshape(N, nd, S, H)
        Xs = X4[:, a:k].reshape(N, nd, S, H, 2)
        Xt = X4[:, k].reshape(N, S, H, 2)
        Y = e[:, k].reshape(N, S, H)
        ages = np.broadcast_to((k - np.arange(a, k)).astype(float)[None, :, None], (N, nd, H))
        for s in range(S):
            z = Z[:, :, s].ravel()
            o = np.argsort(z)
            zs = z[o]
            xg = Xs[:, :, s].reshape(-1, 2)[o]
            ag = ages.ravel()[o]
            xt = Xt[:, s].reshape(-1, 2)
            # chunk targets
            for c0 in range(0, len(xt), 2000):
                xc = xt[c0:c0 + 2000]
                d2 = (xc ** 2).sum(1)[:, None] + (xg ** 2).sum(1)[None] - 2 * xc @ xg.T
                w = np.exp(-np.maximum(d2, 0) / (2 * tau ** 2)) * (lam ** ag)[None]
                cw = np.cumsum(w, 1)
                T = cw[:, -1]
                il = np.argmax(cw >= (TL * (T + 1) - 1)[:, None] - 1e-12, 1)
                ih = np.argmax(cw >= (TH * (T + 1))[:, None] - 1e-12, 1)
                ql = np.where(TL * (T + 1) - 1 <= 0, zs[0], zs[il])
                qh = np.where((cw[:, -1] >= TH * (T + 1) - 1e-12), zs[ih], zs[-1])
                stt = sig[:, k].reshape(N, S, H)[:, s].ravel()[c0:c0 + 2000]
                ess = T ** 2 / np.maximum((w ** 2).sum(1), 1e-300)
                yield dict(lo=ql * stt, hi=qh * stt, ess=ess, i0=c0, k=k, s=s)


# ------------------------------------------------------------------ main per (window, W)
def run(e, Zy, E, r, W, log=print, exact_check=False):
    N = e.shape[0]
    d, gap = disagreement(E)
    yhat = Zy - e
    s = trailing_scale(e, W)                                        # (N, 56, S)
    s_h = np.repeat(s, H, 2)                                        # (N, 56, 48)
    r_h = np.repeat(r, H, 2)
    Y = truth(e)
    tdec = lambda x: np.ascontiguousarray(deciles(x[:, 28:]).reshape(N, 28, S, H).transpose(1, 0, 2, 3))
    ctx = dict(ydec=tdec(yhat), ddec=tdec(d))
    res, info = {}, {}
    # ---- step 1 data: per-household Spearman on test days, and a random pooled sample
    sig_names = dict(r=r_h, d=d, gap=gap, yhat=yhat, s=s_h)
    ae = np.abs(e[:, 28:]).reshape(N, -1)
    ra = rankdata(ae, axis=1)
    hh = {}
    for nm, x in sig_names.items():
        rx = rankdata(x[:, 28:].reshape(N, -1), axis=1)
        a_ = ra - ra.mean(1, keepdims=True); b_ = rx - rx.mean(1, keepdims=True)
        hh[nm] = (a_ * b_).sum(1) / np.sqrt((a_ ** 2).sum(1) * (b_ ** 2).sum(1))
    info['hh_spearman'] = hh
    rng = np.random.default_rng(1)
    m = min(N * 28 * DAY, 300_000)
    pick = rng.choice(N * 28 * DAY, m, replace=False)
    info['sample'] = {nm: x[:, 28:].reshape(-1)[pick].astype(np.float32) for nm, x in sig_names.items()}
    info['sample']['abs_e'] = np.abs(e[:, 28:]).reshape(-1)[pick].astype(np.float32)
    # ---- C2 (= M2): pilot-01 definition (target-day scale for all window scores)
    lo, hi = pooled_bounds(e, s_h, W, own_scale=False)
    res['C2'] = evaluate(lo, hi, Y, ctx)
    # ---- M1: e / r (own issue-time scale per score)
    lo, hi = pooled_bounds(e, r_h, W)
    res['M1'] = evaluate(lo, hi, Y, ctx)
    log('  C2, M1 done')
    # ---- M3: log sigma = b0 + b1 log s + b2 log r + b3 log(d + c), fitted on days 8..27
    c = float(np.median(d[:, VAL_FIT]))
    feats = lambda sl: np.stack([np.ones_like(s_h[:, sl]), np.log(s_h[:, sl]), np.log(r_h[:, sl]),
                                 np.log(d[:, sl] + c)], -1)
    Xf, yf = feats(VAL_FIT).reshape(-1, 4), np.log(np.abs(e[:, VAL_FIT])).reshape(-1)
    ok = np.isfinite(yf) & np.all(np.isfinite(Xf), 1)
    beta = np.linalg.lstsq(Xf[ok], yf[ok], rcond=None)[0]
    sig3 = np.full_like(e, np.nan)
    sig3[:, 1:] = np.exp(feats(slice(1, ND)) @ beta)
    info['m3'] = dict(beta=beta, c=c, r2=1 - np.var(yf[ok] - Xf[ok] @ beta) / np.var(yf[ok]))
    lo3, hi3 = pooled_bounds(e, sig3, W)
    res['M3'] = evaluate(lo3, hi3, Y, ctx)
    # ablations of M3 (which signal does the work): s only, s + r, s + d
    for nm, cols in (('M3[s]', [0, 1]), ('M3[s+r]', [0, 1, 2]), ('M3[s+d]', [0, 1, 3])):
        bb = np.linalg.lstsq(Xf[ok][:, cols], yf[ok], rcond=None)[0]
        sg = np.full_like(e, np.nan)
        sg[:, 1:] = np.exp(feats(slice(1, ND))[..., cols] @ bb)
        info[f'beta_{nm}'] = bb
        lo, hi = pooled_bounds(e, sg, W)
        res[nm] = evaluate(lo, hi, Y, ctx)
    log('  M3 (+ ablations) done')
    # ---- M4
    def stdz(x):
        v = x[:, 1:28]
        return (x - np.nanmean(v)) / np.nanstd(v)
    X4 = np.stack([stdz(d), stdz(yhat)], -1)
    X4[:, 0] = np.nan
    allc, lab, C = m4_all(e, sig3, X4, W, log)
    rows = []
    for (t, l), (lo, hi, ess) in allc.items():
        fb = ess < ESS_MIN
        lo = np.where(fb, lo3, lo); hi = np.where(fb, hi3, hi)
        Yt = Y[JTUNE]
        cov = (~((Yt < lo[JTUNE]) | (Yt > hi[JTUNE]))).mean()
        wk = ((hi - lo)[JTUNE] + (2 / AL) * ((lo[JTUNE] - Yt) * (Yt < lo[JTUNE]) + (Yt - hi[JTUNE]) * (Yt > hi[JTUNE]))).mean()
        rows.append(((t, l), wk, cov))
    okr = [x for x in rows if abs(x[2] - LEV) <= 0.01]
    best = min(okr, key=lambda x: x[1]) if okr else min(rows, key=lambda x: abs(x[2] - LEV))
    t, l = best[0]
    lo, hi, ess = allc[(t, l)]
    fb = ess < ESS_MIN
    res['M4'] = evaluate(np.where(fb, lo3, lo), np.where(fb, hi3, hi), Y, ctx)
    info['m4'] = dict(cfg=(t, l), coverage_ok=bool(okr), tune=rows,
                      fallback_by_cfg={cf: float(np.mean(v[2][JTEST] < ESS_MIN)) for cf, v in allc.items()},
                      fallback=float(fb[JTEST].mean()), ess_pct=np.percentile(ess[JTEST], [5, 50, 95]))
    log(f'  M4 done: cfg {(t, l)}')
    if exact_check:
        num = den = 0.0
        ce = ca = n = 0
        loq, hiq, essq = allc[(t, l)]
        for it in m4_exact_check(e, sig3, X4, W, lab, C, t, l):
            j = it['k'] - K0
            sl = slice(it['i0'], it['i0'] + len(it['lo']))
            al_ = loq[j][:, it['s']].reshape(-1)[sl]; ah_ = hiq[j][:, it['s']].reshape(-1)[sl]
            fa = essq[j][:, it['s']].reshape(-1)[sl] < ESS_MIN
            fe = it['ess'] < ESS_MIN
            l3 = lo3[j][:, it['s']].reshape(-1)[sl]; h3 = hi3[j][:, it['s']].reshape(-1)[sl]
            el, eh = np.where(fe, l3, it['lo']), np.where(fe, h3, it['hi'])
            al_, ah_ = np.where(fa, l3, al_), np.where(fa, h3, ah_)
            y = Y[j][:, it['s']].reshape(-1)[sl]
            num += np.abs(al_ - el).sum() + np.abs(ah_ - eh).sum(); den += 2 * (eh - el).sum()
            ce += ((y >= el) & (y <= eh)).sum(); ca += ((y >= al_) & (y <= ah_)).sum(); n += len(y)
        info['m4_exact'] = dict(cfg=(t, l), mad_rel_width=num / den, cover_exact=ce / n, cover_approx=ca / n)
        log(f'  M4 exact check: {info["m4_exact"]}')
    return res, info
