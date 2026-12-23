"""State-localised, cross-household weighted conformal intervals (docs/conformal/02_PILOT2_PLAN.md).

Weighted conformal quantile with a test-point mass (+inf for the upper, -inf for the lower bound); weights
lambda^(age in days) * K(state_g, state_target), Gaussian K on standardised states. Pooled components use states
quantised to B k-means centroids (fitted on validation-day states) and score CDFs on a 1,000-point pool-quantile
grid; C7-own's extra own-score term and C5 are exact. ESS floor 100 -> C2 fallback (C6, C7, C7-own, C8 only).
"""
import os
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from .engine import Cal, truth, evaluate, oidx, S, H, DAY, ND, K0, NDAYS, JTUNE, JTEST, LEVELS

TAUS = [0.1, 0.25, 0.5, 1.0, 2.0]
LAMS = [0.90, 0.95, 0.99, 1.0]
LAM5 = [0.80, 0.90, 0.95, 0.99]
KAPPAS = [0, 1, 4]
MS = [0.0, 0.25, 0.5, 0.75, 1.0]
B = int(os.environ.get("CONF2_B", 256))
ESS_MIN = 100
PGRID = np.concatenate([np.linspace(0, 0.1, 300, endpoint=False), np.linspace(0.1, 0.9, 400, endpoint=False),
                        np.linspace(0.9, 1, 300)])
G = len(PGRID)
TUNE_DAYS = list(range(K0 + JTUNE.start, K0 + JTUNE.stop))      # 14..27
ALL_DAYS = list(range(K0, ND))                                   # 8..55


# ------------------------------------------------------------------ states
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


def make_states(kind, st, R, Zy, s, ds):
    """standardised state arrays (N, 56, S, dim)."""
    N = R.shape[0]
    if kind == 'C6':
        X = np.concatenate([st['W'], np.broadcast_to(st['Vonehot'][:, :, None, :], (N, ND, S, 4))], -1)
    else:
        yhat = (Zy - R).reshape(N, ND, S, H).mean(3)
        cols = [yhat, np.log(s)]
        if ds == 'london':
            cols.append(np.broadcast_to(st['temp'][None], (N, ND, S)))
        cols.append(np.broadcast_to(st['off'][None, :, None], (N, ND, S)))
        X = np.stack(cols, -1)
    X = X.astype(np.float64)
    V = X[:, 1:28].reshape(-1, X.shape[-1])
    mu, sd = np.nanmean(V, 0), np.nanstd(V, 0)
    sd[sd < 1e-12] = 1.0
    return (X - mu) / sd


def quantise(X, seed=0):
    V = X[:, 1:28].reshape(-1, X.shape[-1])
    V = V[np.all(np.isfinite(V), 1)]
    rng = np.random.default_rng(seed)
    if len(V) > 200_000:
        V = V[rng.choice(len(V), 200_000, replace=False)]
    km = MiniBatchKMeans(n_clusters=B, random_state=seed, n_init=3, batch_size=8192).fit(V)
    flat = X.reshape(-1, X.shape[-1])
    lab = np.zeros(len(flat), np.int64)
    ok = np.all(np.isfinite(flat), 1)
    lab[ok] = km.predict(flat[ok])
    return km.cluster_centers_, lab.reshape(X.shape[:-1])            # (B, dim), (N, 56, S)


# ------------------------------------------------------------------ weighted quantiles on a grid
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


def weighted_sorted_quantile(z, w, tau, side):
    """exact weighted conformal quantile; z (..., n) sorted ascending with weights w (..., n); test mass 1."""
    cw = np.cumsum(w, -1)
    T = cw[..., -1]
    target = tau * (T + 1) if side == 'hi' else tau * (T + 1) - 1
    ok = cw >= target[..., None] - 1e-12
    i = np.argmax(ok, -1)
    x = np.take_along_axis(z, i[..., None], -1)[..., 0]
    if side == 'hi':
        x = np.where(ok.any(-1), x, z[..., -1])
    else:
        x = np.where(target <= 0, z[..., 0], x)
    return x


# ------------------------------------------------------------------ pooled localised component for one (day, slot)
class SlotPool:
    def __init__(self, z, cidx_win, nd):
        """z (N, nd, H) scaled scores; cidx_win (N, nd) centroid of each score's (household, day).
        Per recency lambda, the day-weighted counts per (centroid, grid bin) are built directly (weighted bincount),
        so memory is O(B * G) rather than O(B * nd * G)."""
        self.nd = nd
        self.grid = np.quantile(z, PGRID)
        p = np.searchsorted(self.grid, z.ravel(), 'left')
        self.cg = np.repeat(cidx_win.ravel(), H) * G + p                     # (centroid, bin) id per score
        self.c = np.repeat(cidx_win.ravel(), H)
        self.day = np.tile(np.repeat(np.arange(nd), H), z.shape[0])          # window-day index per score
        self._L = {}

    def mix(self, Kc, Kc2, ages, lam):
        """per-centroid (target) cumulative weights (B, G), totals (B,), sums of squared weights (B,)."""
        if lam not in self._L:
            wd = (lam ** ages)[self.day]
            Hl = np.cumsum(np.bincount(self.cg, wd, B * G).reshape(B, G), 1)
            self._L[lam] = (Hl, np.bincount(self.c, wd ** 2, B))
        Hl, n2 = self._L[lam]
        Mb = Kc @ Hl
        return Mb, Mb[:, -1].copy(), Kc2 @ n2


def own_term(z_own, Xown, Xt, ages, lam, tau, grid):
    """exact own-score cumulative weights on the grid. z_own (N, nd, H); Xown (N, nd, dim); Xt (N, dim)."""
    N, nd, _ = z_own.shape
    d2 = ((Xown - Xt[:, None, :]) ** 2).sum(-1)
    w = (lam ** ages)[None, :] * np.exp(-d2 / (2 * tau ** 2))                   # (N, nd)
    p = np.searchsorted(grid, z_own.reshape(N, -1), 'left')
    wr = np.repeat(w, H, 1)
    M = np.zeros((N, G))
    np.add.at(M, (np.repeat(np.arange(N), nd * H), p.ravel()), wr.ravel())
    M = np.cumsum(M, 1)
    return M, w.sum(1) * H, (w ** 2).sum(1) * H


# ------------------------------------------------------------------ main
def c5_bounds(z, sc_slot, ages, lam, taus):
    """exact C5 (own household x slot, recency weights). z (N, nd, H) scaled scores. Returns {(tau, side): (N,)}."""
    N, nd, _ = z.shape
    zo = z.reshape(N, -1)
    order = np.argsort(zo, 1)
    zs = np.take_along_axis(zo, order, 1)
    wv = np.repeat(lam ** ages, H)[order]
    return {(t, sd): weighted_sorted_quantile(zs, wv, t, sd) * sc_slot for t, sd in taus}


def run(R, Zy, st, lab4, ds, W, pilot1_sel, log=print, cfg_override=None, taus7=TAUS, with_c6=False):
    """with_c6=False: deviation D1 (C6 dropped). taus7: C7 / C7-own tau grid (D2: restricted if not valid)."""
    KINDS = ('C6', 'C7') if with_c6 else ('C7',)
    NEWM = (['C6'] if with_c6 else []) + ['C7', 'C7-own']
    N = R.shape[0]
    Y = truth(R)
    s = trailing_scale(R, W)
    states = {k: make_states(k, st, R, Zy, s, ds) for k in KINDS}
    cidx, kern = {}, {}
    for k, X in states.items():
        cents, cidx[k] = quantise(X)
        D2 = ((cents[:, None] - cents[None]) ** 2).sum(-1)
        kern[k] = {t: (np.exp(-D2 / (2 * t ** 2)), np.exp(-D2 / t ** 2)) for t in TAUS}
    log(f'  states/quantisation done (W={W})')
    sides = [(lv, sd, (1 - lv) / 2 if sd == 'lo' else 1 - (1 - lv) / 2) for lv in LEVELS for sd in ('lo', 'hi')]

    def window(k):
        lo = 1 if W is None else max(1, k - W)
        return lo, k - lo, (k - np.arange(lo, k)).astype(float)

    def slot_bounds(k, slot, z, sc_slot, c2lo, c2hi, Xs, lo, nd, ages, pools, todo):
        """bounds for the requested configurations. todo: list of (m, cfg). Returns {(m, cfg, lev): (lo, hi, ess)}."""
        out = {}
        for m, cf in todo:
            if m == 'C5':
                q = c5_bounds(z, sc_slot, ages, cf[0], [(t, sd) for _, sd, t in sides])
                for lv, sd, t in sides[::2]:
                    out[(m, cf, lv)] = (q[((1 - lv) / 2, 'lo')], q[(1 - (1 - lv) / 2, 'hi')], None)
                continue
            kind = 'C6' if m == 'C6' else 'C7'
            pool = pools[kind]
            bt = cidx[kind][:, k, slot]
            tau, lam = cf[0], cf[1]
            kp = cf[2] if m == 'C7-own' else 0
            Kc, Kc2 = kern[kind][tau]
            Mb, Tb, Sq = pool.mix(Kc, Kc2, ages, lam)
            if kp == 0:                                    # per-centroid quantiles, then index the targets
                ess = (Tb ** 2 / np.maximum(Sq, 1e-300))[bt]
                for lv in LEVELS:
                    al = 1 - lv
                    ql = grid_quantile(Mb, Tb, pool.grid, al / 2, 'lo')[bt] * sc_slot
                    qh = grid_quantile(Mb, Tb, pool.grid, 1 - al / 2, 'hi')[bt] * sc_slot
                    out[(m, cf, lv)] = (ql, qh, ess)
            else:
                Mo, To, Sqo = own_term(z, Xs[:, lo:k], Xs[:, k], ages, lam, tau, pool.grid)
                Mt = Mb[bt] + kp * Mo
                Tt = Tb[bt] + kp * To
                ess = Tt ** 2 / np.maximum(Sq[bt] + ((1 + kp) ** 2 - 1) * Sqo, 1e-300)
                for lv in LEVELS:
                    al = 1 - lv
                    ql = grid_quantile(Mt, Tt, pool.grid, al / 2, 'lo') * sc_slot
                    qh = grid_quantile(Mt, Tt, pool.grid, 1 - al / 2, 'hi') * sc_slot
                    out[(m, cf, lv)] = (ql, qh, ess)
        for key, (ql, qh, ess) in list(out.items()):
            if ess is not None:
                fb = ess < ESS_MIN
                lv = key[2]
                out[key] = (np.where(fb, c2lo[lv], ql), np.where(fb, c2hi[lv], qh), ess)
        return out

    def day_slots(k, todo_fn):
        lo, nd, ages = window(k)
        c = Cal(R, k, W, lab4)
        sc = c.sc                                                     # (N, S) = trailing mean |e| (same window)
        X = R[:, lo:k].reshape(N, nd, S, H)
        c2 = {lv: (c.q2((1 - lv) / 2, 'lo'), c.q2(1 - (1 - lv) / 2, 'hi')) for lv in LEVELS}
        for slot in range(S):
            z = X[:, :, slot] / sc[:, slot, None, None]
            pools = {kd: SlotPool(z, cidx[kd][:, lo:k, slot], nd) for kd in KINDS}
            out = slot_bounds(k, slot, z, sc[:, slot], {lv: c2[lv][0][:, slot] for lv in LEVELS},
                              {lv: c2[lv][1][:, slot] for lv in LEVELS}, states['C7'][:, :, slot], lo, nd, ages,
                              pools, todo_fn(slot))
            yield c, slot, out

    # ---------------- pass A: tuning days, all configurations
    grid_cfgs = {'C5': [(l,) for l in LAM5],
                 'C7': [(t, l) for t in taus7 for l in LAMS],
                 'C7-own': [(t, l, kp) for t in taus7 for l in LAMS for kp in KAPPAS]}
    if with_c6:
        grid_cfgs['C6'] = [(t, l) for t in TAUS for l in LAMS]
    if cfg_override:
        grid_cfgs = cfg_override
    todoA = [(m, cf) for m, L in grid_cfgs.items() for cf in L if not (m == 'C7-own' and cf[2] == 0)]
    acc = {}
    for k in TUNE_DAYS:
        yk_all = R[:, k].reshape(N, S, H)
        for c, slot, out in day_slots(k, lambda slot: todoA):
            yk = yk_all[:, slot]
            for (m, cf, lv), (ql, qh, _) in out.items():
                al = 1 - lv
                L, U = ql[:, None], qh[:, None]
                below, above = yk < L, yk > U
                wink = (U - L) + (2 / al) * ((L - yk) * below + (yk - U) * above)
                a = acc.setdefault((m, cf, lv), np.zeros(3))
                a[0] += wink.sum(); a[1] += (~(below | above)).sum(); a[2] += wink.size
        log(f'    tune day {k}')
    for (m, cf, lv), a in list(acc.items()):                        # C7-own with kappa = 0 is C7
        if m == 'C7':
            acc[('C7-own', (cf[0], cf[1], 0), lv)] = a

    def choose(rows, lev):
        ok = [r for r in rows if abs(r[2] - lev) <= 0.01]
        if ok:
            return min(ok, key=lambda r: r[1])[0], True
        return min(rows, key=lambda r: abs(r[2] - lev))[0], False
    sel = {}
    for m in grid_cfgs:
        for lv in LEVELS:
            rows = [(cf, a[0] / a[2], a[1] / a[2]) for (mm, cf, ll), a in acc.items() if mm == m and ll == lv]
            cf, ok = choose(rows, lv)
            sel[(m, lv)] = dict(cfg=cf, coverage_ok=ok, tune=[dict(cfg=r[0], wink=r[1], cover=r[2]) for r in rows])
    log(f'  pass A (tuning) done (W={W})')

    # ---------------- pass B: all days, chosen configurations + references
    names = ['C0', 'C2', 'C3', 'C4', 'C5'] + NEWM
    bnd = {(m, lv): [np.empty((NDAYS, N, S), np.float32) for _ in range(2)] for m in names for lv in LEVELS}
    essv = {(m, lv): np.full((NDAYS, N, S), np.nan, np.float32) for m in NEWM for lv in LEVELS}

    def todoB(slot):
        t = []
        for m in ['C5'] + NEWM:
            for lv in LEVELS:
                cf = sel[(m, lv)]['cfg']
                mm = m
                if m == 'C7-own' and cf[2] == 0:
                    mm, cf = 'C7', (cf[0], cf[1])
                if (mm, cf) not in t:
                    t.append((mm, cf))
        return t
    for j, k in enumerate(ALL_DAYS):
        for c, slot, out in day_slots(k, todoB):
            if slot == 0:
                for lv in LEVELS:
                    al = 1 - lv
                    tl, th = al / 2, 1 - al / 2
                    for m, f in (('C0', c.q0), ('C2', c.q2), ('C3', c.q3)):
                        bnd[(m, lv)][0][j], bnd[(m, lv)][1][j] = f(tl, 'lo'), f(th, 'hi')
                    p1 = pilot1_sel[('asym', lv, 'C4')]
                    a_, b_ = p1['a'], p1['b']
                    bnd[('C4', lv)][0][j] = (1 - a_ - b_) * c.q0(tl, 'lo') + a_ * c.q1(tl, 'lo') + b_ * c.q2(tl, 'lo')
                    bnd[('C4', lv)][1][j] = (1 - a_ - b_) * c.q0(th, 'hi') + a_ * c.q1(th, 'hi') + b_ * c.q2(th, 'hi')
            for m in ['C5'] + NEWM:
                for lv in LEVELS:
                    cf = sel[(m, lv)]['cfg']
                    key = ('C7', (cf[0], cf[1]), lv) if (m == 'C7-own' and cf[2] == 0) else (m, cf, lv)
                    ql, qh, ess = out[key]
                    bnd[(m, lv)][0][j][:, slot], bnd[(m, lv)][1][j][:, slot] = ql, qh
                    if ess is not None:
                        essv[(m, lv)][j][:, slot] = ess
        if j % 8 == 0:
            log(f'    pass B day {k}')
    # C8: (1 - m) C0 + m C7 (C7 frozen at its choice); cells where C7's ESS < floor fall back to C2 when m > 0
    for lv in LEVELS:
        fb = essv[('C7', lv)] < ESS_MIN

        def mix(mm, i, sl=slice(None)):
            v = (1 - mm) * bnd[('C0', lv)][i][sl] + mm * bnd[('C7', lv)][i][sl]
            return np.where(fb[sl], bnd[('C2', lv)][i][sl], v) if mm > 0 else v
        rows = []
        for mm in MS:
            r = evaluate(mix(mm, 0, JTUNE), mix(mm, 1, JTUNE), Y[JTUNE], 1 - lv)
            rows.append(((mm,), r['d_wink'].mean(), r['d_cover'].mean()))
        cf, ok = choose(rows, lv)
        sel[('C8', lv)] = dict(cfg=cf, coverage_ok=ok, tune=[dict(cfg=r[0], wink=r[1], cover=r[2]) for r in rows])
        bnd[('C8', lv)] = [mix(cf[0], 0), mix(cf[0], 1)]
        essv[('C8', lv)] = essv[('C7', lv)] if cf[0] > 0 else np.full_like(essv[('C7', lv)], np.inf)
    # ---------------- evaluation (+ coverage by forecast-level decile, ESS / fallback)
    yhat_test = (Zy - R)[:, 28:]                                                   # (N, 28, 48)
    edges = np.quantile(yhat_test, np.linspace(0, 1, 11))
    dec = np.clip(np.searchsorted(edges, yhat_test, 'right') - 1, 0, 9)
    dec = dec.reshape(N, 28, S, H).transpose(1, 0, 2, 3)                             # (28, N, S, H)
    yt = Y[JTEST]
    res = {}
    for (m, lv), (lo_, hi_) in bnd.items():
        r = evaluate(lo_, hi_, Y, 1 - lv)
        cov = ~((yt < lo_[JTEST][..., None]) | (yt > hi_[JTEST][..., None]))
        r['dec_cover'] = np.bincount(dec.ravel(), cov.ravel(), 10) / np.bincount(dec.ravel(), minlength=10)
        r['tune_wink'] = float(r['d_wink'][JTUNE].mean())
        if (m, lv) in essv:
            e = essv[(m, lv)][JTEST].ravel()
            r['fallback'] = float(np.mean(e < ESS_MIN))
            r['ess_pct'] = np.percentile(e, [5, 50, 95])
        res[('asym', lv, m)] = r
    log(f'  pass B + evaluation done (W={W})')
    return res, sel
