"""Online conformal intervals for one (window, point forecast, W) — docs/conformal/00_PILOT_PLAN.md §3–5.

Residuals R (N, 56, 48), day 0 NaN. Intervals for days 8..55 (48 days); tuning days 14..27, test days 28..55.
Calibration window for day k: days [max(1, k - W), k) (W = None: expanding, [1, k)).
"""
import numpy as np
from scipy.stats import norm

S, H, DAY, ND = 8, 6, 48, 56
K0 = 8
NDAYS = ND - K0
JTUNE = slice(14 - K0, 28 - K0)
JTEST = slice(28 - K0, ND - K0)
LEVELS = [0.80, 0.90, 0.95]
G5 = [0.0, 0.25, 0.5, 0.75, 1.0]
AB = [(a, b) for a in G5 for b in G5 if a + b <= 1 + 1e-9]
GAMMAS = [0.001, 0.005, 0.01, 0.05]
EPS = 1e-9


def oidx(n, tau, side):
    """0-based order-statistic index of the finite-sample conformal quantile (plan §3)."""
    x = (n + 1) * np.asarray(tau, float)
    i = np.ceil(x - EPS) if side == 'hi' else np.floor(x + EPS)
    return (np.clip(i, 1, n) - 1).astype(np.int64)


class Cal:
    """calibration structures for day k (scores of days < k only)."""

    def __init__(self, R, k, W, lab):
        lo = 1 if W is None else max(1, k - W)
        X = R[:, lo:k]                                              # (N, nd, 48)
        N, nd, _ = X.shape
        self.N = N
        Xs = X.reshape(N, nd, S, H).transpose(0, 2, 1, 3).reshape(N, S, nd * H)
        self.n0, self.n1 = nd * H, nd * DAY
        self.s0 = np.sort(Xs, -1)
        self.s1 = np.sort(X.reshape(N, -1), -1)
        self.a0 = np.sort(np.abs(Xs), -1)
        self.a1 = np.sort(np.abs(X.reshape(N, -1)), -1)
        self.sc = np.maximum(np.abs(Xs).mean(-1), 1e-8)            # (N, S) local scale
        self.sd = Xs.std(-1, ddof=1)
        Z = Xs / self.sc[..., None]
        self.p2 = np.sort(Z.transpose(1, 0, 2).reshape(S, -1), -1)
        self.p2r = np.sort(Xs.transpose(1, 0, 2).reshape(S, -1), -1)
        self.ap2 = np.sort(np.abs(Z).transpose(1, 0, 2).reshape(S, -1), -1)
        self.ap2r = np.sort(np.abs(Xs).transpose(1, 0, 2).reshape(S, -1), -1)
        self.lab = lab
        self.p3, self.ap3 = {}, {}
        for c in np.unique(lab):
            Zc = Z[lab == c].transpose(1, 0, 2).reshape(S, -1)
            self.p3[c] = np.sort(Zc, -1)
            self.ap3[c] = np.sort(np.abs(Zc), -1)

    # ---- quantiles; tau scalar or (N,) per household. returns (N, S)
    def q0(self, tau, side, ab=False):
        arr = self.a0 if ab else self.s0
        idx = np.broadcast_to(oidx(self.n0, tau, side), (self.N,)) if np.ndim(tau) else \
            np.full(self.N, oidx(self.n0, tau, side))
        return np.take_along_axis(arr, np.repeat(idx[:, None, None], S, 1), -1)[..., 0]

    def q1(self, tau, side, ab=False):
        arr = self.a1 if ab else self.s1
        idx = np.broadcast_to(oidx(self.n1, tau, side), (self.N,))
        return np.repeat(np.take_along_axis(arr, idx[:, None], 1), S, 1)

    def _pool(self, P, tau, side):
        n = P.shape[1]
        idx = np.broadcast_to(oidx(n, tau, side), (self.N,))
        return P[np.arange(S)[None, :], idx[:, None]]                # (N, S)

    def q2(self, tau, side, ab=False):
        return self._pool(self.ap2 if ab else self.p2, tau, side) * self.sc

    def q2r(self, tau, side, ab=False):
        return self._pool(self.ap2r if ab else self.p2r, tau, side)

    def q3(self, tau, side, ab=False):
        out = np.empty((self.N, S))
        tau = np.broadcast_to(np.asarray(tau, float), (self.N,))
        for c, P in (self.ap3 if ab else self.p3).items():
            m = self.lab == c
            idx = oidx(P.shape[1], tau[m], side)
            out[m] = P[np.arange(S)[None, :], idx[:, None]]
        return out * self.sc


def truth(R):
    """(NDAYS, N, S, H) residuals of the interval days."""
    N = R.shape[0]
    return np.ascontiguousarray(R[:, K0:].reshape(N, NDAYS, S, H).transpose(1, 0, 2, 3))


def evaluate(lo, hi, Y, alpha, days=slice(None)):
    """lo, hi (nd, N, S) bounds on the residual scale; Y (nd, N, S, H). Returns per-day means and per-household /
    per-slot test summaries (only meaningful when days = test)."""
    L, U, Yd = lo[days][..., None], hi[days][..., None], Y[days]
    below, above = Yd < L, Yd > U
    cover = ~(below | above)
    width = np.broadcast_to(U - L, Yd.shape)
    wink = width + (2 / alpha) * ((L - Yd) * below + (Yd - U) * above)
    tl, th = alpha / 2, 1 - alpha / 2
    pin_lo = (tl - below) * (Yd - L)
    pin_hi = (th - (Yd < U)) * (Yd - U)
    ax = (1, 2, 3)
    return dict(d_cover=cover.mean(ax), d_width=width.mean(ax), d_wink=wink.mean(ax), d_pinlo=pin_lo.mean(ax),
                d_pinhi=pin_hi.mean(ax), d_below=below.mean(ax), d_above=above.mean(ax),
                hh_cover=cover.mean((0, 2, 3)), hh_wink=wink.mean((0, 2, 3)), hh_width=width.mean((0, 2, 3)),
                slot_cover=cover.mean((0, 1, 3)))


def run(R, lab, W, log=print):
    """all methods for one (window, point forecast, W). Returns {key: metrics dict}, selections."""
    Y = truth(R)
    N = R.shape[0]
    store = {}                                       # name -> (lo, hi) arrays (NDAYS, N, S) float32
    names_a = ['C0', 'C1', 'C2', 'C2-raw', 'C3', 'G']
    names_s = ['C0', 'C1', 'C2', 'C2-raw', 'C3']
    comp = {}
    for li, lev in enumerate(LEVELS):
        for nm in names_a:
            store[('asym', lev, nm)] = [np.empty((NDAYS, N, S), np.float32) for _ in range(2)]
        for nm in names_s:
            store[('sym', lev, nm)] = [np.empty((NDAYS, N, S), np.float32) for _ in range(2)]
    # ---------------- pass 1: nominal quantiles
    for j, k in enumerate(range(K0, ND)):
        c = Cal(R, k, W, lab)
        for lev in LEVELS:
            al = 1 - lev
            tl, th = al / 2, 1 - al / 2
            for nm, f in (('C0', c.q0), ('C1', c.q1), ('C2', c.q2), ('C2-raw', c.q2r), ('C3', c.q3)):
                st = store[('asym', lev, nm)]
                st[0][j], st[1][j] = f(tl, 'lo'), f(th, 'hi')
                q = f(lev, 'hi', ab=True)
                st = store[('sym', lev, nm)]
                st[0][j], st[1][j] = -q, q
            z = norm.ppf(th)
            st = store[('asym', lev, 'G')]
            st[0][j], st[1][j] = -z * c.sd, z * c.sd
    res, sel = {}, {}
    for key, (lo, hi) in store.items():
        res[key] = evaluate(lo, hi, Y, 1 - key[1])
    # C4: shared (a, b) chosen on tuning days by mean interval score, separately for asym / sym and level
    for typ in ('asym', 'sym'):
        for lev in LEVELS:
            q0, q1, q2 = (store[(typ, lev, n)] for n in ('C0', 'C1', 'C2'))
            curve = []
            for a_, b_ in AB:
                lo = (1 - a_ - b_) * q0[0][JTUNE] + a_ * q1[0][JTUNE] + b_ * q2[0][JTUNE]
                hi = (1 - a_ - b_) * q0[1][JTUNE] + a_ * q1[1][JTUNE] + b_ * q2[1][JTUNE]
                curve.append(evaluate(lo, hi, Y[JTUNE], 1 - lev)['d_wink'].mean())
            a_, b_ = AB[int(np.argmin(curve))]
            sel[(typ, lev, 'C4')] = dict(a=a_, b=b_, tune_curve=np.array(curve))
            lo = (1 - a_ - b_) * q0[0] + a_ * q1[0] + b_ * q2[0]
            hi = (1 - a_ - b_) * q0[1] + a_ * q1[1] + b_ * q2[1]
            res[(typ, lev, 'C4')] = evaluate(lo, hi, Y, 1 - lev)
    # tuning-period interval score of every non-ACI method (diagnostics)
    for key, (lo, hi) in store.items():
        res[key]['tune_wink'] = float(res[key]['d_wink'][JTUNE].mean())
    del store
    log(f'  pass 1 done (W={W})')
    # ---------------- pass 2: ACI on C0, C2, C4 (asymmetric), per household, daily updates
    acis = {}
    for lev in LEVELS:
        al = 1 - lev
        for base in ('C0', 'C2', 'C4'):
            for g in GAMMAS:
                acis[(lev, base, g)] = dict(alo=np.full(N, al / 2), ahi=np.full(N, al / 2),
                                            lo=np.empty((NDAYS, N, S), np.float32),
                                            hi=np.empty((NDAYS, N, S), np.float32))
    for j, k in enumerate(range(K0, ND)):
        c = Cal(R, k, W, lab)
        yj = Y[j]                                                   # (N, S, H)
        for (lev, base, g), st in acis.items():
            al = 1 - lev
            tl, th = np.clip(st['alo'], 0, 1), np.clip(1 - st['ahi'], 0, 1)
            if base == 'C0':
                lo, hi = c.q0(tl, 'lo'), c.q0(th, 'hi')
            elif base == 'C2':
                lo, hi = c.q2(tl, 'lo'), c.q2(th, 'hi')
            else:
                a_, b_ = sel[('asym', lev, 'C4')]['a'], sel[('asym', lev, 'C4')]['b']
                lo = (1 - a_ - b_) * c.q0(tl, 'lo') + a_ * c.q1(tl, 'lo') + b_ * c.q2(tl, 'lo')
                hi = (1 - a_ - b_) * c.q0(th, 'hi') + a_ * c.q1(th, 'hi') + b_ * c.q2(th, 'hi')
            st['lo'][j], st['hi'][j] = lo, hi
            st['alo'] = st['alo'] + g * (al / 2 - (yj < lo[..., None]).mean((1, 2)))
            st['ahi'] = st['ahi'] + g * (al / 2 - (yj > hi[..., None]).mean((1, 2)))
    for lev in LEVELS:
        for base in ('C0', 'C2', 'C4'):
            curve = [evaluate(acis[(lev, base, g)]['lo'][JTUNE], acis[(lev, base, g)]['hi'][JTUNE], Y[JTUNE],
                              1 - lev)['d_wink'].mean() for g in GAMMAS]
            g = GAMMAS[int(np.argmin(curve))]
            st = acis[(lev, base, g)]
            r = evaluate(st['lo'], st['hi'], Y, 1 - lev)
            r['tune_wink'] = float(min(curve))
            res[('asym', lev, f'{base}+ACI')] = r
            sel[('asym', lev, f'{base}+ACI')] = dict(gamma=g, tune_curve=np.array(curve))
    log(f'  pass 2 (ACI) done (W={W})')
    return res, sel


# ---------------------------------------------------------------- C4-cdf (secondary): mixing of empirical CDFs
class MixCDF:
    """F(x) = (1-a-b) F0(x) + a F1(x) + b G(x / s(i, slot)) for every (i, slot), via keyed global searchsorted."""

    def __init__(self, c, B):
        N = c.N
        self.c, self.B, self.N = c, B, N
        self.off0 = (np.arange(N * S).reshape(N, S) * B)
        self.k0 = (c.s0 + self.off0[..., None]).ravel()
        self.off1 = (np.arange(N) * B)[:, None]
        self.k1 = (c.s1 + self.off1).ravel()
        self.np2 = c.p2.shape[1]
        self.offp = (np.arange(S) * B)[None, :]
        self.kp = (c.p2 + (np.arange(S) * B)[:, None]).ravel()
        self.base0 = np.arange(N * S).reshape(N, S) * c.n0
        self.base1 = (np.arange(N) * c.n1)[:, None]
        self.basep = np.arange(S)[None, :] * self.np2

    def comps(self, x):
        c = self.c
        F0 = (np.searchsorted(self.k0, x + self.off0, 'right') - self.base0) / c.n0
        F1 = (np.searchsorted(self.k1, x + self.off1, 'right') - self.base1) / c.n1
        F2 = (np.searchsorted(self.kp, x / c.sc + self.offp, 'right') - self.basep) / self.np2
        return F0, F1, F2

    def plainq(self, tau):
        c = self.c
        i0 = int(np.clip(np.ceil(c.n0 * tau - EPS), 1, c.n0)) - 1
        i1 = int(np.clip(np.ceil(c.n1 * tau - EPS), 1, c.n1)) - 1
        i2 = int(np.clip(np.ceil(self.np2 * tau - EPS), 1, self.np2)) - 1
        return c.s0[..., i0], np.repeat(c.s1[:, i1:i1 + 1], S, 1), c.p2[:, i2][None, :] * c.sc

    def quantile(self, wts, taus, iters=30):
        """wts: list of (w0, w1, w2); taus: list (same length) -> (len, N, S) mixture quantiles inf{x: F >= tau}."""
        Gn = len(wts)
        w = np.array(wts)[:, :, None, None]                            # (G, 3, 1, 1)
        t = np.array(taus)[:, None, None]
        qs = {tau: np.stack(self.plainq(tau)) for tau in set(taus)}
        Q = np.stack([qs[tau] for tau in taus])                         # (G, 3, N, S)
        lo, hi = Q.min(1) - 1e-9, Q.max(1)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            F0, F1, F2 = self.comps(mid)
            F = w[:, 0] * F0 + w[:, 1] * F1 + w[:, 2] * F2
            ok = F >= t - 1e-12
            hi = np.where(ok, mid, hi)
            lo = np.where(ok, lo, mid)
        return hi


def run_cdf(R, lab, W, log=print):
    """C4-cdf: (a, b) from AB by mean interval score on tuning days (asymmetric scores), then test."""
    Y = truth(R)
    N = R.shape[0]
    B = 4 * (np.nanmax(np.abs(R)) + 1)
    wts = [(1 - a - b, a, b) for a, b in AB]
    curves = {lev: np.zeros((len(AB), JTUNE.stop - JTUNE.start)) for lev in LEVELS}
    tune_days = list(range(K0 + JTUNE.start, K0 + JTUNE.stop))
    for jj, k in enumerate(tune_days):
        c = Cal(R, k, W, lab)
        m = MixCDF(c, B)
        WT, TA = [], []
        for lev in LEVELS:
            al = 1 - lev
            for wt in wts:
                WT += [wt, wt]; TA += [al / 2, 1 - al / 2]
        q = m.quantile(WT, TA).reshape(len(LEVELS), len(AB), 2, N, S)
        j = k - K0
        for li, lev in enumerate(LEVELS):
            for g in range(len(AB)):
                curves[lev][g, jj] = evaluate(q[li, g, 0][None], q[li, g, 1][None], Y[j:j + 1], 1 - lev)['d_wink'][0]
    pick = {lev: int(np.argmin(curves[lev].mean(1))) for lev in LEVELS}
    lo = {lev: np.empty((NDAYS, N, S), np.float32) for lev in LEVELS}
    hi = {lev: np.empty((NDAYS, N, S), np.float32) for lev in LEVELS}
    for j, k in enumerate(range(K0, ND)):
        c = Cal(R, k, W, lab)
        m = MixCDF(c, B)
        WT, TA = [], []
        for lev in LEVELS:
            al = 1 - lev
            WT += [wts[pick[lev]]] * 2; TA += [al / 2, 1 - al / 2]
        q = m.quantile(WT, TA).reshape(len(LEVELS), 2, N, S)
        for li, lev in enumerate(LEVELS):
            lo[lev][j], hi[lev][j] = q[li, 0], q[li, 1]
    res, sel = {}, {}
    for lev in LEVELS:
        r = evaluate(lo[lev], hi[lev], Y, 1 - lev)
        r['tune_wink'] = float(curves[lev].mean(1).min())
        res[('asym', lev, 'C4-cdf')] = r
        a_, b_ = AB[pick[lev]]
        sel[('asym', lev, 'C4-cdf')] = dict(a=a_, b=b_, tune_curve=curves[lev].mean(1))
    log(f'  C4-cdf done (W={W})')
    return res, sel
