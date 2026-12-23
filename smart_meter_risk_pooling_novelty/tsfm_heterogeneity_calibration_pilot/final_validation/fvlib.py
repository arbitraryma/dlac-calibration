"""Final-validation additions: stronger baselines and extended per-task outputs.

agaci   : AgACI (Zaffran et al. 2022): ACI experts over a gamma grid, lower / upper bounds aggregated separately by
          BOA (Wintenberger 2017, adaptive learning rates, gradient trick) under the pinball loss of the tail level.
pid_sc  : Conformal PID (Angelopoulos, Candes & Tibshirani 2023) P + I + scorecaster. APPROXIMATION: the scorecaster
          is a per-household, per-slot trailing empirical quantile of the household's own scores (a quantile
          forecaster of the next day's score), not the paper's Theta/AR score models.
cc_lin  : conditional conformal (Gibbs, Cherian & Candes 2023) with a finite-dimensional linear function class
          (intercept, slot dummies, disagreement-tercile dummies, ECDF-normal forecast level [and native width]).
          APPROXIMATION: the quantile regression is refitted daily on the trailing W days without the test-point
          augmentation (asymptotically equivalent for large calibration sets), on a 20k-point subsample.
compact2: compact() plus tail pinball losses, decision losses in kWh and forecast-time risk strata.
All arrays: calendar-day (ND, N, S, H) inputs, interval-day (NDAYS, N, S, H) outputs, daily batched feedback.
"""
import numpy as np

S, H, K0, ND = 8, 6, 8, 56
NDAYS = ND - K0
JTEST = slice(20, 48)
AGACI_GAMMAS = [0.0005, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1]


def boa(losses_lin):
    """BOA weights from linearised instantaneous regrets r (T, K, ...) -> weights (T + 1, K, ...) with
    w_{t+1, k} prop. to eta_k exp(eta_k R_k - eta_k^2 V_k), eta_k = min(1 / (2 E), sqrt(log K / V_k))."""
    T, K = losses_lin.shape[:2]
    R = np.zeros(losses_lin.shape[1:]); V = np.zeros_like(R); E = np.full(R.shape[1:], 1e-12)
    W = np.empty((T + 1,) + losses_lin.shape[1:])
    W[0] = 1.0 / K
    for t in range(T):
        r = losses_lin[t]
        R += r; V += r ** 2; E = np.maximum(E, np.abs(r).max(0))
        eta = np.minimum(1 / (2 * E[None]), np.sqrt(np.log(K) / np.maximum(V, 1e-12)))
        lw = np.log(eta) + eta * R - eta ** 2 * V
        lw -= lw.max(0, keepdims=True)
        w = np.exp(lw)
        W[t + 1] = w / w.sum(0, keepdims=True)
    return W


def agaci(experts, Y, lev, u):
    """experts: list of (lo, hi) interval-day arrays (finite). Aggregation per household and tail, daily: the
    aggregated bound of day j uses weights from days < j. Loss: pinball at alpha/2 (lower) / 1 - alpha/2 (upper) of
    the scaled bound. Returns lo, hi."""
    al2 = (1 - lev) / 2
    LO = np.stack([e[0] for e in experts], 1)                     # (NDAYS, K, N, S, H)
    HI = np.stack([e[1] for e in experts], 1)
    Yb, ub = Y[:, None], u[:, None]
    out = []
    for B, tau in ((LO, al2), (HI, 1 - al2)):
        T, K, N = B.shape[:3]
        agg = np.empty((T, N) + B.shape[3:])
        W = np.full((K, N), 1.0 / K)
        R = np.zeros((K, N)); V = np.zeros((K, N)); E = np.full(N, 1e-12)
        for t in range(T):
            agg[t] = (W[:, :, None, None] * B[t]).sum(0)
            ok = np.isfinite(Y[t]).all((1, 2))
            g = ((Y[t] < agg[t]).astype(float) - tau) / u[t]           # d pinball / d bound (scaled units)
            r = (g[None] * (agg[t][None] - B[t])).mean((2, 3))       # linearised regret of each expert (K, N)
            r = np.where(ok[None], r, 0.0)
            R += r; V += r ** 2; E = np.maximum(E, np.abs(r).max(0))
            eta = np.minimum(1 / (2 * E[None]), np.sqrt(np.log(K) / np.maximum(V, 1e-12)))
            lw = np.log(eta) + eta * R - eta ** 2 * V
            lw -= lw.max(0, keepdims=True)
            W = np.exp(lw); W /= W.sum(0, keepdims=True)
        out.append(agg)
    return out[0], out[1]


def own_quantile(R, W, p):
    """per household and slot, empirical p-quantile of the household's own scores of days [k - W, k) (ND, N, S)."""
    N = R.shape[1]
    q = np.full((ND, N, S), np.nan)
    for k in range(K0, ND):
        X = R[max(1, k - W):k]                                     # (w, N, S, H)
        X = X.transpose(1, 2, 0, 3).reshape(N, S, -1)
        q[k] = np.nanquantile(X, p, axis=-1)
    return q


def pid_sc(base_lo, base_hi, u, Rm, Rp, Y, lev, W, lr, KI, Csat=1.0, sc=None):
    """PID with quantile scorecaster: q_{t+1} = sc_{t+1} + qhat_{t+1} + r_t(sum err); qhat P-term starts at 0.
    sc: precomputed [own_quantile(Rm), own_quantile(Rp)] (identical result, computed once per task)."""
    al2 = (1 - lev) / 2
    N = Y.shape[1]
    if sc is None:
        sc = [own_quantile(Rm, W, 1 - al2), own_quantile(Rp, W, 1 - al2)]
    qh = [np.zeros(N), np.zeros(N)]; cum = [np.zeros(N), np.zeros(N)]
    corr = [np.zeros(N), np.zeros(N)]
    LO, HI = np.empty((NDAYS, N, S, H)), np.empty((NDAYS, N, S, H))
    for j, k in enumerate(range(K0, ND)):
        LO[j] = base_lo[k] - u[k] * (sc[0][k] + corr[0][:, None])[..., None]
        HI[j] = base_hi[k] + u[k] * (sc[1][k] + corr[1][:, None])[..., None]
        ok = np.isfinite(Y[k]).all((1, 2))
        ms = [np.where(ok, (Y[k] < LO[j]).mean((1, 2)), al2), np.where(ok, (Y[k] > HI[j]).mean((1, 2)), al2)]
        lo_d = max(1, k + 1 - W)
        t = j + 1
        for side, R in ((0, Rm), (1, Rp)):
            X = R[lo_d:k + 1].transpose(1, 0, 2, 3).reshape(N, -1)
            rng = np.nanmax(X, 1) - np.nanmin(X, 1)
            qh[side] = qh[side] + lr * rng * (ms[side] - al2)
            cum[side] = cum[side] + ms[side] - al2
            arg = cum[side] * np.log(t + 1) / (Csat * (t + 1))
            r = np.where(np.abs(arg) < np.pi / 2, KI * np.tan(np.clip(arg, -1.5707, 1.5707)), np.sign(arg) * np.inf)
            corr[side] = qh[side] + r
    return LO, HI


def cc_lin(R, feats, W, p, nsub=20000, seed=0):
    """daily rolling linear quantile regression of the scores R (ND, N, S, H) on feats (ND, N, S, H, F) fitted on
    days [k - W, k); returns fitted quantile surface (ND, N, S, H) for days K0..ND-1 (NaN before)."""
    from sklearn.linear_model import QuantileRegressor
    rng = np.random.default_rng(seed)
    F = feats.shape[-1]
    out = np.full(R.shape, np.nan)
    for k in range(K0, ND):
        X = feats[max(1, k - W):k].reshape(-1, F); y = R[max(1, k - W):k].ravel()
        m = np.isfinite(y) & np.isfinite(X).all(1)
        ii = np.flatnonzero(m)
        if len(ii) > nsub:
            ii = rng.choice(ii, nsub, replace=False)
        qr = QuantileRegressor(quantile=p, alpha=0.0, solver='highs').fit(X[ii], y[ii])
        out[k] = qr.predict(feats[k].reshape(-1, F)).reshape(R.shape[1:])
    return out


def cc_features(c, yhat, nat=None):
    """intercept is implicit in QuantileRegressor; slot dummies (S - 1), d-tercile dummies (2), z(yhat) [, z(nu)]."""
    from hcal import cell as CL
    sh = yhat.shape
    slot = np.broadcast_to(np.arange(S)[None, None, :, None], sh)
    cols = [(slot == s).astype(float) for s in range(1, S)]
    dt = CL.bins(c['d'], q=3)
    cols += [(dt == 1).astype(float), (dt == 2).astype(float)]
    cols.append(CL.ecdf_normal(yhat, yhat[1:28]))
    if nat is not None:
        lnu = np.log(nat)
        cols.append(CL.ecdf_normal(lnu, lnu[1:28]))
    return np.stack(cols, -1)


def compact2(lo, hi, Y, lev, strata, ykwh, kwh_scale, kwh_loc):
    """lo, hi, Y (NDAYS, N, S, H) standardised; strata {name: (NDAYS, N, S, H) int labels};
    decision: provision a = upper bound (tau_u = 1 - alpha/2 quantile), cost c_o = 1, c_u = tau_u / (1 - tau_u),
    in kWh (x = z * sd + mean). Returns per (test day, household) and per (test day, stratum) arrays."""
    from hcal.metrics import cap_infinite, winkler
    lo_c, hi_c, inf_share = cap_infinite(lo, hi)
    L, U, Yt = lo_c[JTEST], hi_c[JTEST], Y[JTEST]
    al = 1 - lev; tl, tu = al / 2, 1 - al / 2
    below, above = Yt < L, Yt > U
    cov = ~(below | above)
    wk = winkler(L, U, Yt, lev)
    pin_lo = (tl - (Yt < L)) * (Yt - L)
    pin_hi = (tu - (Yt < U)) * (Yt - U)
    A = U * kwh_scale + kwh_loc                                    # provision (kWh)
    X = ykwh[JTEST]
    cu = tu / (1 - tu)
    short = np.maximum(X - A, 0); excess = np.maximum(A - X, 0)
    dloss = cu * short + excess
    red = lambda x, dt=np.float32: x.sum((2, 3)).astype(dt)
    out = dict(mlo=red(below, np.int16), mhi=red(above, np.int16), wk=red(wk), wd=red(U - L), pl=red(pin_lo),
               ph=red(pin_hi), dl=red(dloss), sh_n=red(short > 0, np.int16), sh=red(short), ex=red(excess),
               inf=inf_share, cross=float((lo[JTEST] > hi[JTEST]).mean()))
    for nm, lab in strata.items():
        lb = lab[JTEST]
        nb = int(lab.max()) + 1
        for key, val in (('cov', cov), ('mhi', above), ('mlo', below), ('wk', wk), ('wd', U - L), ('dl', dloss)):
            out[f's_{nm}|{key}'] = np.stack([np.bincount(lb[d].ravel(), val[d].ravel().astype(float), nb)
                                             for d in range(lb.shape[0])]).astype(np.float32)
    return out


def aci_start(base_lo, base_hi, u, Rm, Rp, Y, lev, W, gamma, start):
    """ACI (as hcal.online.aci) whose per-household alpha stays at nominal until interval day start[i]
    (no own feedback before that day). Returns (NDAYS, ...) lo, hi."""
    from hcal.online import PooledSorted, _bounds
    al = 1 - lev
    N = Y.shape[1]
    ps_m, ps_p = PooledSorted(Rm, W), PooledSorted(Rp, W)
    a = np.full(N, al)
    st = np.asarray(start)
    LO, HI = np.empty((NDAYS, N, S, H)), np.empty((NDAYS, N, S, H))
    for j, k in enumerate(range(K0, ND)):
        lv = 1 - a / 2
        LO[j], HI[j] = _bounds(base_lo, base_hi, u, ps_m, ps_p, k, lv, lv, N)
        err = ((Y[k] < LO[j]) | (Y[k] > HI[j])).mean((1, 2))
        a = np.where(j >= st, a + gamma * (al - err), a)
    return LO, HI


def layer_b_lag(lo, hi, Y, u, lev, eta, lag=2):
    """Layer B with feedback latency: theta for interval day j uses misses up to day j - lag (lag = 1 reproduces
    hcal.online.layer_b). Models a smart-meter data delay of (lag - 1) days."""
    al2 = (1 - lev) / 2
    N = lo.shape[1]
    nd = lo.shape[0]
    th = np.zeros((nd + 1, 2, N))
    lo2, hi2 = np.empty_like(lo), np.empty_like(hi)
    ml = np.full((nd, N), al2); mu = np.full((nd, N), al2)
    for j in range(nd):
        lo2[j] = lo[j] - th[j, 0][:, None, None] * u[j]
        hi2[j] = hi[j] + th[j, 1][:, None, None] * u[j]
        ok = np.isfinite(Y[j]).all((1, 2))
        ml[j] = np.where(ok, (Y[j] < lo2[j]).mean((1, 2)), al2)
        mu[j] = np.where(ok, (Y[j] > hi2[j]).mean((1, 2)), al2)
        src = j + 1 - lag                    # newest day whose outcome is known when forming day j + 1
        th[j + 1] = th[j]
        if src >= 0:
            th[j + 1, 0] += eta * (ml[src] - al2)
            th[j + 1, 1] += eta * (mu[src] - al2)
    return lo2, hi2, th
