"""Online corrections on (NDAYS, N, S, H) interval-day arrays (j = calendar day K0 + j). Daily batched feedback.

layer_b  : Layer B (per-household, per-tail theta; = conformal/two_layer.layer_b, re-implemented for start days)
aci      : Gibbs & Candes (2021) eq. 2, per household, on a pooled score distribution
pid_pi   : Conformal PID (Angelopoulos, Candes, Tibshirani 2023) quantile tracker + saturating integrator, no
           scorecaster; per household and tail
tqa_e    : Lin, Trivedi & Sun (2022) TQA-E eq. 9, per household
"""
import numpy as np

S, H, K0, ND = 8, 6, 8, 56
NDAYS = ND - K0
ETAS = [0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]


def layer_b(lo, hi, Y, u, lev, eta, start=None):
    """lo, hi, Y, u (NDAYS, N, S, H). start (N,) first interval-day index at which theta may move (cold start;
    default 0). Returns lo2, hi2, theta (NDAYS + 1, 2, N)."""
    al2 = (1 - lev) / 2
    N = lo.shape[1]
    st = np.zeros(N, int) if start is None else np.asarray(start)
    th = np.zeros((NDAYS + 1, 2, N))
    lo2, hi2 = np.empty_like(lo), np.empty_like(hi)
    for j in range(NDAYS):
        lo2[j] = lo[j] - th[j, 0][:, None, None] * u[j]
        hi2[j] = hi[j] + th[j, 1][:, None, None] * u[j]
        ok = np.isfinite(Y[j]).all((1, 2))
        ml = np.where(ok, (Y[j] < lo2[j]).mean((1, 2)), al2)
        mu = np.where(ok, (Y[j] > hi2[j]).mean((1, 2)), al2)
        act = (j >= st)
        th[j + 1, 0] = th[j, 0] + act * eta * (ml - al2)
        th[j + 1, 1] = th[j, 1] + act * eta * (mu - al2)
    return lo2, hi2, th


def identity_check(lo2, hi2, Y, th, lev, eta, days):
    """mean miss - alpha/2 over days = (theta_end - theta_start) / (eta * n_days), per household and tail."""
    if eta == 0:
        return 0.0
    al2 = (1 - lev) / 2
    d0, d1 = days.start, days.stop
    ml = (Y[days] < lo2[days]).mean((0, 2, 3)) - al2
    mu = (Y[days] > hi2[days]).mean((0, 2, 3)) - al2
    rl = (th[d1, 0] - th[d0, 0]) / (eta * (d1 - d0))
    ru = (th[d1, 1] - th[d0, 1]) / (eta * (d1 - d0))
    return float(max(np.abs(ml - rl).max(), np.abs(mu - ru).max()))


class PooledSorted:
    """per (day k, slot) sorted pooled scores of days [k - W, k) (all households), for level-varying quantiles."""

    def __init__(self, R, W):
        self.sorted = {}
        for k in range(K0, ND):
            lo = max(1, k - W)
            for s in range(S):
                x = R[lo:k, :, s, :].ravel()
                self.sorted[k, s] = np.sort(x[np.isfinite(x)])

    def q(self, k, s, level):
        """conformal order statistic ceil((n + 1) level) per household level (N,); >= 1 -> +inf, <= 0 -> -inf."""
        x = self.sorted[k, s]
        n = len(x)
        level = np.asarray(level, float)
        r = np.ceil((n + 1) * level - 1e-9).astype(np.int64)
        out = np.where(r > n, np.inf, x[np.clip(r, 1, n) - 1])
        return np.where(level <= 0, -np.inf, out)


def _bounds(base_lo, base_hi, u, ps_m, ps_p, k, lev_m, lev_p, N):
    lo = np.empty((N, S, H)); hi = np.empty((N, S, H))
    for s in range(S):
        qm = ps_m.q(k, s, lev_m)
        qp = ps_p.q(k, s, lev_p)
        lo[:, s] = base_lo[k, :, s] - u[k, :, s] * qm[:, None]
        hi[:, s] = base_hi[k, :, s] + u[k, :, s] * qp[:, None]
    return lo, hi


def aci(base_lo, base_hi, u, Rm, Rp, Y, lev, W, gamma):
    """calendar-day inputs (ND, N, S, H). alpha_t per household; both tails at level 1 - alpha_t / 2 (no clipping:
    alpha_t <= 0 -> infinite interval). Returns (NDAYS, ...) lo, hi and alpha path (NDAYS + 1, N)."""
    al = 1 - lev
    N = Y.shape[1]
    ps_m, ps_p = PooledSorted(Rm, W), PooledSorted(Rp, W)
    a = np.full(N, al)
    path = [a.copy()]
    LO, HI = np.empty((NDAYS, N, S, H)), np.empty((NDAYS, N, S, H))
    for j, k in enumerate(range(K0, ND)):
        lv = 1 - a / 2
        LO[j], HI[j] = _bounds(base_lo, base_hi, u, ps_m, ps_p, k, lv, lv, N)
        err = ((Y[k] < LO[j]) | (Y[k] > HI[j])).mean((1, 2))
        a = a + gamma * (al - err)
        path.append(a.copy())
    return LO, HI, np.array(path)


def tqa_e(base_lo, base_hi, u, Rm, Rp, Y, lev, W, gamma):
    """TQA-E: miscoverage level a_t = alpha - delta_t; delta <- delta + gamma (err - alpha) if delta >= alpha - 1 else
    (1 - gamma) delta (eq. 9), per household; quantile level 1 - a_t / 2 per tail on the pooled distribution."""
    al = 1 - lev
    N = Y.shape[1]
    ps_m, ps_p = PooledSorted(Rm, W), PooledSorted(Rp, W)
    dl = np.zeros(N)
    LO, HI = np.empty((NDAYS, N, S, H)), np.empty((NDAYS, N, S, H))
    for j, k in enumerate(range(K0, ND)):
        lv = 1 - (al - dl) / 2
        LO[j], HI[j] = _bounds(base_lo, base_hi, u, ps_m, ps_p, k, lv, lv, N)
        err = ((Y[k] < LO[j]) | (Y[k] > HI[j])).mean((1, 2))
        dl = np.where(dl >= al - 1, dl + gamma * (err - al), (1 - gamma) * dl)
    return LO, HI


def pid_pi(base_lo, base_hi, u, Rm, Rp, Y, lev, W, lr, KI, Csat=1.0, q0m=None, q0p=None):
    """Conformal PID (P + I, no scorecaster), per household and tail on scaled scores (ND, N, S, H).
    q_{t+1} = qhat_{t+1} + r_t(sum_{s<=t} (m_s - alpha/2)),  qhat_{t+1} = qhat_t + eta_t (m_t - alpha/2),
    r_t(x) = KI tan(x log(t+1) / (Csat (t+1))), +-inf outside (-pi/2, pi/2); eta_t = lr * range of the household's
    scores over the trailing W days (reference code: lr x (max - min) over a trailing window). t = days since start.
    q0m / q0p (N,) initial quantiles (pooled quantile at day K0)."""
    al2 = (1 - lev) / 2
    N = Y.shape[1]
    qh = [np.array(q0m, float).copy(), np.array(q0p, float).copy()]
    cum = [np.zeros(N), np.zeros(N)]
    LO, HI = np.empty((NDAYS, N, S, H)), np.empty((NDAYS, N, S, H))
    q = [qh[0].copy(), qh[1].copy()]
    for j, k in enumerate(range(K0, ND)):
        LO[j] = base_lo[k] - u[k] * q[0][:, None, None]
        HI[j] = base_hi[k] + u[k] * q[1][:, None, None]
        ms = [(Y[k] < LO[j]).mean((1, 2)), (Y[k] > HI[j]).mean((1, 2))]
        lo_d = max(1, k + 1 - W)
        t = j + 1
        for side, R in ((0, Rm), (1, Rp)):
            X = R[lo_d:k + 1].transpose(1, 0, 2, 3).reshape(N, -1)
            rng = np.nanmax(X, 1) - np.nanmin(X, 1)
            qh[side] = qh[side] + lr * rng * (ms[side] - al2)
            cum[side] = cum[side] + ms[side] - al2
            arg = cum[side] * np.log(t + 1) / (Csat * (t + 1))
            r = np.where(np.abs(arg) < np.pi / 2, KI * np.tan(np.clip(arg, -1.5707, 1.5707)),
                         np.sign(arg) * np.inf)
            q[side] = qh[side] + r
    return LO, HI
