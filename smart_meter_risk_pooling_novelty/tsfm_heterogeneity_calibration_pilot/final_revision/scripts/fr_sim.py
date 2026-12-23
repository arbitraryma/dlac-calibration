"""Controlled simulation of multidimensional calibration mismatch (final revision; mechanism illustration only).

Panel of N units, 56 days x 48 half-hours, the paper's day split (burn-in 0-7, calibration 8-27 with tuning 14-27,
test 28-55). Forecast error of unit i at time t in forecast-time state z in {0, 1}:
    e = g_i(t) * s(z) * eps_i,   eps_i ~ unit-specific standardised law (normal or Student-t_3)
  state heteroscedasticity : s(0) = 1, s(1) = KAPPA (else 1)
  individual heterogeneity : g_i ~ logN(0, 0.5) and half the units have t_3 errors (else g_i = 1, normal)
  occupancy                : P(z = 1 | i) = p_i, p_i = 0.2 for all units, or p_i ~ Beta(0.6, 2.4) (mean 0.2)
  drift                    : for 30 % of units g_i is multiplied by 1.7 from day 35 on
Methods (both tails at p = 0.95, signed scores, pooled over all units and the last W = 14 days):
  Global-CP   score = e / u_hist, u_hist = trailing mean |e| of the unit (W days)
  L1          state-dependent scale u = exp(b0 + b1 log u_hist + b2 z) fitted by pooled OLS on log|e| (days 8-27)
              and the pooled quantile computed within the target's state (discrete localisation)
  L2          per-unit, per-tail online offset theta <- theta + eta (miss share - 0.05), daily, on top of Global-CP
  DLAC        L2 on top of L1
  eta in {0, 0.05, 0.1, 0.2, 0.5, 1, 2} chosen on tuning days (lowest interval score with coverage within 1 pp).
Metrics on test days: coverage, RMSCE over units (pp), state error = max_z |coverage(z) - 90| (pp), interval score.
Output: final_revision/results/sim_results.csv (mean and SD over R replications)
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(HERE, 'final_revision', 'results')
N, ND, H, W, KAPPA, P = 300, 56, 48, 14, 2.5, 0.95
ETAS = [0, 0.05, 0.1, 0.2, 0.5, 1, 2]
TUNE, TEST = slice(14, 28), slice(28, 56)
SCEN = {'S1 state heteroscedasticity only': dict(state=1, indiv=0, occ=0, drift=0),
        'S2 individual heterogeneity only': dict(state=0, indiv=1, occ=0, drift=0),
        'S3 both, equal occupancy': dict(state=1, indiv=1, occ=0, drift=0),
        'S4 both, unequal occupancy': dict(state=1, indiv=1, occ=1, drift=0),
        'S5 both, unequal occupancy, drift': dict(state=1, indiv=1, occ=1, drift=1)}


def simulate(rng, state, indiv, occ, drift):
    p = rng.beta(0.6, 2.4, N) if occ else np.full(N, 0.2)
    z = (rng.random((ND, N, H)) < p[None, :, None]).astype(int)
    g = np.exp(rng.normal(0, 0.5, N)) if indiv else np.ones(N)
    heavy = (np.arange(N) % 2 == 1) if indiv else np.zeros(N, bool)
    eps = rng.standard_normal((ND, N, H))
    t3 = rng.standard_t(3, (ND, N, H)) / np.sqrt(3.0)
    eps = np.where(heavy[None, :, None], t3, eps)
    G = np.broadcast_to(g[None, :, None], (ND, N, H)).copy()
    if drift:
        dd = rng.random(N) < 0.3
        G[35:, dd] *= 1.7
    s = np.where(z == 1, KAPPA if state else 1.0, 1.0)
    return G * s * eps, z


def trailing_abs(e):
    A = np.abs(e).mean(2)
    u = np.full((ND, N), np.nan)
    for k in range(2, ND):
        u[k] = A[max(1, k - W):k].mean(0)
    u[:2] = u[2]
    return np.repeat(u[..., None], H, 2)


def pooled_q(R, z=None):
    """per day k: pooled p-quantile of scores of days [k - W, k); if z given, within each state."""
    q = np.full(R.shape, np.nan)
    for k in range(8, ND):
        X = R[max(1, k - W):k]
        if z is None:
            q[k] = np.quantile(X, P)
        else:
            Zp = z[max(1, k - W):k]
            for s_ in (0, 1):
                m = Zp == s_
                qs = np.quantile(X[m], P) if m.sum() > 50 else np.quantile(X, P)
                q[k][z[k] == s_] = qs
    return q


def layer2(lo, hi, e, u, eta):
    th = np.zeros((2, N)); L, U = lo.copy(), hi.copy()
    for k in range(8, ND):
        L[k] = lo[k] - th[0][:, None] * u[k]; U[k] = hi[k] + th[1][:, None] * u[k]
        th[0] += eta * ((e[k] < L[k]).mean(1) - (1 - P))
        th[1] += eta * ((e[k] > U[k]).mean(1) - (1 - P))
    return L, U


def iscore(L, U, e, sl):
    a = 2 * (1 - P)
    return float(((U - L) + (2 / a) * ((L - e) * (e < L) + (e - U) * (e > U)))[sl].mean())


def with_l2(lo, hi, e, u):
    best = None
    for eta in ETAS:
        L, U = layer2(lo, hi, e, u, eta)
        cov = ((e >= L) & (e <= U))[TUNE].mean()
        key = (0 if abs(cov - 0.9) <= 0.01 else 1, iscore(L, U, e, TUNE) if abs(cov - 0.9) <= 0.01 else abs(cov - .9))
        if best is None or key < best[0]:
            best = (key, L, U)
    return best[1], best[2]


def metrics(L, U, e, z):
    c = ((e >= L) & (e <= U))[TEST]
    zz = z[TEST]
    unit = c.mean((0, 2))
    return dict(cov=100 * c.mean(), rmsce=100 * np.sqrt(((unit - 0.9) ** 2).mean()),
                sce=100 * max(abs(c[zz == s_].mean() - 0.9) for s_ in (0, 1)), IS=iscore(L, U, e, TEST),
                upmiss_high=100 * (e[TEST] > U[TEST])[zz == 1].mean())


def run_once(seed, cfg):
    rng = np.random.default_rng(seed)
    e, z = simulate(rng, **cfg)
    uh = np.maximum(trailing_abs(e), 1e-3)
    # Global-CP
    qm, qp = pooled_q(-e / uh), pooled_q(e / uh)
    lo1, hi1 = -uh * qm, uh * qp
    # Layer 1: fitted scale (days 8-27) + state-localised quantile
    cal = slice(8, 28)
    X = np.c_[np.ones(e[cal].size), np.log(uh[cal]).ravel(), z[cal].ravel()]
    b = np.linalg.lstsq(X, np.log(np.abs(e[cal]).ravel() + 1e-6), rcond=None)[0]
    u9 = np.exp(b[0] + b[1] * np.log(uh) + b[2] * z)
    q9m, q9p = pooled_q(-e / u9, z), pooled_q(e / u9, z)
    lo9, hi9 = -u9 * q9m, u9 * q9p
    out = {'Global-CP': (lo1, hi1), 'Global-CP + L1': (lo9, hi9),
           'Global-CP + L2': with_l2(lo1, hi1, e, uh), 'DLAC': with_l2(lo9, hi9, e, u9)}
    rows = [dict(method=m, b1=b[1], **metrics(L, U, e, z)) for m, (L, U) in out.items()]
    return rows


def main(R=20):
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for sname, cfg in SCEN.items():
        for r in range(R):
            for x in run_once(1000 + r, cfg):
                rows.append(dict(scenario=sname, rep=r, **x))
        print(sname, flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, 'sim_replications.csv'), index=False)
    s = d.groupby(['scenario', 'method'], sort=False).agg(['mean', 'std']).drop(columns='rep')
    s.columns = [f'{a}_{b}' for a, b in s.columns]
    s.reset_index().to_csv(os.path.join(OUT, 'sim_results.csv'), index=False)
    print(s[[c for c in s.columns if c.endswith('mean')]].round(3).to_string())


if __name__ == '__main__':
    main()
