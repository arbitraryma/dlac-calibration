"""Controlled risk-level simulation (docs/05). Candidate error vectors are simulated directly:

    e(i, s, d, h) = mu(i, s, d) + L(i, s, d) z(i, s, d, h),   L L' = Sigma(i, s, d),  h = 1..6
    Q_true(i, s, d) = Sigma + mu mu'   (uncentred predictive risk)

Days 0..55 mirror the empirical windows (tuning origins 14..27, evaluation days 28..55); the same estimators,
grids and selection rules as the empirical pilot are applied (rpool.experiment.family_weights / select).

Sigma(i,s,d) = D R D with D = diag(exp(p(i,s,d))) (relative candidate accuracy) and R = equicorrelation-type
matrix with candidate-pair correlations (realistic: forecast errors of different models are highly correlated).
"""
import numpy as np
from .core import Cum, DAY, norm_Q, simplex_qp, risk_embedding
from . import experiment as X

M, S, R = 5, 8, 6
D_TOTAL = 56
CHANGE_DAY = 35                    # DGP 5: regime change on evaluation day 7


def base_corr(rho=0.85):
    """candidate error correlation: linear pair, LightGBM triple, cross-family lower."""
    C = np.full((M, M), rho - 0.1)
    C[np.ix_([0, 1], [0, 1])] = rho
    C[np.ix_([2, 3, 4], [2, 3, 4])] = rho + 0.05
    np.fill_diagonal(C, 1.0)
    return C


def make_dgp(dgp, N, rng, change='shared', calib=None):
    """returns p (N, S, D, M) log-sd, mu (N, S, D, M), corr (M, M), profile labels (N,), true groups (N,)."""
    corr = base_corr() if calib is None else calib['corr']
    slot_eff = 0.08 * np.sin(2 * np.pi * (np.arange(S)[:, None] + np.arange(M)[None]) / S)   # (S, M)
    base = np.array([0.0, 0.05, -0.04, -0.06, 0.03]) if calib is None else calib['logsd']
    groups = rng.integers(0, 4, N)
    spread = 0.15 if calib is None else float(np.mean(calib['logsd_sd']))   # empirical: ~0.04
    if dgp == 1:                                   # homogeneous
        pi = base[None] + 0.02 * rng.normal(size=(N, M))
    elif dgp == 2:                                 # clustered predictive risk
        G = spread * rng.normal(size=(4, M))
        pi = base[None] + G[groups] + 0.02 * rng.normal(size=(N, M))
    elif dgp == 3:                                 # continuous heterogeneity
        u = rng.uniform(size=N)
        a, b = 0.15 * rng.normal(size=M), 0.15 * rng.normal(size=M)
        pi = base[None] + u[:, None] * a + (1 - u[:, None]) * b + 0.02 * rng.normal(size=(N, M))
        groups = np.minimum((u * 4).astype(int), 3)
    elif dgp in (4, 5):
        G = 0.10 * rng.normal(size=(4, M))
        pi = base[None] + G[groups] + 0.02 * rng.normal(size=(N, M))
    else:
        raise ValueError(dgp)
    p = np.broadcast_to(pi[:, None, None, :] + slot_eff[None, :, None, :], (N, S, D_TOTAL, M)).copy()
    mu = np.zeros((N, S, D_TOTAL, M)) + 0.05 * rng.normal(size=(N, 1, 1, M))
    if dgp == 4:                                   # gradual drift: candidate 4 (local) degrades, 0 improves
        t = np.arange(D_TOTAL) / D_TOTAL
        delta = np.array([-0.2, 0.0, 0.0, 0.05, 0.25])
        het = rng.uniform(0.5, 1.5, N)
        p += het[:, None, None, None] * t[None, None, :, None] * delta
    if dgp == 5:                                   # abrupt change at CHANGE_DAY in accuracy and bias
        who = np.ones(N, bool) if change == 'shared' else rng.uniform(size=N) < 0.5
        dp = np.array([0.0, 0.0, 0.1, 0.1, 0.35])
        dmu = np.array([0.0, 0.0, 0.3, 0.3, 0.6])
        p[who, :, CHANGE_DAY:] += dp
        mu[who, :, CHANGE_DAY:] += dmu
    # profile ("consumption") clusters: aligned with the true risk group for 30 % of households only
    prof = np.where(rng.uniform(size=N) < 0.3, groups, rng.integers(0, 4, N))
    return p, mu, corr, prof, groups


def simulate(p, mu, corr, rng, ar=0.0, common=0.0):
    """errors E (N, D*48, M) and Q_true (N, S, D, M, M)."""
    N = p.shape[0]
    Lc = np.linalg.cholesky(corr)
    z = rng.normal(size=(N, D_TOTAL, S, R, M))
    if common > 0:
        zc = rng.normal(size=(1, D_TOTAL, S, R, M))
        z = np.sqrt(1 - common) * z + np.sqrt(common) * zc
    if ar > 0:                                     # AR(1) across consecutive half-hours (within each day)
        zz = z.reshape(N, D_TOTAL, S * R, M)
        for t in range(1, S * R):
            zz[:, :, t] = ar * zz[:, :, t - 1] + np.sqrt(1 - ar ** 2) * zz[:, :, t]
        z = zz.reshape(N, D_TOTAL, S, R, M)
    sd = np.exp(np.moveaxis(p, 2, 1))              # (N, D, S, M)
    e = np.einsum('ndsrk,lk->ndsrl', z, Lc) * sd[:, :, :, None, :] + np.moveaxis(mu, 2, 1)[:, :, :, None, :]
    Sig = np.einsum('nsdk,kl,nsdl->nsdkl', np.exp(p), corr, np.exp(p))
    Q = Sig + np.einsum('nsdk,nsdl->nsdkl', mu, mu)
    return e.reshape(N, D_TOTAL * DAY, M), Q


SIM_FAMILIES = ['ew', 'sap', 'slot_sap', 'ridge_ew', 'ridge_pool', 'shr_diag', 'lw_cov', 'lw_Q', 'fgc_global',
                'tw|global|cur', 'tw|global|ref', 'tw|cluster|cur', 'tw|randpart0|cur',
                'tw|riskK|R3|28|30|ref', 'tw|riskS|R3|28|1.0|ref', 'tw|riskS|R3|28|1.0|cur', 'tw|riskS|R2|28|1.0|ref']


def mixture(fam, theta, ds, ctx):
    """the estimated risk matrix behind a family's weights at grid point theta (for estimation-error metrics)."""
    I = np.eye(M)
    if fam in ('slot_sap',):
        return ds.Qs
    if fam == 'sap':
        return np.repeat(ds.Qa[:, None], S, 1)
    if fam == 'shr_diag':
        return (1 - theta) * ds.Qs + theta * ds.Qs * I
    if fam == 'ridge_ew':
        return ds.Qs + theta * I
    if fam.startswith('tw|'):
        a, b = theta
        parts = fam.split('|')
        P = ctx.target('|'.join(parts[1:-1]), parts[-1], ds)
        return (1 - a - b) * ds.Qs + a * ds.Qa[:, None] + b * P
    return None


def run_rep(dgp, V, seed, ar=0.0, common=0.0, change='shared', calib=None, families=SIM_FAMILIES, N=100):
    rng = np.random.default_rng(seed)
    p, mu, corr, prof, groups = make_dgp(dgp, N, rng, change, calib)
    E, Qt = simulate(p, mu, corr, rng, ar, common)
    cum = Cum(E)
    ctxs = {'prof': X.Context(cum, prof, seed), 'true': X.Context(cum, groups, seed)}
    Qtn = norm_Q(Qt)                                                      # (N, S, D, M, M)
    Wstar = simplex_qp(Qt)                                                # (N, S, D, M)
    risk_star = np.einsum('nsdk,nsdkl,nsdl->nsd', Wstar, Qt, Wstar)
    jobs = [(f, 'prof') for f in families] + [('tw|cluster|cur', 'true')]
    res = {}
    for fam, cx in jobs:
        ctx = ctxs[cx]
        grid = X.grid_of(fam)
        Ws, L = [], []
        for k in X.DAYS:
            ds = X.DayState(cum, k, V)
            W = X.family_weights(fam, ds, ctx, {})
            e = np.einsum('ntm,qntm->qnt', E[:, k * DAY:(k + 1) * DAY], np.repeat(W, R, axis=2))
            L.append((e.reshape(len(W), N, S, R) ** 2).sum(3))
            Ws.append(W)
        L = np.stack(L, 2)
        W = np.stack(Ws, 2)                                               # (nθ, N, nJ, S, M)
        rules = ['fixed'] if len(grid) == 1 else (['glob', 'hh_shr', 'slot'] + (['b_only'] if fam.startswith('tw') else []))
        for rule in rules:
            allowed = [i for i, (a, b) in enumerate(X.AB) if a == 0] if rule == 'b_only' else None
            c = X.select(L, rule, allowed)
            Wc = X.take(W, c)[:, X.J_TEST]                                # (N, 28, S, M)
            ks = np.arange(28, 56)
            Qd = np.moveaxis(Qt[:, :, ks], 2, 1)                          # (N, 28, S, M, M)
            ws = np.moveaxis(Wstar[:, :, ks], 2, 1)
            risk = np.einsum('ndsk,ndskl,ndsl->nds', Wc, Qd, Wc)
            rs = np.moveaxis(risk_star[:, :, ks], 2, 1)
            name = f'{fam}{"[true groups]" if cx == "true" else ""}:{rule}'
            out = dict(risk=risk.mean(), excess=(risk - rs).mean(), rel_excess=((risk - rs) / rs).mean(),
                       excess_by_day=(risk - rs).mean((0, 2)), werr=np.abs(Wc - ws).sum(3).mean(),
                       wchg=np.abs(np.diff(Wc, axis=1)).sum(3).mean(), oracle=rs.mean())
            if rule == 'glob' or rule == 'fixed' or rule == 'b_only':     # estimation error of the chosen matrix
                th = grid[int(c[0, 0])]
                fe, de = [], []
                for j, k in enumerate(ks):
                    ds = X.DayState(cum, k, V)
                    Qh = mixture(fam, th, ds, ctx)
                    if Qh is None:
                        break
                    Qh = norm_Q(Qh)
                    dQ = Qh - Qtn[:, :, k]
                    fe.append(np.sqrt((dQ ** 2).sum((-1, -2))).mean())
                    de.append(np.sqrt((risk_embedding(dQ, 'R3') ** 2).sum(-1)).mean())
                if fe:
                    out.update(frob_err=np.mean(fe), dec_err=np.mean(de))
                out['theta'] = str(th)
            res[name] = out
    return res
