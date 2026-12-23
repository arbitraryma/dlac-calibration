"""Per-cell data: truth, backbone points, native quantiles, auxiliary disagreement, states, scales (design §3-4).
All returned arrays use the calendar-day layout (ND, N, S, H) on the training-standardised scale."""
import os, sys
import numpy as np
from scipy.stats import norm
from scipy.cluster.vq import kmeans2

S, H, DAY, ND, K0 = 8, 6, 48, 56, 8
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
DEV = {'london': [2, 6], 'ausgrid': [3, 6]}
CONF = {'london': [0, 1, 3, 4, 5, 7], 'ausgrid': [0, 1, 2, 4, 5, 7]}
EXT = {'ssen': [0, 1, 3, 4, 5]}
RES = os.environ.get('HCAL_RESULTS', 'results')    # final validation: 'results/leak' = temperature-leakage variant             # final validation: external post-cutoff dataset (protocol + amendment A1)
VS = [3, 7, 14, 28]
P6 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'fm:Chronos-2', 'fm:TimesFM-2.5']
SINGLE = {'F01': 'lin:Global', 'F02': 'lin:Local', 'F03': 'lgbm:Global', 'F04': 'lgbm:K4', 'F05': 'lgbm:Local',
          'F06': 'nhits:Global#s0', 'F07a': 'fm:Chronos-2 (quantile-average proxy)', 'F07m': 'fm:Chronos-2',
          'F08': 'fm:TimesFM-2.5', 'F06s1': 'nhits:Global#s1', 'F06s2': 'nhits:Global#s2'}
POOLED = {'AV-P0': 'P0', 'AV-P3': 'P3', 'AV-P6': 'P6', 'AV-P2': 'P2', 'AV-P7': 'P7'}
DEV_ONLY = {'F06', 'AV-P2', 'AV-P7'}


def lay(X):
    """(N, 56*48) or (N, 56, 48) -> (ND, N, S, H)."""
    N = X.shape[0]
    return np.asarray(X, np.float64).reshape(N, ND, S, H).transpose(1, 0, 2, 3)


def fm_path(mdl, ds, w):
    d = OLD if w in DEV.get(ds, []) else HERE
    return os.path.join(d, 'results/fm_raw', f'{mdl}_{ds}_w{w}_pilot.npz')


def adaptv_residuals(pool, ds, w):
    sys.path.insert(0, NOV)
    import itertools
    import rpool.core as core
    from rpool.core import Cum
    for m in (7, 8, 9):                       # exact simplex solver supports for M > 6 (as fm_run_task.py)
        core._SUPS.setdefault(m, [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)])
    from conformal.pointfc import tw_global_residuals, adaptv
    c = np.load(os.path.join(HERE, 'results/cache_pools', pool, f'{ds}_w{w}.npz'), allow_pickle=True)
    cum = Cum(c['E'].astype(np.float64))
    Rs = []
    for V in VS:
        f = np.load(os.path.join(HERE, 'results/eval_pools', pool, f'{ds}_w{w}', f'V{V}', 'fam_tw__global__cur.npz'))
        ab = eval(str(f['grid'][f['glob|choice'][0, 0]]))
        Rs.append(tw_global_residuals(cum, ab, V))
    e, ch = adaptv(Rs)
    return e, ch


def ecdf_normal(x, ref):
    """map x to N(0, 1) by the empirical CDF of ref (finite values)."""
    r = np.sort(ref[np.isfinite(ref)])
    u = (np.searchsorted(r, x, side='right') + 0.5) / (len(r) + 1)
    out = norm.ppf(np.clip(u, 1e-6, 1 - 1e-6))
    return np.where(np.isfinite(x), out, np.nan)


def load_cell(ds, w):
    sg = np.load(os.path.join(HERE, RES, 'cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
    names = [str(x) for x in sg['names']]
    E = sg['E']
    xf = os.path.join(HERE, 'results/cache_pools', f'nhits_{ds}_w{w}.npz')      # final validation: held-out N-HiTS
    if os.path.exists(xf) and not any(n.startswith('nhits:') for n in names):
        x = np.load(xf, allow_pickle=True)
        assert (np.array([str(i) for i in x['ids']]) == np.array([str(i) for i in sg['ids']])).all()
        names = names + [str(n) for n in x['names']]
        E = np.concatenate([E, x['E']], 2)
    fm = {m: np.load(fm_path(m, ds, w), allow_pickle=True) for m in ('chronos2', 'timesfm25')}
    N = E.shape[0]
    Y = lay(fm['chronos2']['Z'])
    col = lambda nm: lay(E[:, :, names.index(nm)])
    c = dict(ds=ds, w=w, N=N, ids=np.array([str(x) for x in sg['ids']]), Y=Y, names=names,
             mean_load=sg['mean_load'].astype(float), sd_load=sg['sd_load'].astype(float), dev=w in DEV.get(ds, []))
    c['err'] = {b: col(nm) for b, nm in SINGLE.items() if nm in names}
    for b, p in POOLED.items():
        # a pool is used only when all its V-files exist (final validation: held-out pools may be mid-write)
        if RES == 'results' and all(os.path.exists(os.path.join(HERE, 'results/eval_pools', p, f'{ds}_w{w}', f'V{V}',
                                           'fam_tw__global__cur.npz')) for V in VS):
            e, _ = adaptv_residuals(p, ds, w)
            c['err'][b] = lay(e)
    # auxiliary disagreement: SD of the 7 P6 point forecasts (= SD of their errors, same truth)
    c['d'] = np.stack([col(nm) for nm in P6], -1).std(-1)
    # native quantiles (ND, N, S, H, Q) and levels
    c['nq'] = {}
    for m in ('chronos2', 'timesfm25'):
        f = fm[m]
        lv = [round(float(x), 3) for x in f['levels']]
        Zq = f['Zq'].astype(np.float64).reshape(N, ND, S, H, -1).transpose(1, 0, 2, 3, 4)
        c['nq'][m] = (lv, Zq)
    # LightGBM pooled quantiles (CQR comparator, B4 of the MoE follow-up)
    cqp = os.path.join(HERE, 'results/external/cqr', f'{ds}_w{w}.npz') if ds in EXT else \
        os.path.join(NOV, 'results/moe_followup/cqr', f'{ds}_w{w}.npz')
    cq = np.load(cqp, allow_pickle=True)
    pos = {str(k): i for i, k in enumerate(cq['ids'])}
    sel = np.array([pos[k] for k in c['ids']])
    assert np.allclose(cq['mean_load'][sel], c['mean_load'], rtol=1e-5)
    c['lgbq'] = ([round(float(x), 3) for x in cq['qs']],
                 cq['Q'][sel].astype(np.float64).transpose(1, 0, 2, 3).reshape(ND, N, S, H, -1))
    return c


def native(c, m, lev):
    """native pair for the level (lo, hi) (ND, N, S, H), is_native flag, and nat (q.9 - q.1), iqr (or None)."""
    lv, Zq = c['nq'][m]
    pair = {0.6: (0.2, 0.8), 0.8: (0.1, 0.9), 0.9: (0.05, 0.95)}[lev]
    if pair[0] not in lv:
        pair, isn = (0.1, 0.9), False
    else:
        isn = True
    lo, hi = Zq[..., lv.index(pair[0])], Zq[..., lv.index(pair[1])]
    nat = Zq[..., lv.index(0.9)] - Zq[..., lv.index(0.1)]
    iqr = Zq[..., lv.index(0.75)] - Zq[..., lv.index(0.25)] if 0.25 in lv else None
    med = Zq[..., lv.index(0.5)]
    return lo, hi, isn, pair, np.maximum(nat, 1e-6), (None if iqr is None else np.maximum(iqr, 1e-6)), med


def trailing_hist(e, W):
    """mean |e| per household and slot over days [max(1, k - W), k) (ND, N, S, H); k = 1 copies k = 2."""
    A = np.abs(e).mean(3)                                 # (ND, N, S)
    A = np.where(np.isfinite(A), A, 0.0); A[0] = 0
    C = np.cumsum(A, 0)
    s = np.full(A.shape, np.nan)
    for k in range(2, ND):
        lo = max(1, k - W)
        s[k] = (C[k - 1] - C[lo - 1]) / (k - lo)
    s[1] = s[2]; s[0] = s[2]
    return np.repeat(s[..., None], H, 3)


def floor_scale(u):
    med = np.nanmedian(u, axis=(1, 3), keepdims=True)    # slot-day median over households
    return np.maximum(np.maximum(u, 0.05 * med), 1e-3)


def fit_scale(e, feats, days=slice(K0, 28)):
    """log u = b0 + sum b_j log f_j, OLS on log|e| over days 8..27 (pooled). feats: list of positive (ND, N, S, H)."""
    X = np.stack([np.log(f[days]).ravel() for f in feats], 1)
    y = np.log(np.abs(e[days]).ravel() + 1e-6)
    ok = np.isfinite(X).all(1) & np.isfinite(y)
    A = np.c_[np.ones(ok.sum()), X[ok]]
    b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
    lu = b[0] + sum(b[j + 1] * np.log(f) for j, f in enumerate(feats))
    return np.exp(lu), b


def states(c, comps, ref_days=slice(1, 28)):
    """comps: dict name -> (ND, N, S, H) raw state; each ECDF-normalised on days 1..27 (pooled)."""
    return np.stack([ecdf_normal(x, x[ref_days]) for x in comps.values()], -1)


def centroids(Z, K=256, ref_days=slice(1, 28), seed=0, nsub=20000):
    """per-slot k-means centroids on days 1..27, and the nearest-centroid index of every point."""
    rng = np.random.default_rng(seed)
    cents, cidx = [], np.zeros(Z.shape[:4], np.int32)
    for s in range(S):
        X = Z[ref_days, :, s].reshape(-1, Z.shape[-1])
        X = X[np.isfinite(X).all(1)]
        X = X[rng.choice(len(X), min(nsub, len(X)), replace=False)]
        C, _ = kmeans2(X, min(K, len(X)), seed=seed + s, minit='++')
        cents.append(C)
        A = np.nan_to_num(Z[:, :, s].reshape(-1, Z.shape[-1]))
        d2 = (A ** 2).sum(1)[:, None] + (C ** 2).sum(1)[None] - 2 * A @ C.T
        cidx[:, :, s] = d2.argmin(1).reshape(ND, -1, H)
    return cents, cidx


def bins(x, ref_days=slice(1, 28), q=10):
    """decile (or q-ile) labels with thresholds from days 1..27 (pooled)."""
    r = x[ref_days]
    edges = np.quantile(r[np.isfinite(r)], np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(edges, x, side='right').astype(np.int8)
