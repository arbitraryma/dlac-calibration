"""Shared core for the full-scale run.

Features, linear candidate fits, risk helpers and the exact simplex solver are copied from ../ra2.py and
../pilots_roll.py (pilot code kept untouched). Additions:
  * simplex_lh: exact batched active-set (Lawson-Hanson) solver for M > 5 candidates (support enumeration
    is used for M <= 5, exactly as in the pilots),
  * window definitions from config.yaml,
  * cropping of the feature tensor to the time range a window needs (memory).
"""
import itertools
import numpy as np
import pandas as pd
import yaml

DAY = 48
M_NAMES = ['Global', 'K2', 'K4', 'K8', 'Local']


# ------------------------------------------------------------------ config / data
def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def test_days(cfg):
    w = cfg['windows']
    return [w['first_test_day'] + i * w['step'] for i in range(w['n'])]


def load(path_npz, path_temp, path_hol):
    d = np.load(path_npz, allow_pickle=True)
    Y = d['Y'].astype(np.float64)
    ids = d['ids']
    temp = np.load(path_temp).astype(np.float64)
    T = Y.shape[1]
    t0 = str(d['t0'])[:10] if 't0' in d.files else '2013-01-01'
    days = pd.date_range(t0, periods=T // DAY, freq='D')
    hol = set() if (path_hol is None or str(path_hol).lower() == 'none') else \
        set(pd.to_datetime(pd.read_csv(path_hol).iloc[:, 0]).dt.normalize())
    off = np.array([(dd.weekday() >= 5) or (dd in hol) for dd in days], float)
    dow = np.repeat(days.dayofweek.values, DAY)
    return Y, ids, temp, np.repeat(off, DAY), dow, t0


def standardise(Y, sl):
    m, sd = Y[:, sl].mean(1), Y[:, sl].std(1) + 1e-6
    return (Y - m[:, None]) / sd[:, None]


def live_mask(Y, slices, thr=1e-3):
    return np.all([Y[:, sl].std(1) > thr for sl in slices], 0)


# ------------------------------------------------------------------ features (as ra2.features)
def features(Z, temp, off):
    N, T = Z.shape
    p = 12
    X = np.zeros((N, T, p), np.float32)
    X[:, 48:, 0] = Z[:, :-48]
    X[:, 96:, 1] = Z[:, :-96]
    X[:, 336:, 2] = Z[:, :-336]
    dm = Z[:, :T // DAY * DAY].reshape(N, -1, DAY).mean(2)
    prev = np.zeros((N, T // DAY)); prev[:, 1:] = dm[:, :-1]
    X[:, :T // DAY * DAY, 3] = np.repeat(prev, DAY, 1)
    tz = (temp - 11.0) / 6.0
    X[:, :, 4] = tz
    X[:, :, 5] = tz ** 2 - 1
    X[:, :, 6] = off
    hh = np.arange(T) % DAY
    for k in (1, 2):
        X[:, :, 5 + 2 * k] = np.sin(2 * np.pi * k * hh / DAY)
        X[:, :, 6 + 2 * k] = np.cos(2 * np.pi * k * hh / DAY)
    X[:, :, 11] = 1.0
    return X


def gbm_X(X, dow):
    """as gbm_pilot.gbm_X: 11 non-constant linear features + half-hour index + day of week."""
    N, T, p = X.shape
    hh = np.broadcast_to((np.arange(T) % DAY).astype(np.float32), (N, T))[..., None]
    dw = np.broadcast_to(dow.astype(np.float32), (N, T))[..., None]
    return np.concatenate([X[..., :11], hh, dw], -1)


def profile_feats(Z, sl):
    seg = Z[:, sl]
    n = seg.shape[1] // DAY * DAY
    prof = seg[:, :n].reshape(len(Z), -1, DAY).mean(1)
    return (prof - prof.mean(1, keepdims=True)) / (prof.std(1, keepdims=True) + 1e-9)


def cluster(F, seed):
    from sklearn.cluster import KMeans
    return {K: KMeans(K, n_init=5, random_state=seed).fit(F).labels_ for K in (2, 4, 8)}


# ------------------------------------------------------------------ linear models (as ra2)
def gram(X, Z, sl):
    Xs = X[:, sl].astype(np.float64)
    return np.einsum('ntp,ntq->npq', Xs, Xs), np.einsum('ntp,nt->np', Xs, Z[:, sl])


def solve(A, b, lam=1e-3):
    return np.linalg.solve(A + lam * np.eye(A.shape[-1]), b[..., None])[..., 0]


def fit_linear(XtX, Xty, labels, local_lam=1e-3):
    N, p = Xty.shape
    B = np.zeros((N, 5, p))
    B[:, 0] = solve(XtX.sum(0), Xty.sum(0))
    for j, K in enumerate((2, 4, 8)):
        lab = labels[K]
        for c in range(K):
            idx = lab == c
            B[idx, j + 1] = solve(XtX[idx].sum(0), Xty[idx].sum(0))
    B[:, 4] = solve(XtX, Xty, local_lam)
    return B


def lin_errors(X, Z, B, sl):
    yhat = np.einsum('ntp,nmp->ntm', X[:, sl].astype(np.float64), B)
    return Z[:, sl, None] - yhat


# ------------------------------------------------------------------ simplex weights
_SUPS = {m: [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)] for m in range(1, 6)}


def _prep(Q, ridge):
    M = Q.shape[-1]
    Q = Q.reshape(-1, M, M)
    Q = 0.5 * (Q + np.transpose(Q, (0, 2, 1)))
    tr = np.trace(Q, axis1=1, axis2=2)
    return Q + (ridge * np.maximum(tr, 1e-12) / M)[:, None, None] * np.eye(M), tr


def simplex_enum(Q, ridge=1e-8):
    """Pilot solver (ra2.simplex_batch): exact support enumeration, M <= 5."""
    sh, M = Q.shape[:-2], Q.shape[-1]
    Q, _ = _prep(Q, ridge)
    best = np.full(len(Q), np.inf)
    W = np.full((len(Q), M), 1.0 / M)
    for S in _SUPS[M]:
        QS = Q[:, S][:, :, S]
        z = np.linalg.solve(QS, np.ones((len(Q), len(S), 1)))[..., 0]
        s = z.sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            w = z / s[:, None]
            val = 1.0 / s
        ok = (s > 0) & np.all(w >= -1e-10, 1) & (val < best) & np.isfinite(val)
        if ok.any():
            best[ok] = val[ok]
            W[ok] = 0
            W[np.ix_(ok, S)] = np.clip(w[ok], 0, None)
    W /= W.sum(1, keepdims=True)
    return W.reshape(*sh, M)


def _solve_masked(Q, P):
    M = Q.shape[-1]
    A = np.where(P[:, :, None] & P[:, None, :], Q, 0.0) + np.eye(M) * (~P)[:, :, None]
    return np.linalg.solve(A, P.astype(float)[..., None])[..., 0]


def simplex_lh(Q, ridge=1e-8, tol=1e-10):
    """Exact batched solver of min w'Qw s.t. w >= 0, sum w = 1 for any M.

    Uses the equivalence with the NNLS-type problem min_{z>=0} z'Qz - 2 1'z (w = z / sum z) and
    Lawson-Hanson active-set iterations, vectorised over the batch with masked fixed-size solves.
    """
    sh, M = Q.shape[:-2], Q.shape[-1]
    Q, tr = _prep(Q, ridge)
    Q = Q / (np.maximum(tr, 1e-12) / M)[:, None, None]          # scale-free (w unchanged)
    B = len(Q)
    z = np.zeros((B, M))
    P = np.zeros((B, M), bool)
    for _ in range(4 * M):
        g = 1.0 - np.einsum('bkl,bl->bk', Q, z)
        cand = ~P & (g > tol)
        act = cand.any(1)
        if not act.any():
            break
        ia = np.where(act)[0]
        j = np.argmax(np.where(cand[ia], g[ia], -np.inf), 1)
        P[ia, j] = True
        work = ia
        for _ in range(M + 2):
            if len(work) == 0:
                break
            s = _solve_masked(Q[work], P[work])
            Pi, zi = P[work], z[work]
            bad = Pi & (s <= tol)
            nf = bad.any(1)
            z[work[~nf]] = s[~nf]
            if nf.any():
                r = work[nf]
                zb, sb, bb = zi[nf], s[nf], bad[nf]
                with np.errstate(divide='ignore', invalid='ignore'):
                    ratio = np.where(bb, zb / (zb - sb), np.inf)
                alpha = np.clip(ratio.min(1), 0, 1)
                zn = zb + alpha[:, None] * (sb - zb)
                Pn = Pi[nf] & (zn > tol)
                zn[~Pn] = 0.0
                z[r], P[r] = zn, Pn
            work = work[nf]
    tot = z.sum(1)
    W = np.where(tot[:, None] > 0, z / np.where(tot > 0, tot, 1)[:, None], 1.0 / M)
    return W.reshape(*sh, M)


def simplex_batch(Q, ridge=1e-8):
    return simplex_enum(Q, ridge) if Q.shape[-1] <= 5 else simplex_lh(Q, ridge)


def norm_Q(Q):
    s = np.einsum('...kk->...', Q) / Q.shape[-1]
    return Q / np.maximum(s, 1e-12)[..., None, None]


def loo_mean(Qn, labels):
    out = np.empty_like(Qn)
    tot = Qn.sum(0); N = len(Qn)
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        s = Qn[idx].sum(0)
        if len(idx) > 1:
            out[idx] = (s[None] - Qn[idx]) / (len(idx) - 1)
        else:
            out[idx] = (tot[None] - Qn[idx]) / (N - 1)
    return out
