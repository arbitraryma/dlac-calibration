"""Core risk machinery for the risk-pooling novelty experiment.

Conventions (identical to ../pilots/ibex_run/evaluate.py, the completed full-scale experiment):
  * E has shape (N, D*48, M): candidate forecast errors on the households' standardised scale
    (training-window mean / sd), for the D = 28 validation + 28 test days of one window.
  * day k uses only errors of days < k (forecast issued at midnight before day k; all 48 errors of day k-1
    are observed by then).
  * 8 slots of 6 half-hours. Q_slot(i, s) = mean of e e' over the 6V half-hours of slot s in [k-V, k);
    Q_all(i) = mean over all 48V half-hours (UNCENTRED second moments).
  * normalisation: every matrix is divided by trace/M (mean diagonal), as in the original (norm_Q).
"""
import itertools
import numpy as np

DAY = 48
S_SLOTS = 8
R_SLOT = DAY // S_SLOTS


# ------------------------------------------------------------------ cumulative sums over days
class Cum:
    """Cumulative per-day sums of e e', e and (e'e)^2 per household and slot (prefix sums over days)."""

    def __init__(self, E, S=S_SLOTS):
        self.E = E
        self.N, n, self.M = E.shape
        self.S = S
        self.r = DAY // S
        self.D = n // DAY
        Er = E.reshape(self.N, self.D, S, self.r, self.M)
        c2 = np.einsum('ndsrk,ndsrl->ndskl', Er, Er)
        c1 = Er.sum(3)
        c4 = (np.einsum('ndsrk,ndsrk->ndsr', Er, Er) ** 2).sum(3)
        z = lambda a: np.concatenate([np.zeros((1,) + a.shape[:1] + a.shape[2:]), np.cumsum(np.moveaxis(a, 1, 0), 0)])
        self.c2, self.c1, self.c4 = z(c2), z(c1), z(c4)          # (D+1, N, S, ...)

    def Q(self, lo, hi):
        """raw uncentred slot and all-day second-moment matrices over days [lo, hi)."""
        C = self.c2[hi] - self.c2[lo]
        n = (hi - lo) * self.r
        return C / n, C.sum(1) / (n * self.S)

    def moments(self, lo, hi):
        """slot-level: mean vector, uncentred Q, mean of (e'e)^2, count."""
        n = (hi - lo) * self.r
        return ((self.c1[hi] - self.c1[lo]) / n, (self.c2[hi] - self.c2[lo]) / n,
                (self.c4[hi] - self.c4[lo]) / n, n)

    def day_err(self, k, W):
        """combined errors on day k; W (N, M) series weights or (N, S, M) slot weights -> (N, 48)."""
        e = self.E[:, k * DAY:(k + 1) * DAY]
        if W.ndim == 2:
            return np.einsum('ntm,nm->nt', e, W)
        return np.einsum('ntm,ntm->nt', e, np.repeat(W, self.r, axis=1))

    def day_slot_sse(self, k, W):
        e = self.day_err(k, W)
        return (e.reshape(self.N, self.S, self.r) ** 2).sum(2)


def trace_scale(Q):
    return np.einsum('...kk->...', Q) / Q.shape[-1]


def norm_Q(Q):
    return Q / np.maximum(trace_scale(Q), 1e-12)[..., None, None]


# ------------------------------------------------------------------ exact simplex QP (with linear term)
_SUPS = {m: [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)] for m in range(1, 7)}


def simplex_qp(A, c=None, ridge=1e-8):
    """Exact batched solver of  min_w  w'Aw - 2 c'w  s.t.  w >= 0, 1'w = 1  (A symmetric PSD), M <= 6.

    Support enumeration: on each face S, the KKT system A_S w_S - c_S = nu 1, 1'w_S = 1 gives the face
    optimum; the global optimum is the feasible (w_S >= 0) face optimum with the smallest objective
    (strict convexity via a tiny trace-scaled ridge, identical to the original solver's _prep).
    With c = None this is exactly the original simplex_enum.
    """
    sh, M = A.shape[:-2], A.shape[-1]
    A = A.reshape(-1, M, M)
    A = 0.5 * (A + np.transpose(A, (0, 2, 1)))
    tr = np.trace(A, axis1=1, axis2=2)
    A = A + (ridge * np.maximum(tr, 1e-12) / M)[:, None, None] * np.eye(M)
    B = len(A)
    best = np.full(B, np.inf)
    W = np.full((B, M), 1.0 / M)
    if c is None:                                   # fast path: min w'Aw on the simplex (= original simplex_enum)
        for S in _SUPS[M]:
            z = np.linalg.solve(A[:, S][:, :, S], np.ones((B, len(S), 1)))[..., 0]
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
    cc = np.asarray(c, float).reshape(B, M)
    for S in _SUPS[M]:
        AS = A[:, S][:, :, S]
        rhs = np.concatenate([np.ones((B, len(S), 1)), cc[:, S, None]], 2)
        sol = np.linalg.solve(AS, rhs)
        u, v = sol[..., 0], sol[..., 1]            # A^-1 1, A^-1 c
        su, sv = u.sum(1), v.sum(1)
        with np.errstate(divide='ignore', invalid='ignore'):
            nu = (1 - sv) / su
            w = v + nu[:, None] * u
            Aw = np.einsum('bkl,bl->bk', AS, w)
            val = np.einsum('bk,bk->b', w, Aw) - 2 * np.einsum('bk,bk->b', cc[:, S], w)
        ok = np.isfinite(val) & np.all(w >= -1e-10, 1) & (val < best - 1e-15)
        if ok.any():
            best[ok] = val[ok]
            W[ok] = 0
            W[np.ix_(ok, S)] = np.clip(w[ok], 0, None)
    W /= W.sum(1, keepdims=True)
    return W.reshape(*sh, M)


# ------------------------------------------------------------------ cross-household targets
def loo_group_mean(X, labels):
    """leave-one-out mean of X over households with the same label (target household excluded).
    Singleton groups fall back to the LOO mean over all households (as the original loo_mean)."""
    out = np.empty_like(X)
    tot = X.sum(0)
    N = len(X)
    for g in np.unique(labels):
        idx = np.where(labels == g)[0]
        s = X[idx].sum(0)
        if len(idx) > 1:
            out[idx] = (s[None] - X[idx]) / (len(idx) - 1)
        else:
            out[idx] = (tot[None] - X[idx]) / (N - 1)
    return out


def neighbour_mean(X, nbr, wts=None):
    """X (N, S, M, M); nbr (N, S, K) indices of neighbours per household and slot (self excluded);
    wts (N, S, K) normalised weights or None (uniform). Returns (N, S, M, M)."""
    N, S = X.shape[:2]
    sidx = np.arange(S)[None, :, None]
    G = X[nbr, sidx]                                  # (N, S, K, M, M)
    if wts is None:
        return G.mean(2)
    return np.einsum('nsk,nskab->nsab', wts, G)


def risk_embedding(Sg, kind, c=1.0):
    """embedding whose Euclidean distance equals the risk distance. Sg (..., M, M) normalised signatures.
    R1: Frobenius of S_i - S_j.  R2: Euclidean of diag (relative candidate performance).
    R3: decision-oriented: ||A dS A||_F^2 + c ||A dS 1/M||^2, A = I - 11'/M (linear in S)."""
    M = Sg.shape[-1]
    if kind == 'R1':
        return Sg.reshape(*Sg.shape[:-2], M * M)
    if kind == 'R2':
        return np.einsum('...kk->...k', Sg)
    if kind == 'R3':
        A = np.eye(M) - 1.0 / M
        q = np.einsum('ab,...bc,cd->...ad', A, Sg, A).reshape(*Sg.shape[:-2], M * M)
        l = np.einsum('ab,...bc->...a', A, Sg) / M            # A S 1/M
        return np.concatenate([q, np.sqrt(c) * l], -1)
    raise ValueError(kind)


def pairwise_d2(F):
    """F (N, S, p) -> squared distances (S, N, N); self distance set to +inf."""
    Fs = np.moveaxis(F, 1, 0)
    sq = (Fs ** 2).sum(-1)
    D2 = sq[:, :, None] + sq[:, None, :] - 2 * np.einsum('snp,smp->snm', Fs, Fs)
    D2 = np.maximum(D2, 0)
    N = F.shape[0]
    D2[:, np.arange(N), np.arange(N)] = np.inf
    return D2


def knn_from_d2(D2, K):
    """D2 (S, N, N) -> neighbour indices (N, S, K) of the K nearest (self excluded by the inf diagonal)."""
    K = min(K, D2.shape[1] - 1)
    idx = np.argpartition(D2, K - 1, axis=2)[:, :, :K]
    return np.moveaxis(idx, 0, 1)


def soft_from_d2(D2, ch, shortlist=100):
    """kernel weights pi_ij ∝ exp(-D^2 / h^2) over a shortlist of nearest neighbours, h = ch * median
    distance from i to the shortlist (per household and slot). Returns (nbr (N,S,K), wts (N,S,K))."""
    K = min(shortlist, D2.shape[1] - 1)
    idx = np.argpartition(D2, K - 1, axis=2)[:, :, :K]            # (S, N, K)
    d2 = np.take_along_axis(D2, idx, 2)
    h2 = (ch ** 2) * np.maximum(np.median(d2, 2, keepdims=True), 1e-12)
    z = -d2 / h2
    w = np.exp(z - z.max(2, keepdims=True))
    w /= w.sum(2, keepdims=True)
    return np.moveaxis(idx, 0, 1), np.moveaxis(w, 0, 1)


def random_knn(N, S, K, rng):
    """K random other households per household (same set for all slots); self excluded."""
    K = min(K, N - 1)
    out = np.empty((N, K), int)
    for i in range(N):
        c = rng.choice(N - 1, K, replace=False)
        out[i] = c + (c >= i)
    return np.repeat(out[:, None, :], S, 1)


# ------------------------------------------------------------------ Ledoit-Wolf (analytic) shrinkage
def lw_shrink(mu, Q, Q4, n, centred=True):
    """Ledoit-Wolf (2004) shrinkage toward m*I, per (household, slot), from slot moments.

    centred=True : shrink the sample covariance C = Q - mu mu' (MLE, divisor n) toward (tr C / M) I, then add
                   back mu mu' -> Q_LW = C_LW + mu mu' (covariance shrinkage; mean term untouched).
    centred=False: apply the same estimator formula to the uncentred second moments x x' (risk-matrix shrinkage).
    The intensity uses pi = mean ||x x' - Q||_F^2 / n, which assumes serially independent rows; half-hourly
    errors are serially correlated, so this intensity is too small (documented limitation).
    For the centred case pi is computed with the uncentred fourth moment (approximation: exact only if mu = 0).
    """
    M = Q.shape[-1]
    C = Q - np.einsum('...a,...b->...ab', mu, mu) if centred else Q
    m = trace_scale(C)
    I = np.eye(M)
    d2 = ((C - m[..., None, None] * I) ** 2).sum((-1, -2))
    fro2 = (Q ** 2).sum((-1, -2))
    b2 = np.maximum(Q4 - fro2, 0) / n                     # mean ||xx' - Q||^2 / n
    b2 = np.minimum(b2, d2)
    rho = np.where(d2 > 0, b2 / np.maximum(d2, 1e-300), 1.0)
    CL = rho[..., None, None] * m[..., None, None] * I + (1 - rho)[..., None, None] * C
    out = CL + (np.einsum('...a,...b->...ab', mu, mu) if centred else 0)
    return out, rho
