"""Per-(dataset, window, V) experiment runner.

Information protocol (pre-registered, 02_PREREGISTERED_EXPERIMENTAL_DESIGN.md):
  day index k = 0..55 within the window file: 0..27 validation, 28..55 test.
  forecast for day k uses errors of days [max(0, k - V), k) only (current window) and, for reference
  signatures, [max(0, k - Vref), k).
  UNIFIED tuning ('U'): prequential origins k = 14..27 for every tuned method and every V (warm-up = the first
  14 validation days; at V = 28 the history is truncated to k days, identically for all methods).
  ORIGINAL tuning ('O'): the completed experiment's protocol (origins k in [28 - V + ceil(V/2), 28), history
  [max(28 - V, k - V), k)) -- used only for the reproduced M12-O / M13-O baselines.
  Test days k = 28..55; selection never looks at test days.
"""
import json, os, time
import numpy as np
from .core import (Cum, DAY, norm_Q, trace_scale, simplex_qp, loo_group_mean, neighbour_mean, risk_embedding,
                   pairwise_d2, knn_from_d2, soft_from_d2, random_knn, lw_shrink)

NV, NT = 28, 28
TUNE0 = 14
DAYS = list(range(TUNE0, NV + NT))          # 14..55
J_TUNE = slice(0, NV - TUNE0)               # 14 tuning origins
J_TEST = slice(NV - TUNE0, NV + NT - TUNE0)  # 28 test days

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0]
AB = [(a, b) for a in ALPHAS for b in ALPHAS if a + b <= 1 + 1e-9]
LAMS = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
GAMS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]
FGC_GRID = [(0.0, g) for g in (0.1, 1.0, 10.0, np.inf)]   # reduced for cost (02 §12); lam > 0 ~ ridge_ew
KS = [10, 30, 100]
CHS = [0.5, 1.0, 2.0]
DISTS = ['R1', 'R2', 'R3']
VREFS = [14, 28]
RAND_PART_SEEDS = 5
RAND_K_SEEDS = 3
KAPPA = 1.0                                  # M17: weight of the cross-household mean tuning curve
PRIMARY = {                                  # families with full per-slot output (pre-registered)
    'ew', 'sap', 'slot_sap', 'ridge_ew', 'ridge_pool', 'shr_I', 'shr_diag', 'lw_cov', 'lw_Q', 'fgc_global',
    'fgc_cluster', 'tw|global|cur', 'tw|cluster|cur', 'tw|global|ref', 'tw|cluster|ref', 'tw|randpart0|cur',
    'tw|randK30s0|ref', 'tw|riskK|R3|28|30|ref', 'tw|riskS|R3|28|1.0|ref', 'tw|riskK|R3|28|30|cur',
    'tw|riskS|R3|28|1.0|cur'}


# ------------------------------------------------------------------ helpers
def window_lo(k, V):
    return max(0, k - V)


class DayState:
    """everything a family needs on day k (computed from errors of days < k only)."""

    def __init__(self, cum, k, V):
        self.k = k
        lo = window_lo(k, V)
        Qs, Qa = cum.Q(lo, k)
        self.Qs, self.Qa = norm_Q(Qs), norm_Q(Qa)
        self.mu, _, self.Q4, self.n = cum.moments(lo, k)
        self.Qs_raw = Qs
        self.ref = {}
        for Vr in VREFS:
            self.ref[Vr] = norm_Q(cum.Q(window_lo(k, Vr), k)[0])


def two_way_grid(ds, P):
    """(nAB, N, S, M, M) mixtures (1-a-b) Qs + a Qa + b P."""
    out = []
    for a, b in AB:
        m = (1 - a - b) * ds.Qs
        if a > 0:
            m = m + a * ds.Qa[:, None]
        if b > 0:
            m = m + b * P
        out.append(m)
    return np.stack(out)


def fgc_weights(Q, groups, lam, gam, iters=30, W0=None):
    """Soft-global forecast combination of Thompson, Qian & Vasnev (2024, Eq. 4), q = 2, simplex weights,
    task scaling tau_k = local optimum (Sec. 2.5), grouped penalty (Sec. 2.4). Tasks = households (one problem
    per slot). Solved by exact block-coordinate descent: wbar_g = group mean of w (closed form for q = 2),
    then each w_k = argmin_simplex w'(Q_k/tau_k + (lam/tau_k + gam) I) w - 2 gam wbar'w.
    gam = inf gives the hard-global (shared weight per group) solution.
    Q: (N, S, M, M) normalised slot matrices; groups: (N,) labels."""
    N, S, M, _ = Q.shape
    I = np.eye(M)
    Ql = Q + lam * I
    Wloc = simplex_qp(Ql)
    tau = np.einsum('nsa,nsab,nsb->ns', Wloc, Ql, Wloc)
    Qt = Ql / tau[..., None, None]
    if np.isinf(gam):
        W = np.empty_like(Wloc)
        for g in np.unique(groups):
            idx = groups == g
            W[idx] = simplex_qp(Qt[idx].sum(0))[None]
        return W
    W = Wloc.copy() if W0 is None else W0.copy()
    A = Qt + gam * I
    for _ in range(iters):
        wbar = np.empty_like(W)
        for g in np.unique(groups):
            idx = groups == g
            wbar[idx] = W[idx].mean(0)[None]
        Wn = simplex_qp(A, gam * wbar)
        dlt = np.abs(Wn - W).max()
        W = Wn
        if dlt < 1e-5:
            break
    return W


# ------------------------------------------------------------------ family definitions
def family_names(cfg):
    fams = ['ew', 'sap', 'slot_sap', 'ridge_ew', 'ridge_pool', 'shr_I', 'shr_diag', 'lw_cov', 'lw_Q']
    tg = ['global', 'cluster'] + [f'randpart{s}' for s in range(RAND_PART_SEEDS)] + \
         [f'randK{K}s{s}' for K in KS for s in range(RAND_K_SEEDS)] + \
         [f'riskK|{R}|{Vr}|{K}' for R in DISTS for Vr in VREFS for K in KS] + \
         [f'riskS|{R}|{Vr}|{c}' for R in DISTS for Vr in VREFS for c in CHS]
    for t in tg:
        for src in ('cur', 'ref'):
            fams.append(f'tw|{t}|{src}')
    fams += ['fgc_global', 'fgc_cluster']          # slowest families last (checkpointed separately)
    if cfg.get('families_subset'):
        fams = [f for f in fams if f in cfg['families_subset']]
    return fams


def grid_of(fam):
    if fam in ('ew', 'sap', 'slot_sap', 'lw_cov', 'lw_Q'):
        return [None]
    if fam.startswith('ridge'):
        return LAMS
    if fam.startswith('shr'):
        return GAMS
    if fam.startswith('fgc'):
        return FGC_GRID
    return AB


class Context:
    """window-level fixed structures: labels, random neighbourhoods, risk neighbourhoods per day."""

    def __init__(self, cum, lab4, seed):
        self.cum = cum
        N = cum.N
        self.N, self.S = N, cum.S
        self.lab4 = lab4
        self.glob = np.zeros(N, int)
        self.randpart = [lab4[np.random.default_rng(1000 * seed + s).permutation(N)] for s in range(RAND_PART_SEEDS)]
        self.randK = {(K, s): random_knn(N, cum.S, K, np.random.default_rng(2000 * seed + 10 * K + s))
                      for K in KS for s in range(RAND_K_SEEDS)}
        self._risk = {}

    def risk_struct(self, k):
        """risk neighbourhoods for day k from reference windows ending at k (computed once per day)."""
        if k in self._risk:
            return self._risk[k]
        out = {}
        for Vr in VREFS:
            Sg = norm_Q(self.cum.Q(window_lo(k, Vr), k)[0])
            for R in DISTS:
                D2 = pairwise_d2(risk_embedding(Sg, R))
                for K in KS:
                    out[('K', R, Vr, K)] = knn_from_d2(D2, K)
                for c in CHS:
                    out[('S', R, Vr, c)] = soft_from_d2(D2, c)
                if R == 'R3' and Vr == 28:
                    out['d2_R3_28'] = D2            # diagnostics
        self._risk = {k: out}                      # keep one day only (days are visited in order)
        return out

    def target(self, name, src, ds):
        """cross-household target P (N, S, M, M), target household always excluded."""
        if src == 'cur':
            X = ds.Qs
        else:
            Vr = int(name.split('|')[2]) if name.startswith('risk') else 28
            X = ds.ref[Vr]
        if name == 'global':
            return loo_group_mean(X, self.glob)
        if name == 'cluster':
            return loo_group_mean(X, self.lab4)
        if name.startswith('randpart'):
            return loo_group_mean(X, self.randpart[int(name[8:])])
        if name.startswith('randK'):
            K, s = name[5:].split('s')
            return neighbour_mean(X, self.randK[(int(K), int(s))])
        parts = name.split('|')
        rs = self.risk_struct(ds.k)
        if parts[0] == 'riskK':
            return neighbour_mean(X, rs[('K', parts[1], int(parts[2]), int(parts[3]))])
        nbr, w = rs[('S', parts[1], int(parts[2]), float(parts[3]))]
        return neighbour_mean(X, nbr, w)


def family_weights(fam, ds, ctx, state):
    """weights (nθ, N, S, M) for every grid point of family `fam` on day ds.k."""
    N, S = ctx.N, ctx.S
    M = ds.Qs.shape[-1]
    I = np.eye(M)
    if fam == 'ew':
        return np.full((1, N, S, M), 1.0 / M)
    if fam == 'sap':
        return np.repeat(simplex_qp(ds.Qa)[None, :, None], S, 2)
    if fam == 'slot_sap':
        return simplex_qp(ds.Qs)[None]
    if fam == 'ridge_ew':           # min w'Qw + lam ||w - 1/M||^2  ==  min w'(Q + lam I) w on the simplex
        return np.stack([simplex_qp(ds.Qs + l * I) for l in LAMS])
    if fam == 'ridge_pool':         # w0 = simplex weights of the LOO global mean slot risk (past errors only)
        w0 = simplex_qp(loo_group_mean(ds.Qs, ctx.glob))
        return np.stack([simplex_qp(ds.Qs + l * I, l * w0) for l in LAMS])
    if fam == 'shr_I':              # trace-normalised: scaled identity target = I
        return np.stack([simplex_qp((1 - g) * ds.Qs + g * I) for g in GAMS])
    if fam == 'shr_diag':
        Dg = ds.Qs * I
        return np.stack([simplex_qp((1 - g) * ds.Qs + g * Dg) for g in GAMS])
    if fam == 'lw_cov':
        Q, rho = lw_shrink(ds.mu, ds.Qs_raw, ds.Q4, ds.n, centred=True)
        state.setdefault('rho_cov', []).append(rho.mean())
        return simplex_qp(Q)[None]
    if fam == 'lw_Q':
        Q, rho = lw_shrink(ds.mu, ds.Qs_raw, ds.Q4, ds.n, centred=False)
        state.setdefault('rho_Q', []).append(rho.mean())
        return simplex_qp(Q)[None]
    if fam.startswith('fgc'):
        groups = ctx.glob if fam == 'fgc_global' else ctx.lab4
        out, prev = [], None
        for lam, g in FGC_GRID:
            W = fgc_weights(ds.Qs, groups, lam, g, W0=prev if (prev is not None and not np.isinf(g)) else None)
            if not np.isinf(g):
                prev = W
            out.append(W)
        return np.stack(out)
    _, tname, src = fam.split('|', 1)[0], fam.split('|')[1:-1], fam.split('|')[-1]
    P = ctx.target('|'.join(tname), src, ds)
    mix = two_way_grid(ds, P)
    return simplex_qp(mix)


# ------------------------------------------------------------------ selection rules
def rules_for(fam, grid):
    if len(grid) == 1:
        return {'fixed': None}
    r = {'glob': None, 'slot': None, 'hh': None, 'hh_shr': None}
    if fam.startswith('tw|'):
        r['b_only'] = [i for i, (a, b) in enumerate(AB) if a == 0]
        r['a_only'] = [i for i, (a, b) in enumerate(AB) if b == 0]
    return r


def select(L, rule, allowed):
    """L: (nθ, N, nJ, S) slot SSE over all days; uses tuning days only. Returns chosen θ index (N, S)."""
    nth, N, _, S = L.shape
    Lt = L[:, :, J_TUNE].sum(2)                     # (nθ, N, S)
    idx = np.arange(nth) if allowed is None else np.array(allowed)
    Lt = Lt[idx]
    if rule in ('glob', 'b_only', 'a_only', 'fixed'):
        c = np.full((N, S), idx[np.argmin(Lt.sum((1, 2)))])
    elif rule == 'slot':
        c = np.broadcast_to(idx[np.argmin(Lt.sum(1), 0)][None], (N, S)).copy()
    elif rule == 'hh':
        c = np.repeat(idx[np.argmin(Lt.sum(2), 0)][:, None], S, 1)
    elif rule == 'hh_shr':
        own = Lt.sum(2)                              # (nθ, N)
        own = own / np.maximum(own.mean(0, keepdims=True), 1e-12)   # scale-free per household
        avg = own.mean(1, keepdims=True)
        c = np.repeat(idx[np.argmin(own + KAPPA * avg, 0)][:, None], S, 1)
    else:
        raise ValueError(rule)
    return c


def take(L, c):
    """L (nθ, N, nJ, S, ...) at chosen θ per (N, S) -> (N, nJ, S, ...)"""
    N, S = c.shape
    n_idx = np.arange(N)[:, None]
    s_idx = np.arange(S)[None, :]
    X = np.moveaxis(L, 2, 3)                         # (nθ, N, S, nJ, ...)
    return np.moveaxis(X[c, n_idx, s_idx], 2, 1)     # (N, nJ, S, ...)


# ------------------------------------------------------------------ run one (dataset, window, V)
def run_task(cache, V, outdir, cfg, log=print):
    d = np.load(cache, allow_pickle=True)
    E = d['E'].astype(np.float64)
    lab4 = d['lab4']
    seed = int(d['window'])
    cum = Cum(E)
    ctx = Context(cum, lab4, seed)
    os.makedirs(outdir, exist_ok=True)
    fams = family_names(cfg)
    todo = [f for f in fams if not os.path.exists(os.path.join(outdir, fname(f)))]
    log(f'V={V}: {len(todo)}/{len(fams)} families to run (checkpointed)')
    if not todo:
        return
    t0 = time.time()
    chunk = int(cfg.get('family_chunk', 12))
    slow = [f for f in todo if f.startswith('fgc')]
    todo = [f for f in todo if not f.startswith('fgc')] + slow
    for c0 in range(0, len(todo), chunk):          # chunks bound memory; each chunk checkpoints on save
        part = todo[c0:c0 + chunk]
        ctx._risk = {}
        res = {f: dict(W=[], sse=[], sae=[], se=[]) for f in part}
        aux = {}
        for k in DAYS:
            ds = DayState(cum, k, V)
            for f in part:
                W = family_weights(f, ds, ctx, aux.setdefault(f, {}))
                e = np.einsum('ntm,qntm->qnt', E[:, k * DAY:(k + 1) * DAY], np.repeat(W, cum.r, axis=2))
                er = e.reshape(len(W), cum.N, cum.S, cum.r)
                res[f]['sse'].append((er ** 2).sum(3).astype(np.float32))
                res[f]['sae'].append(np.abs(er).sum(3).astype(np.float32))
                res[f]['se'].append(er.sum(3).astype(np.float32))
                res[f]['W'].append(W.astype(np.float32))
        for f in part:
            save_family(f, res.pop(f), aux.get(f, {}), outdir, save_w=bool(cfg.get('save_weights')))
        log(f'  V={V}: {c0 + len(part)}/{len(todo)} families saved ({time.time() - t0:.0f}s)')
    log(f'V={V}: finished {len(todo)} families in {time.time() - t0:.0f}s')


def fname(f):
    return 'fam_' + f.replace('|', '__') + '.npz'


def save_family(f, r, aux, outdir, save_w=False):
    grid = grid_of(f)
    L = np.stack(r['sse'], 2)                       # (nθ, N, nJ, S)
    A = np.stack(r['sae'], 2)
    B = np.stack(r['se'], 2)
    W = np.stack(r['W'], 2)                         # (nθ, N, nJ, S, M)
    out = dict(grid=np.array([str(g) for g in grid]),
               tune_curve=L[:, :, J_TUNE].sum((1, 2, 3)) / (L.shape[1] * (NV - TUNE0) * DAY),
               tune_by_slot=L[:, :, J_TUNE].sum((1, 2)), tune_by_hh=L[:, :, J_TUNE].sum((2, 3)))
    for k, v in aux.items():
        out['aux_' + k] = np.array(v)
    for rule, allowed in rules_for(f, grid).items():
        c = select(L, rule, allowed)
        sse, sae, se = take(L, c), take(A, c), take(B, c)       # (N, nJ, S)
        Wc = take(W, c)[:, J_TEST]                               # (N, NT, S, M)
        out[f'{rule}|choice'] = c.astype(np.int16)
        out[f'{rule}|sse_d'] = sse.sum(2)                        # (N, nJ) daily, all days 14..55
        out[f'{rule}|sae_d'] = sae.sum(2)
        out[f'{rule}|sse_s'] = sse[:, J_TEST].sum(1)             # (N, S) test
        out[f'{rule}|sae_s'] = sae[:, J_TEST].sum(1)
        out[f'{rule}|bias'] = se[:, J_TEST].sum((1, 2)) / (NT * DAY)
        out[f'{rule}|wchg'] = np.abs(np.diff(Wc, axis=1)).sum(3).mean((1, 2))   # mean L1 daily weight change
        out[f'{rule}|wmean'] = Wc.mean((0, 1))                   # (S, M)
        if save_w and rule in ('glob', 'fixed'):                 # confirmatory run: AdaptV turnover (docs/07)
            out[f'{rule}|W_test'] = Wc.astype(np.float16)        # (N, NT, S, M)
        if f in PRIMARY:
            out[f'{rule}|sse_full'] = sse.astype(np.float32)     # (N, nJ, S)
            out[f'{rule}|sae_full'] = sae.astype(np.float32)
    if f in PRIMARY and len(grid) > 1:
        out['L_all'] = L.astype(np.float32)                      # for adaptive rules (M17-M19)
        out['A_all'] = A.astype(np.float32)
    np.savez_compressed(os.path.join(outdir, fname(f)), **out)
