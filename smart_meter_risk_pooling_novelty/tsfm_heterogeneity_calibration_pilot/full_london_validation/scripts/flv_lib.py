"""Full-London validation: data routing and the exact parallel calibration engine (protocol §4, §11).

Nothing in hcal/, scripts/run_cell.py, final_validation/scripts/fv_cell.py or fvlib.py is edited. This module
  * points hcal.cell.load_cell at this study's caches (mode A = persistence temperature, B = oracle temperature,
    orig = the original 200-household caches, used only for the equivalence audit);
  * restricts a cell to a fixed household subset (nested-N runs; forecasts, AdaptV and d are those of the full
    population, i.e. "forecasts fixed, vary N");
  * replaces hcal.engine.Calibrator.quantiles by a version that runs the identical per-(day, slot) computation in
    forked worker processes and reassembles the results. Each unit executes exactly the original code path, so the
    outputs are identical; IMPLEMENTATION_EQUIVALENCE_AUDIT.md verifies this on stored 200-household outputs.

Environment (set before importing hcal):  FLV_MODE (A | B | orig), FLV_N (all | 200 | 500 | ...), FLV_WORKERS.
"""
import os, sys
import numpy as np

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)                                  # tsfm_heterogeneity_calibration_pilot
NOV = os.path.dirname(HERE)
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
MODE = os.environ.get('FLV_MODE', 'A')
NSUB = os.environ.get('FLV_N', 'all')
DEV = {'london': [2, 6]}


def res_dir(mode=MODE, nsub=NSUB):
    if mode == 'orig':
        return os.path.join(FLV, 'results', 'equiv')
    return os.path.join(FLV, 'results', f'cfg{mode}' + ('' if nsub == 'all' else f'_n{nsub}'))


RES = res_dir()
os.environ['HCAL_RESULTS'] = RES                              # hcal.cell.RES -> absolute (os.path.join keeps it)
sys.path.insert(0, HERE); sys.path.insert(0, NOV)
from hcal import cell as CL  # noqa: E402
from hcal import engine as EN  # noqa: E402
assert CL.RES == RES


def src_root(mode=MODE):
    """root holding cache_pools/ and eval_pools/ of the full population (or the original study)."""
    return os.path.join(HERE, 'results') if mode == 'orig' else os.path.join(FLV, 'results', f'cfg{mode}')


def fm_file(m, ds, w, mode=MODE):
    if mode == 'orig':
        return CL.fm_path(m, ds, w)
    d = OLD if w in DEV.get(ds, []) else FLV
    return os.path.join(d, 'results/fm_raw', f'{m}_{ds}_w{w}_all.npz')


def subset_ids(ds, w):
    if MODE == 'orig' or NSUB == 'all':
        return None
    import pandas as pd
    return pd.read_csv(os.path.join(FLV, 'configs', 'nested', f'{ds}_w{w}_n{NSUB}.csv')).id.astype(str).values


def ensure_res():
    """sub-runs (nested N, equivalence) see the singles caches of their source under RES/cache_pools."""
    os.makedirs(RES, exist_ok=True)
    cp = os.path.join(RES, 'cache_pools')
    if MODE == 'orig':
        os.makedirs(cp, exist_ok=True)
        for f in os.listdir(os.path.join(HERE, 'results/cache_pools')):
            if f.startswith('singles_london') and not os.path.lexists(os.path.join(cp, f)):
                try:
                    os.symlink(os.path.join(HERE, 'results/cache_pools', f), os.path.join(cp, f))
                except FileExistsError:                       # concurrent array task created it
                    pass
    elif NSUB != 'all' and not os.path.lexists(cp):
        try:
            os.symlink(os.path.join(src_root(), 'cache_pools'), cp)
        except FileExistsError:
            pass


def adaptv_residuals(pool, ds, w, root):
    import itertools
    import rpool.core as core
    from rpool.core import Cum
    for m in (7, 8, 9):
        core._SUPS.setdefault(m, [list(c) for r in range(1, m + 1) for c in itertools.combinations(range(m), r)])
    from conformal.pointfc import tw_global_residuals, adaptv
    c = np.load(os.path.join(root, 'cache_pools', pool, f'{ds}_w{w}.npz'), allow_pickle=True)
    cum = Cum(c['E'].astype(np.float64))
    Rs = []
    for V in CL.VS:
        f = np.load(os.path.join(root, 'eval_pools', pool, f'{ds}_w{w}', f'V{V}', 'fam_tw__global__cur.npz'))
        ab = eval(str(f['grid'][f['glob|choice'][0, 0]]))
        Rs.append(tw_global_residuals(cum, ab, V))
    e, ch = adaptv(Rs)
    return e, ch, np.array([str(x) for x in c['ids']])


def pool_root(pool):
    """AV-P3 (FM only) does not depend on temperature: config A reuses config B's P3."""
    if MODE == 'A' and pool == 'P3':
        return src_root('B')
    return src_root()


def load_cell(ds, w):
    """hcal.cell.load_cell with this study's sources; identical computations."""
    root = src_root()
    sg = np.load(os.path.join(root, 'cache_pools', f'singles_{ds}_w{w}.npz'), allow_pickle=True)
    names = [str(x) for x in sg['names']]
    E = sg['E']
    ids = np.array([str(x) for x in sg['ids']])
    xf = os.path.join(root, 'cache_pools', f'nhits_{ds}_w{w}.npz')
    if os.path.exists(xf) and not any(n.startswith('nhits:') for n in names):
        x = np.load(xf, allow_pickle=True)
        assert (np.array([str(i) for i in x['ids']]) == ids).all()
        names = names + [str(n) for n in x['names']]
        E = np.concatenate([E, x['E']], 2)
    fm = {m: np.load(fm_file(m, ds, w), allow_pickle=True) for m in ('chronos2', 'timesfm25')}
    for m in fm:
        assert (np.array([str(x) for x in fm[m]['ids']]) == ids).all(), (m, ds, w)
    N = E.shape[0]
    Y = CL.lay(fm['chronos2']['Z'])
    col = lambda nm: CL.lay(E[:, :, names.index(nm)])
    c = dict(ds=ds, w=w, N=N, ids=ids, Y=Y, names=names, mean_load=sg['mean_load'].astype(float),
             sd_load=sg['sd_load'].astype(float), dev=w in DEV.get(ds, []))
    c['err'] = {b: col(nm) for b, nm in CL.SINGLE.items() if nm in names}
    for b, p in CL.POOLED.items():
        pr = pool_root(p)
        if all(os.path.exists(os.path.join(pr, 'eval_pools', p, f'{ds}_w{w}', f'V{V}', 'fam_tw__global__cur.npz'))
               for V in CL.VS):
            e, _, pid = adaptv_residuals(p, ds, w, pr)
            assert (pid == ids).all(), (p, ds, w)
            c['err'][b] = CL.lay(e)
    c['d'] = np.stack([col(nm) for nm in CL.P6], -1).std(-1)
    c['nq'] = {}
    for m in ('chronos2', 'timesfm25'):
        f = fm[m]
        lv = [round(float(x), 3) for x in f['levels']]
        Zq = f['Zq'].astype(np.float64).reshape(N, CL.ND, CL.S, CL.H, -1).transpose(1, 0, 2, 3, 4)
        c['nq'][m] = (lv, Zq)
    cq = np.load(os.path.join(NOV, 'results/moe_followup/cqr', f'{ds}_w{w}.npz'), allow_pickle=True)
    pos = {str(k): i for i, k in enumerate(cq['ids'])}
    sel = np.array([pos[k] for k in c['ids']])
    assert np.allclose(cq['mean_load'][sel], c['mean_load'], rtol=1e-5)
    c['lgbq'] = ([round(float(x), 3) for x in cq['qs']],
                 cq['Q'][sel].astype(np.float64).transpose(1, 0, 2, 3).reshape(CL.ND, N, CL.S, CL.H, -1))
    keep = subset_ids(ds, w)
    if keep is not None:
        c = restrict(c, keep)
    return c


def restrict(c, keep):
    pos = {k: i for i, k in enumerate(c['ids'])}
    r = np.array([pos[k] for k in keep])
    c = dict(c)
    for k in ('Y', 'd'):
        c[k] = c[k][:, r]
    c['err'] = {k: v[:, r] for k, v in c['err'].items()}
    c['nq'] = {k: (lv, Z[:, r]) for k, (lv, Z) in c['nq'].items()}
    c['lgbq'] = (c['lgbq'][0], c['lgbq'][1][:, r])
    c['ids'], c['mean_load'], c['sd_load'], c['N'] = c['ids'][r], c['mean_load'][r], c['sd_load'][r], len(r)
    return c


# ---------------------------------------------------------------- exact parallel Calibrator.quantiles
_ORIG_Q = EN.Calibrator.quantiles
_JOB = None


def _unit(ks):
    """run the ORIGINAL quantiles() on one (day, slot) unit: a shallow clone whose loop covers only that unit."""
    self, p, rhos, rho_arrays, kappa_deff = _JOB
    k, s = ks
    out, diag = _orig_unit(self, p, rhos, k, s, rho_arrays, kappa_deff)
    return k, s, out, diag


def _orig_unit(self, p, rhos, k, s, rho_arrays, kappa_deff):
    """Lines of hcal.engine.Calibrator.quantiles for one (k, s), verbatim except that results are returned."""
    import scipy.sparse as sp
    H, G = EN.H, self.G
    specs = list(rhos) + list((rho_arrays or {}).keys())
    w, b, nd = self._weights(k, s)
    K, N, n = w.shape
    flat = sp.csr_matrix((np.ones(N * n), (np.arange(N * n), b.ravel())), shape=(N * n, G + 2))
    HG = np.asarray((flat.T @ w.reshape(K, -1).T).T)
    CG = np.cumsum(HG[:, :G], 1)
    SG = HG[:, :G + 1].sum(1)
    S2G = (w ** 2).reshape(K, -1).sum(1)
    c = self.cidx[k, :, s, :] if self.loc else np.zeros((N, H), int)
    ii = np.repeat(np.arange(N), H)
    cc = c.ravel()
    T = N * H
    wo = w[cc, ii, :]
    bo = b[ii]
    idx = (np.arange(T)[:, None] * (G + 2) + bo).ravel()
    Ho = np.bincount(idx, wo.ravel(), T * (G + 2)).reshape(T, G + 2)
    Ci = np.cumsum(Ho[:, :G], 1)
    Si = Ho[:, :G + 1].sum(1)
    S2i = (wo ** 2).sum(1)
    Sg = SG[cc] - Si
    Fg = (CG[cc] - Ci) / (Sg + 1.0)[:, None]
    has_own = Si > 0
    Fi = Ci / (Si + 1.0)[:, None]
    ess_g = Sg ** 2 / np.maximum(S2G[cc] - S2i, 1e-300)
    ess_i = np.where(has_own, Si ** 2 / np.maximum(S2i, 1e-300), 0.0)
    out, infc = {}, {}
    for sp_ in specs:
        if isinstance(sp_, tuple) and sp_[0] == 'kappa':
            nstar = ess_i / kappa_deff
            rho = sp_[1] / (nstar + sp_[1])
        elif isinstance(sp_, (int, float)):
            rho = np.full(T, float(sp_))
        else:
            rho = np.repeat(rho_arrays[sp_][k, :, s], H)
        rho = np.where(has_own, np.clip(rho, 0, 1), 1.0)
        F = (1 - rho)[:, None] * Fi + rho[:, None] * Fg
        hit = F >= p - 1e-12
        any_ = hit.any(1)
        q = np.where(any_, self.grid[np.argmax(hit, 1)], np.inf)
        infc[sp_] = int((~any_).sum())
        out[sp_] = q.reshape(N, H)
    return out, dict(ess_g=ess_g.reshape(N, H), ess_i=ess_i.reshape(N, H), inf=infc, T=T)


def par_quantiles(self, p, rhos, days=range(EN.K0, EN.ND), rho_arrays=None, kappa_deff=1.0, want_ess=False):
    global _JOB
    nw = int(os.environ.get('FLV_WORKERS', '1'))
    specs = list(rhos) + list((rho_arrays or {}).keys())
    ND, S, H = EN.ND, EN.S, EN.H
    out = {sp_: np.full((ND, self.N, S, H), np.nan) for sp_ in specs}
    diag = dict(ess_g=np.full((ND, self.N, S, H), np.nan), ess_i=np.full((ND, self.N, S, H), np.nan),
                inf_share={sp_: 0 for sp_ in specs}, n_target=0)
    units = [(k, s) for k in days for s in range(S)]
    _JOB = (self, p, rhos, rho_arrays, kappa_deff)

    def take(r):
        k, s, o, d = r
        for sp_ in specs:
            out[sp_][k, :, s, :] = o[sp_]
            diag['inf_share'][sp_] += d['inf'][sp_]
        diag['ess_g'][k, :, s, :] = d['ess_g']
        diag['ess_i'][k, :, s, :] = d['ess_i']
        diag['n_target'] += d['T']
    if nw <= 1:
        for u in units:
            k, s = u
            o, d = _orig_unit(self, p, rhos, k, s, rho_arrays, kappa_deff)
            take((k, s, o, d))
    else:
        import multiprocessing as mp
        with mp.get_context('fork').Pool(nw) as pool:
            for r in pool.imap_unordered(_unit, units, chunksize=1):
                take(r)
    _JOB = None
    for sp_ in specs:
        diag['inf_share'][sp_] /= max(diag['n_target'], 1)
    return out, diag


def install(parallel=True):
    ensure_res()
    CL.load_cell = load_cell
    if parallel:
        EN.Calibrator.quantiles = par_quantiles
