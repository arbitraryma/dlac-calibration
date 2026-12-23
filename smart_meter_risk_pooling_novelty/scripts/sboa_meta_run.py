"""SBOA baseline + meta layer for one (year, dataset, window), all candidate sets (docs/10_SBOA_META_PREREG.md).

  python scripts/sboa_meta_run.py --year expl --dataset london --window 2

Inputs (read-only): candidate caches and rpool `tw|global|cur` outputs (primary set: the completed confirmatory run
of that year; lgbm-only / all-10: results/sboa/<year>/rpool; set C: the N-HiTS pilot, exploratory years only).
Output: results/sboa/<year>/out/<set>/<dataset>_w<k>.npz (+ .json with checks and timings).
"""
import argparse, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, '..', 'ibex_run'))
import numpy as np
from rpool.online import run_online_confirm
from rpool.sboa import run_sboa, sboa_grid
from rpool.meta import adaptv_preq, mlpoly_meta, NV, T0
from evaluate import dm_hln                       # ibex_run/evaluate.py (HLN-corrected DM)

DAY, ND, NT = 48, 56, 28
VS = [3, 7, 14, 28]
LAMS = [0.0, 1.0, 10.0, 100.0, 1000.0]
YEARS = {'expl': '/ibex/user/USER/ra_ms_sap/smart_meter_risk_pooling_novelty',
         'conf': '/ibex/user/USER/ra_ms_sap_y2/smart_meter_risk_pooling_novelty'}
META = ['AdaptV', 'MLPoly-hh', 'MLPoly-slot', 'BOA-hh', 'SBOA-pooled']
FIRST = T0 + 1                                    # day 15: first day all meta-experts are out of sample


def sources(year, ds, w):
    R = YEARS[year]
    out = {'primary': (f'{R}/results/cache_confirm/{ds}_w{w}.npz', f'{R}/results/confirm/{ds}_w{w}')}
    for st in ('lgbm5', 'all10'):
        out[st] = (f'{ROOT}/results/sboa/{year}/cache/{st}/{ds}_w{w}.npz', f'{ROOT}/results/sboa/{year}/rpool/{st}/{ds}_w{w}')
    if year == 'expl':
        for s in range(3):
            c = f'{ROOT}/results/cache_nhits/C_s{s}/{ds}_w{w}.npz'
            if os.path.exists(c):
                out[f'C_s{s}'] = (c, f'{ROOT}/results/nhits_eval/C_s{s}/{ds}_w{w}')
    return out


def bh_adj(p):
    n = len(p); o = np.argsort(p)
    q = np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n); out[o] = np.minimum(q, 1)
    return out


def run_set(cache, rdir, log):
    t0 = time.time()
    c = np.load(cache, allow_pickle=True)
    E = c['E'].astype(np.float64)
    N, _, M = E.shape
    tvar, tmad = c['tvar'].astype(float), c['tmad'].astype(float)
    fams = {V: np.load(f'{rdir}/V{V}/fam_tw__global__cur.npz') for V in VS}
    chk, err = {}, {}
    # meta-experts and baselines: half-hourly errors (N, 56, 48)
    err['AdaptV'], vch, th, chk['adaptv_preq_rel_sse'] = adaptv_preq(E, fams, VS, FIRST)
    # check vs rpool's frozen AdaptV on test days (summarize_confirm rule)
    Dv = np.stack([fams[V]['glob|sse_d'][:, NV - T0 - 7:].astype(float) for V in VS])
    pick = np.stack([np.argmin(Dv[:, :, i:i + 7].sum(2), 0) for i in range(NT)], 1)
    ref = Dv[pick, np.arange(N)[:, None], 7 + np.arange(NT)[None]]
    got = (err['AdaptV'][:, NV:] ** 2).sum(2)
    chk['adaptv_test_vs_rpool_rel'] = float(np.abs(got - ref).sum() / ref.sum())
    chk['adaptv_test_choice_equal'] = bool((vch[:, NV:] == pick).all())
    log(f'  AdaptV-preq done ({time.time() - t0:.0f}s) rel {chk["adaptv_preq_rel_sse"]:.1e} test {chk["adaptv_test_vs_rpool_rel"]:.1e}')
    for meth, S, nm in (('MLPoly', 1, 'MLPoly-hh'), ('MLPoly', 8, 'MLPoly-slot'), ('BOA', 1, 'BOA-hh')):
        err[nm] = run_online_confirm(E, S, meth)[0]
    vf = f'{rdir}/vfree.npz'
    if os.path.exists(vf):                                   # reproduction of the stored online baselines
        v = np.load(vf)
        for nm, key in (('MLPoly-hh', 'mlpoly_hh'), ('MLPoly-slot', 'mlpoly_slot'), ('BOA-hh', 'boa_hh')):
            if f'{key}|sse_d' not in v.files:
                continue
            s = (err[nm][:, T0:].reshape(N, -1, 8, 6) ** 2).sum((2, 3))
            chk[f'{nm}_vs_vfree_maxabs'] = float(np.abs(s - v[f'{key}|sse_d']).max())
    e_op, _ = run_sboa(E, 0.0, pooled=False, blocks=1, formula='opera')
    chk['sboa_opera_blocks1_vs_BOA-hh_maxabs'] = float(np.abs(e_op - err['BOA-hh']).max())
    e_pf, _ = run_sboa(E, 0.0, pooled=False, blocks=1, formula='profoc')
    chk['sboa_profoc_blocks1_vs_BOA-hh_rel_test_sse'] = float(
        (e_pf[:, NV:] ** 2).sum() / (err['BOA-hh'][:, NV:] ** 2).sum() - 1)
    sb = {}
    for var, pooled in (('SBOA-pooled', True), ('SBOA-hh', False)):
        errs, tune_sse, best, preq, Ws = sboa_grid(E, LAMS, pooled, tune=slice(T0, NV), keep_w_lam=True if pooled else None)
        e = errs[best].astype(np.float64).copy()
        sb[var] = dict(tune_sse=tune_sse, best=best, lam=LAMS[best], preq=preq,
                       test_sse_lam=(errs[:, :, NV:].astype(np.float64) ** 2).sum((1, 2, 3)))
        if pooled:
            sb[var]['W_best'] = Ws[best][0, NV:]                 # (28, 48, M) issued weights on test days
            ep = np.full_like(e, np.nan)                         # prequential-lambda version (meta-expert)
            for t in range(FIRST, ND):
                ep[:, t] = errs[preq[t], :, t]
            err['SBOA-pooled-preq'] = ep
            assert np.array_equal(ep[:, NV:], e[:, NV:])
        err[var] = e
    log(f'  SBOA done ({time.time() - t0:.0f}s) lam* pooled {sb["SBOA-pooled"]["lam"]} hh {sb["SBOA-hh"]["lam"]}')
    X = np.stack([err[k] if k != 'SBOA-pooled' else err['SBOA-pooled-preq'] for k in META], 3)   # (N, 56, 48, 5)
    mW = {}
    for mode in ('global', 'slot'):
        err[f'Meta-{mode}'], mW[mode] = mlpoly_meta(X, mode, FIRST)
    # outputs: daily SSE / SAE on days 14..55 (NaN where undefined), test half-hourly DM vs pairs
    names = [f'single:{str(x)}' for x in c['names']]
    for m in range(M):
        err[names[m]] = E[:, :, m].reshape(N, ND, DAY)
    keep = ['AdaptV', 'MLPoly-hh', 'MLPoly-slot', 'BOA-hh', 'SBOA-pooled', 'SBOA-hh', 'Meta-global', 'Meta-slot'] + names
    o = dict(names=np.array(keep), tvar=tvar, tmad=tmad, cand=np.array([str(x) for x in c['names']]),
             sse=np.stack([(err[k][:, T0:] ** 2).sum(2) for k in keep]).astype(np.float32),        # (nm, N, 42)
             sae=np.stack([np.abs(err[k][:, T0:]).sum(2) for k in keep]).astype(np.float32),
             meta_W_global=mW['global'], meta_W_slot=mW['slot'], meta_experts=np.array(META),
             adaptv_choice=vch, adaptv_theta=np.stack([th[V] for V in VS]), lams=np.array(LAMS),
             sboa_W_pooled_test=sb['SBOA-pooled']['W_best'].astype(np.float32))
    for var in ('SBOA-pooled', 'SBOA-hh'):
        for k in ('tune_sse', 'best', 'lam', 'preq', 'test_sse_lam'):
            o[f'{var}|{k}'] = sb[var][k]
    for a, b in (('AdaptV', 'SBOA-pooled'), ('AdaptV', 'SBOA-hh'), ('Meta-global', 'AdaptV'), ('Meta-slot', 'AdaptV')):
        st, p = dm_hln(err[a][:, NV:].reshape(N, -1), err[b][:, NV:].reshape(N, -1), h=DAY, loss='sq')
        o[f'dm|{a}|{b}|stat'] = st
        o[f'dm|{a}|{b}|padj'] = bh_adj(p)
    chk['seconds'] = round(time.time() - t0, 1)
    return o, chk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--year', required=True, choices=list(YEARS))
    ap.add_argument('--dataset', required=True)
    ap.add_argument('--window', type=int, required=True)
    ap.add_argument('--sets', nargs='*')
    a = ap.parse_args()
    T = time.time()
    log = lambda s: print(f'[{time.time() - T:7.1f}s] {s}', flush=True)
    for st, (cache, rdir) in sources(a.year, a.dataset, a.window).items():
        if a.sets and st not in a.sets:
            continue
        out = f'{ROOT}/results/sboa/{a.year}/out/{st}/{a.dataset}_w{a.window}.npz'
        if os.path.exists(out):
            log(f'{st}: exists, skipping')
            continue
        log(f'{st}: {cache}')
        o, chk = run_set(cache, rdir, log)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.savez_compressed(out, **o)
        json.dump(chk, open(out.replace('.npz', '.json'), 'w'), indent=1)
        log(f'{st}: saved; checks {json.dumps(chk)}')


if __name__ == '__main__':
    main()
