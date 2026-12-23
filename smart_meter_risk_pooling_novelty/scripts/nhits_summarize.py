"""N-HiTS strong-candidates pilot (docs/strong_candidates/00_PLAN.md §5-6) -> results/tables_nhits/*.csv, verdict.json

  python scripts/nhits_summarize.py

Reads the rpool outputs of every (set, seed) (results/nhits_eval/<set>_s<seed>/<ds>_w<k>/) and the caches.
Per (set, seed, window): per-household test arrays of each method; AdaptV (per household, each test day the V with
the smallest SSE over the previous 7 days, as summarize_confirm.py). Half-hourly combined test errors are rebuilt
(singles, EW, Qin-static: from the cache; MLPoly/BOA: rerun, parameter-free; rolling families: from the stored
test weights) and checked against rpool's daily SSE before they are used for DM tests (HLN, h = 48, BH 5 %).
Go / no-go: daily nMSE contributions averaged over seeds; ratio of sums per window; geo-mean over the 2 windows;
paired moving-block bootstrap (block 7, 2,000 draws, independent per window).
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '..', 'ibex_run'))
import numpy as np
import pandas as pd
from summarize import block_idx, NV, NT, TUNE0, DAY
from evaluate import dm_hln, bh                   # ibex_run/evaluate.py (HLN-corrected DM)
from rpool.online import run_online_confirm

S, LB = 8, 7
JT = slice(NV - TUNE0, NV + NT - TUNE0)
VS = [3, 7, 14, 28]
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
SEEDS = [0, 1, 2]
SETS = ['A', 'B', 'C', 'Ref']
FIXED = {'sap|fixed': 'SAP', 'slot_sap|fixed': 'Slot-SAP', 'shr_diag|glob': 'shrink->diag',
         'tw__global__cur|glob': 'two-way global'}
REPORT = ['AdaptV two-way global', 'AdaptV shrink->diag', 'two-way global@V7', 'two-way global@V14', 'SAP@V7',
          'SAP@V14', 'Slot-SAP@V7', 'Slot-SAP@V14', 'EW', 'Qin-static', 'MLPoly-slot', 'BOA-slot']
PRIMARY = 'AdaptV two-way global'
EVAL, CACHE, TAB = 'results/nhits_eval', 'results/cache_nhits', 'results/tables_nhits'


def rebuild_weights(Et, W):
    """Et (N, NT, 48, M) test errors, W (N, NT, S, M) -> (N, NT, 48) combined test errors."""
    return np.einsum('ntkm,ntkm->ntk', Et, np.repeat(W.astype(np.float64), DAY // S, 2))


def check(name, e, sse, tol=5e-3):
    s2 = (e ** 2).sum(2)
    rel = np.abs(s2 - sse).sum() / sse.sum()
    assert rel < tol, f'rebuild check failed for {name}: rel. diff {rel:.2e}'
    return rel


def load_cell(tag, ds, w):
    root = os.path.join(EVAL, tag, f'{ds}_w{w}')
    c = np.load(os.path.join(CACHE, tag, f'{ds}_w{w}.npz'), allow_pickle=True)
    E = c['E'].astype(np.float64)
    N, _, M = E.shape
    Et = E[:, NV * DAY:].reshape(N, NT, DAY, M)
    vf = np.load(os.path.join(root, 'vfree.npz'))
    out, rel = {}, {}

    def put(name, sse_d, sae_d, e=None, V=None):
        out[name] = dict(test=sse_d[:, JT].astype(float), test_ae=sae_d[:, JT].astype(float),
                         all=sse_d.astype(float), e=e, V=V)
        if e is not None:
            rel[name] = check(f'{tag} {ds} w{w} {name}', e, out[name]['test'])
    names = [str(x) for x in c['names']]
    for m in range(M):
        put(f'single:{names[m]}', vf[f'single{m}|sse_d'], vf[f'single{m}|sae_d'], Et[..., m])
    put('EW', vf['ew|sse_d'], vf['ew|sae_d'], Et.mean(3))
    put('Qin-static', vf['qin_static|sse_d'], vf['qin_static|sae_d'], np.einsum('ntkm,nm->ntk', Et, vf['qin_static|W']))
    for meth in ('MLPoly', 'BOA'):
        e, _ = run_online_confirm(E, S, meth)
        put(f'{meth}-slot', vf[f'{meth.lower()}_slot|sse_d'], vf[f'{meth.lower()}_slot|sae_d'], e[:, NV:])
    for V in VS:
        for key, nm in FIXED.items():
            fam, rule = key.split('|')
            f = np.load(os.path.join(root, f'V{V}', f'fam_{fam}.npz'))
            put(f'{nm}@V{V}', f[f'{rule}|sse_d'], f[f'{rule}|sae_d'], rebuild_weights(Et, f[f'{rule}|W_test']), V)
            if nm == 'two-way global':
                out[f'{nm}@V{V}']['ab'] = str(f['grid'][f[f'{rule}|choice'][0, 0]])
    for base in ('two-way global', 'shrink->diag'):
        opts = [f'{base}@V{V}' for V in VS]
        D = np.stack([out[o]['all'][:, JT.start - LB:] for o in opts])
        A = np.stack([out[o]['test_ae'] for o in opts])
        Ee = np.stack([out[o]['e'] for o in opts])
        pick = np.stack([np.argmin(D[:, :, i:i + LB].sum(2), 0) for i in range(NT)], 1)       # (N, NT)
        n_i, t_i = np.arange(N)[:, None], np.arange(NT)[None]
        out[f'AdaptV {base}'] = dict(test=D[pick, n_i, LB + t_i], test_ae=A[pick, n_i, t_i], e=Ee[pick, n_i, t_i],
                                     choice=pick, V=None)
        rel[f'AdaptV {base}'] = check(f'{tag} AdaptV {base}', out[f'AdaptV {base}']['e'], out[f'AdaptV {base}']['test'])
    meta = dict(tvar=c['tvar'].astype(float), tmad=c['tmad'].astype(float), N=N, names=names)
    return meta, out, rel


nmse = lambda r, m: r['test'].sum(1) / (NT * DAY) / m['tvar']
nmae = lambda r, m: r['test_ae'].sum(1) / (NT * DAY) / m['tmad']
dayc = lambda r, m: (r['test'] / m['tvar'][:, None]).sum(0) / (NT * DAY) / m['N']          # (NT,) daily nMSE parts


def best_single(out, meta, pool=None):
    cand = [k for k in out if k.startswith('single:') and (pool is None or k[7:] in pool)]
    jm = min(cand, key=lambda k: nmse(out[k], meta).mean())
    ja = min(cand, key=lambda k: nmae(out[k], meta).mean())
    return jm, ja


def dm_share(eA, eB):
    st, p = dm_hln(eA.reshape(len(eA), -1), eB.reshape(len(eB), -1), h=DAY, loss='sq')
    rej = bh(p)
    return float((rej & (st < 0)).mean()), float((rej & (st > 0)).mean())


def main():
    os.makedirs(TAB, exist_ok=True)
    rng = np.random.default_rng(20261207)
    rows, checks, store, singles = [], [], {}, []
    for ds, ws in CELLS.items():
        for w in ws:
            idx = block_idx(rng)
            seedres = {}
            for st in SETS:
                for s in (SEEDS if st != 'Ref' else [0]):
                    tag = f'{st}_s{s}'
                    meta, out, rel = load_cell(tag, ds, w)
                    checks += [dict(set=st, seed=s, dataset=ds, window=w, method=k, rel_diff=v) for k, v in rel.items()]
                    jm, ja = best_single(out, meta)
                    bm, ba = nmse(out[jm], meta), nmae(out[ja], meta)
                    for nm in REPORT + [k for k in out if k.startswith('single:')]:
                        r = out[nm]
                        x, y = nmse(r, meta), nmae(r, meta)
                        dmb, dmw = dm_share(r['e'], out[jm]['e']) if nm != jm else (0.0, 0.0)
                        rows.append(dict(dataset=ds, window=w, set=st, seed=s, method=nm, nmse=x.mean(), nmae=y.mean(),
                                         mse_ratio=x.mean() / bm.mean(), mae_ratio=y.mean() / ba.mean(),
                                         hh_improved=(x < bm).mean(), dm_better=dmb, dm_worse=dmw,
                                         best_single=jm[7:], best_single_mae=ja[7:]))
                    seedres[(st, s)] = (meta, out)
            # all 16 candidates + L-head (best single overall; L-head reported as a single model)
            for s in SEEDS:
                a16 = np.load(os.path.join(CACHE, f'all16_{ds}_w{w}_s{s}.npz'), allow_pickle=True)
                Et = a16['E'][:, NV * DAY:].astype(np.float64)
                for j, nm in enumerate(a16['names']):
                    singles.append(dict(dataset=ds, window=w, seed=s, model=str(nm),
                                        nmse=float(((Et[:, :, j] ** 2).mean(1) / a16['tvar']).mean()),
                                        nmae=float((np.abs(Et[:, :, j]).mean(1) / a16['tmad']).mean())))
            # ---- go / no-go comparisons on seed-averaged daily losses (best single chosen per seed first)
            def seedavg(st, name, pool=None):
                parts, es = [], []
                for s in (SEEDS if st != 'Ref' else [0]):
                    meta, out = seedres[(st, s)]
                    k = best_single(out, meta, pool)[0] if name == 'best' else name
                    parts.append(dayc(out[k], meta)); es.append(out[k]['e'] ** 2)
                return np.mean(parts, 0), np.sqrt(np.mean(es, 0))
            comps = {}
            for st in ('A', 'B', 'C'):
                comps[f'{st}: AdaptV vs best single (set)'] = (seedavg(st, PRIMARY), seedavg(st, 'best'))
                comps[f'{st}: AdaptV vs MLPoly-slot'] = (seedavg(st, PRIMARY), seedavg(st, 'MLPoly-slot'))
                comps[f'{st}: AdaptV vs best strong single (nhits G / L-ft)'] = (
                    seedavg(st, PRIMARY), seedavg('A', 'best', ['nhits:Global', 'nhits:L-ft']))
            comps['A: best N-HiTS single (set A) vs Ref AdaptV'] = (seedavg('A', 'best'), seedavg('Ref', PRIMARY))
            for st in ('B', 'C', 'Ref'):
                comps[f'AdaptV {st} vs AdaptV A'] = (seedavg(st, PRIMARY), seedavg('A', PRIMARY))
            comps['AdaptV Ref vs best single (Ref)'] = (seedavg('Ref', PRIMARY), seedavg('Ref', 'best'))
            for lab, ((da, ea), (db, eb)) in comps.items():
                dmb, dmw = dm_share(ea, eb)
                store.setdefault(lab, {})[(ds, w)] = (np.log(da.sum() / db.sum()),
                                                      np.log(da[idx].sum(1) / db[idx].sum(1)), dmb, dmw,
                                                      da.sum(), db.sum())
            print(ds, w, 'done', flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(TAB, 'per_window_seed.csv'), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(TAB, 'rebuild_checks.csv'), index=False)
    sg = pd.DataFrame(singles)
    sg.to_csv(os.path.join(TAB, 'singles_all.csv'), index=False)
    gm = lambda x: float(np.exp(np.log(x).mean()))
    # main tables: per (dataset, set, method, seed) geo-mean over windows, then mean and min-max over seeds
    g1 = per.groupby(['dataset', 'set', 'method', 'seed']).agg(
        mse_ratio=('mse_ratio', gm), mae_ratio=('mae_ratio', gm), hh_improved=('hh_improved', 'mean'),
        dm_better=('dm_better', 'mean'), dm_worse=('dm_worse', 'mean'), nmse=('nmse', 'mean')).reset_index()
    main = g1.groupby(['dataset', 'set', 'method']).agg(
        mse_ratio=('mse_ratio', 'mean'), mse_lo=('mse_ratio', 'min'), mse_hi=('mse_ratio', 'max'),
        mae_ratio=('mae_ratio', 'mean'), hh_improved=('hh_improved', 'mean'), dm_better=('dm_better', 'mean'),
        dm_worse=('dm_worse', 'mean'), nmse=('nmse', 'mean')).reset_index()
    main.to_csv(os.path.join(TAB, 'main.csv'), index=False)
    sgm = sg.groupby(['dataset', 'model', 'seed']).agg(nmse=('nmse', gm), nmae=('nmae', gm)).reset_index()
    sgm = sgm.groupby(['dataset', 'model']).agg(nmse=('nmse', 'mean'), nmse_min=('nmse', 'min'),
                                                nmse_max=('nmse', 'max'), nmae=('nmae', 'mean')).reset_index()
    sgm.to_csv(os.path.join(TAB, 'singles_summary.csv'), index=False)
    # pooled comparisons
    pooled = []
    for lab, dct in store.items():
        for ds, ws in CELLS.items():
            v = [dct[(ds, w)] for w in ws]
            pt = np.mean([x[0] for x in v]); bt = np.mean([x[1] for x in v], 0)
            pooled.append(dict(dataset=ds, comparison=lab, ratio=float(np.exp(pt)),
                               lo=float(np.exp(np.quantile(bt, 0.025))), hi=float(np.exp(np.quantile(bt, 0.975))),
                               dm_better=float(np.mean([x[2] for x in v])), dm_worse=float(np.mean([x[3] for x in v])),
                               nmse_A=float(np.exp(np.mean(np.log([x[4] for x in v])))),
                               nmse_B=float(np.exp(np.mean(np.log([x[5] for x in v]))))))
    pdf = pd.DataFrame(pooled)
    pdf.to_csv(os.path.join(TAB, 'comparisons_pooled.csv'), index=False)
    # ---- go / no-go (00_PLAN §6)
    ver = {}
    for ds in CELLS:
        P = pdf[pdf.dataset == ds].set_index('comparison')
        c1 = P.loc['A: AdaptV vs best single (set)']
        ad = {st: (P.loc[f'AdaptV {st} vs AdaptV A', 'ratio'] if st != 'A' else 1.0) for st in ('A', 'B', 'C')}
        bc = 'B' if ad['B'] <= ad['C'] else 'C'
        c2 = P.loc[f'AdaptV {bc} vs AdaptV A']
        best = min(ad, key=ad.get)
        c3 = P.loc[f'{best}: AdaptV vs MLPoly-slot']
        ver[ds] = dict(
            cond1=dict(ratio=c1.ratio, lo=c1.lo, hi=c1.hi, ok=bool(c1.ratio <= 0.97 and c1.hi < 1)),
            cond2=dict(set=bc, ratio=c2.ratio, lo=c2.lo, hi=c2.hi, ok=bool(c2.ratio <= 0.99)),
            cond3=dict(best_set=best, ratio=c3.ratio, lo=c3.lo, hi=c3.hi, ok=bool(c3.ratio <= 1.0)))
        ver[ds]['all'] = all(ver[ds][k]['ok'] for k in ('cond1', 'cond2', 'cond3'))
    ver['GO'] = all(ver[ds]['all'] for ds in CELLS)
    json.dump(ver, open(os.path.join(TAB, 'verdict.json'), 'w'), indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(pdf.to_string(index=False))
    print(json.dumps(ver, indent=1))


if __name__ == '__main__':
    main()
