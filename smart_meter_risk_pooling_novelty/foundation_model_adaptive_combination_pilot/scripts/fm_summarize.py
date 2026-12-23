"""Point-forecast evaluation of the FM pilot (EXPERIMENTAL_DESIGN.md §6-7). Reads the rpool outputs of every pool
(results/eval_pools/<pool>/<ds>_w<k>/) and the caches; rebuilds half-hourly combined test errors exactly as
scripts/nhits_summarize.py (singles / EW / Qin-static from the cache, MLPoly / BOA rerun (parameter-free), rolling
families from the stored test weights; every rebuild checked against rpool's daily SSE).
AdaptV = per household and test day, the V with the smallest SSE over the previous 7 days (prequential combination
forecasts; as summarize_confirm.py / nhits_summarize.py).

  python scripts/fm_summarize.py          (run from the pilot dir, rpool env)
-> results/tables/{methods_by_window.csv, methods_dataset.csv, comparisons.csv, singles.csv, slot_nmse.csv,
   household_nmse.csv.gz, transfer_check.csv, rebuild_checks.csv}, results/diag_raw/<pool>_<ds>_w<k>.npz
"""
import json, os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NOV = os.path.dirname(HERE)
sys.path.insert(0, NOV)
sys.path.insert(0, os.path.join(NOV, 'scripts'))
import numpy as np
import pandas as pd
from summarize import block_idx, NV, NT, TUNE0, DAY        # B_BOOT = 2000, BLOCK = 7
from rpool.online import run_online_confirm
from rpool.core import simplex_qp
import itertools, rpool.core as core
for _m in (7, 8, 9):
    core._SUPS[_m] = [list(c) for r in range(1, _m + 1) for c in itertools.combinations(range(_m), r)]

S, LB = 8, 7
JT = slice(NV - TUNE0, NV + NT - TUNE0)
VS = [3, 7, 14, 28]
CELLS = {'london': [2, 6], 'ausgrid': [3, 6]}
# env overrides (post-hoc pools / full-panel secondary run write to their own dirs; defaults = primary pilot)
EVAL = os.path.join(HERE, os.environ.get('FM_EVAL', 'results/eval_pools'))
CACHE = os.path.join(HERE, 'results/cache_pools')
TAB = os.path.join(HERE, os.environ.get('FM_TAB', 'results/tables'))
DIAG = os.path.join(HERE, os.environ.get('FM_DIAG', 'results/diag_raw'))
STRIP = os.environ.get('FM_STRIP', '')                     # e.g. 'FULL': P6FULL is reported as P6
FIXED = {'sap|fixed': 'SAP', 'slot_sap|fixed': 'Slot-SAP', 'shr_diag|glob': 'shrink->diag',
         'tw__global__cur|glob': 'two-way global'}
PRIMARY = 'AdaptV'
C2, TF = 'fm:Chronos-2', 'fm:TimesFM-2.5'


def rebuild_weights(Et, W):
    return np.einsum('ntkm,ntkm->ntk', Et, np.repeat(W.astype(np.float64), DAY // S, 2))


def check(e, sse, tol=5e-3):
    rel = np.abs((e ** 2).sum(2) - sse).sum() / sse.sum()
    assert rel < tol, f'rebuild check failed: rel. diff {rel:.2e}'
    return float(rel)


def adapt(out, base, N):
    opts = [f'{base}@V{V}' for V in VS]
    D = np.stack([out[o]['all'][:, JT.start - LB:] for o in opts])
    A = np.stack([out[o]['test_ae'] for o in opts])
    Ee = np.stack([out[o]['e'] for o in opts])
    pick = np.stack([np.argmin(D[:, :, i:i + LB].sum(2), 0) for i in range(NT)], 1)       # (N, NT)
    n_i, t_i = np.arange(N)[:, None], np.arange(NT)[None]
    return dict(test=D[pick, n_i, LB + t_i], test_ae=A[pick, n_i, t_i], e=Ee[pick, n_i, t_i], choice=pick)


def load_cell(pool, ds, w, store_w=False):
    root = os.path.join(EVAL, pool, f'{ds}_w{w}')
    c = np.load(os.path.join(CACHE, pool, f'{ds}_w{w}.npz'), allow_pickle=True)
    E = c['E'].astype(np.float64)
    N, _, M = E.shape
    Et = E[:, NV * DAY:].reshape(N, NT, DAY, M)
    vf = np.load(os.path.join(root, 'vfree.npz'))
    out, rel, extra = {}, {}, {}
    names = [str(x) for x in c['names']]

    def put(name, sse_d, sae_d, e):
        out[name] = dict(test=sse_d[:, JT].astype(float), test_ae=sae_d[:, JT].astype(float), all=sse_d.astype(float), e=e)
        rel[name] = check(e, out[name]['test'])
    for m in range(M):
        put(f'single:{names[m]}', vf[f'single{m}|sse_d'], vf[f'single{m}|sae_d'], Et[..., m])
    if M == 1:
        return names, c, out, rel, extra
    put('EW', vf['ew|sse_d'], vf['ew|sae_d'], Et.mean(3))
    put('Qin-static', vf['qin_static|sse_d'], vf['qin_static|sae_d'], np.einsum('ntkm,nm->ntk', Et, vf['qin_static|W']))
    for meth in ('MLPoly', 'BOA'):
        for tag, SS in (('hh', 1), ('slot', S)):
            e, _ = run_online_confirm(E, SS, meth)
            put(f'{meth}-{tag}', vf[f'{meth.lower()}_{tag}|sse_d'], vf[f'{meth.lower()}_{tag}|sae_d'], e[:, NV:])
    Wv, L_all = {}, {}
    for V in VS:
        for key, nm in FIXED.items():
            fam, rule = key.split('|')
            f = np.load(os.path.join(root, f'V{V}', f'fam_{fam}.npz'))
            W = f[f'{rule}|W_test']
            put(f'{nm}@V{V}', f[f'{rule}|sse_d'], f[f'{rule}|sae_d'], rebuild_weights(Et, W))
            if nm == 'two-way global':
                extra[f'ab@V{V}'] = str(f['grid'][f[f'{rule}|choice'][0, 0]])
                extra[f'abidx@V{V}'] = int(f[f'{rule}|choice'][0, 0])
                extra['grid'] = [str(g) for g in f['grid']]
                Wv[V] = W.astype(np.float32)
                L_all[V] = f['L_all']
            if nm == 'Slot-SAP':
                Wv[('u', V)] = W.astype(np.float32)
    for base, lab in (('two-way global', 'AdaptV'), ('Slot-SAP', 'AdaptV-unreg (Slot-SAP)'),
                      ('shrink->diag', 'AdaptV shrink->diag')):
        out[lab] = adapt(out, base, N)
        out[lab]['all'] = None
        rel[lab] = check(out[lab]['e'], out[lab]['test'])
    pick = out['AdaptV']['choice']
    n_i, t_i = np.arange(N)[:, None], np.arange(NT)[None]
    extra['W_adapt'] = np.stack([Wv[V] for V in VS])[pick, n_i, t_i]               # (N, NT, S, M)
    extra['W_adapt_unreg'] = np.stack([Wv[('u', V)] for V in VS])[out['AdaptV-unreg (Slot-SAP)']['choice'], n_i, t_i]
    extra['V_choice'] = np.array(VS)[pick]
    extra['L_all'] = L_all
    return names, c, out, rel, extra


nmse_hh = lambda r, c: r['test'].sum(1) / (NT * DAY) / c['tvar']
nmae_hh = lambda r, c: r['test_ae'].sum(1) / (NT * DAY) / c['tmad']
dayc = lambda r, c: (r['test'] / c['tvar'][:, None]).sum(0) / (NT * DAY) / len(c['tvar'])


def transfer(extra_tgt, extra_src, N):
    """AdaptV on the target pool with the SOURCE pool's validation-selected (a, b) per V (from the per-theta losses)."""
    D = []
    for V in VS:
        L = extra_tgt['L_all'][V][extra_src[f'abidx@V{V}']]          # (N, nJ, S)
        D.append(L.sum(2)[:, JT.start - LB:])
    D = np.stack(D)
    pick = np.stack([np.argmin(D[:, :, i:i + LB].sum(2), 0) for i in range(NT)], 1)
    return D[pick, np.arange(N)[:, None], LB + np.arange(NT)[None]]


def main():
    os.makedirs(TAB, exist_ok=True); os.makedirs(DIAG, exist_ok=True)
    pools = sorted(p for p in os.listdir(EVAL) if os.path.isdir(os.path.join(EVAL, p)))
    print('EVAL', EVAL, 'TAB', TAB, 'pools', pools, flush=True)
    rng = np.random.default_rng(20261209)
    rows, hh_rows, slot_rows, checks, trows = [], [], [], [], []
    daily, hhn = {}, {}
    for ds, ws in CELLS.items():
        for w in ws:
            idx = block_idx(rng)                                           # (2000, 28) shared by all comparisons
            daily[(ds, w, 'idx')] = idx
            cells = {}
            for pool in pools:
                if not os.path.exists(os.path.join(EVAL, pool, f'{ds}_w{w}', 'vfree.npz')):
                    print('missing', pool, ds, w); continue
                names, c, out, rel, extra = load_cell(pool, ds, w)
                if STRIP and pool.endswith(STRIP):
                    pool = pool[:-len(STRIP)]
                cells[pool] = (names, c, out, extra)
                checks += [dict(pool=pool, dataset=ds, window=w, method=k, rel_diff=v) for k, v in rel.items()]
                sd = c['sd_load'].astype(float) + 1e-6
                singles = [k for k in out if k.startswith('single:')]
                best = min(singles, key=lambda k: nmse_hh(out[k], c).mean())
                for nm, r in out.items():
                    x, y = nmse_hh(r, c), nmae_hh(r, c)
                    ek = r['e'] * sd[:, None, None]
                    rows.append(dict(dataset=ds, window=w, pool=pool, method=nm, M=len(names), N=len(x),
                                     nmse=x.mean(), nmae=y.mean(), mse_std=float((r['e'] ** 2).mean()),
                                     mae_std=float(np.abs(r['e']).mean()), mse_kwh=float((ek ** 2).mean()),
                                     mae_kwh=float(np.abs(ek).mean()), best_single_hindsight=best[7:],
                                     ratio_vs_best_single=x.mean() / nmse_hh(out[best], c).mean()))
                    daily[(ds, w, pool, nm)] = dayc(r, c)
                    hhn[(ds, w, pool, nm)] = x
                    hh_rows.append(pd.DataFrame(dict(dataset=ds, window=w, pool=pool, method=nm,
                                                     id=[str(i) for i in c['ids']], nmse=x, nmae=y)))
                    sl = (r['e'].reshape(len(x), NT, S, DAY // S) ** 2).mean((1, 3)) / c['tvar'][:, None]
                    for s in range(S):
                        slot_rows.append(dict(dataset=ds, window=w, pool=pool, method=nm, slot=s, nmse=sl[:, s].mean()))
                if len(names) > 1:
                    # ex-post optimal convex weights on the test errors (UNATTAINABLE diagnostic)
                    Et = c['E'][:, NV * DAY:].astype(np.float64)
                    Q = np.einsum('ntk,ntl->nkl', Et, Et) / Et.shape[1]
                    Wo = simplex_qp(Q)
                    Er = Et.reshape(len(Et), NT, S, DAY // S, -1)
                    Qs = np.einsum('ndsrk,ndsrl->nskl', Er, Er) / (NT * DAY // S)
                    Wos = simplex_qp(Qs)
                    eo = np.einsum('ntk,nk->nt', Et, Wo)
                    eos = np.einsum('ndsrk,nsk->ndsr', Er, Wos).reshape(len(Et), -1)
                    for lab, e in (('ORACLE ex-post convex (hh)', eo), ('ORACLE ex-post convex (hh x slot)', eos)):
                        x = (e ** 2).mean(1) / c['tvar']
                        rows.append(dict(dataset=ds, window=w, pool=pool, method=lab, M=len(names), N=len(x),
                                         nmse=x.mean(), nmae=np.nan, mse_std=float((e ** 2).mean()),
                                         mae_std=float(np.abs(e).mean())))
                        hhn[(ds, w, pool, lab)] = x
                    np.savez_compressed(os.path.join(DIAG, f'{pool}_{ds}_w{w}.npz'), names=np.array(names),
                                        ids=c['ids'], W_adapt=extra['W_adapt'].astype(np.float16),
                                        W_adapt_unreg=extra['W_adapt_unreg'].astype(np.float16),
                                        V_choice=extra['V_choice'].astype(np.int8), W_oracle=Wo, W_oracle_slot=Wos,
                                        ab=json.dumps({k: v for k, v in extra.items() if k.startswith('ab@')}),
                                        e_adapt=out['AdaptV']['e'].astype(np.float32), tvar=c['tvar'])
            # hyper-parameter transfer: P0's (a, b) on the FM pools
            if 'P0' in cells:
                for tgt in ('P4', 'P5', 'P6', 'P8', 'P3'):
                    if tgt not in cells:
                        continue
                    c = cells[tgt][1]
                    t = transfer(cells[tgt][3], cells['P0'][3], len(c['tvar']))
                    own = cells[tgt][2]['AdaptV']['test']
                    tr = dict(test=t)
                    trows.append(dict(dataset=ds, window=w, pool=tgt,
                                      own_ab={V: cells[tgt][3][f'ab@V{V}'] for V in VS},
                                      p0_ab={V: cells['P0'][3][f'ab@V{V}'] for V in VS},
                                      nmse_own=(own.sum(1) / (NT * DAY) / c['tvar']).mean(),
                                      nmse_p0_hyper=(t.sum(1) / (NT * DAY) / c['tvar']).mean()))
                    daily[(ds, w, tgt, 'AdaptV [P0 (a,b)]')] = dayc(tr, c)
            print(ds, w, 'done', flush=True)
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(TAB, 'methods_by_window.csv'), index=False)
    gm = lambda x: float(np.exp(np.log(x).mean()))
    agg = per.groupby(['dataset', 'pool', 'method']).agg(M=('M', 'first'), nmse=('nmse', gm), nmae=('nmae', gm),
                                                        mse_kwh=('mse_kwh', 'mean'), mae_kwh=('mae_kwh', 'mean'),
                                                        ratio_vs_best_single=('ratio_vs_best_single', gm)).reset_index()
    agg.to_csv(os.path.join(TAB, 'methods_dataset.csv'), index=False)
    pd.concat(hh_rows).to_csv(os.path.join(TAB, 'household_nmse.csv.gz'), index=False)
    pd.DataFrame(slot_rows).to_csv(os.path.join(TAB, 'slot_nmse.csv'), index=False)
    pd.DataFrame(checks).to_csv(os.path.join(TAB, 'rebuild_checks.csv'), index=False)
    pd.DataFrame(trows).to_csv(os.path.join(TAB, 'transfer_check.csv'), index=False)
    # ---------------- paired comparisons with moving-block bootstrap CIs (ratio of nMSE; geo-mean over windows)
    comps = []
    P0s = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local']
    for fm in (C2, TF):
        for ref in P0s:
            comps.append((f'A/B {fm} vs {ref}', ('P6', f'single:{fm}'), ('P6', f'single:{ref}')))
        for ref in ('nhits:Global#s0', 'nhits:L-ft#s0'):
            comps.append((f'A/B {fm} vs {ref}', ('P8', f'single:{fm}'), ('P8', f'single:{ref}')))
        comps.append((f'A/B {fm} vs AdaptV(P0)', ('P6', f'single:{fm}'), ('P0', 'AdaptV')))
    comps.append(('Chronos-2 vs TimesFM-2.5', ('P6', f'single:{C2}'), ('P6', f'single:{TF}')))
    for p, lab in (('P4', 'C'), ('P5', 'D'), ('P6', 'E'), ('P3', 'P3')):
        comps.append((f'{lab} AdaptV({p}) vs AdaptV(P0)', (p, 'AdaptV'), ('P0', 'AdaptV')))
    for m in ('EW', 'Qin-static', 'BOA-hh', 'BOA-slot', 'MLPoly-hh', 'MLPoly-slot', 'two-way global@V7',
              'two-way global@V14', 'Slot-SAP@V7', 'Slot-SAP@V14', 'AdaptV-unreg (Slot-SAP)', 'AdaptV shrink->diag'):
        for p in ('P0', 'P6', 'P8'):
            comps.append((f'F AdaptV({p}) vs {m}({p})', (p, 'AdaptV'), (p, m)))
    comps.append(('G AdaptV(P8) vs AdaptV(P7)', ('P8', 'AdaptV'), ('P7', 'AdaptV')))
    comps.append(('AdaptV(P7) vs AdaptV(P0)', ('P7', 'AdaptV'), ('P0', 'AdaptV')))
    comps.append(('AdaptV(P8) vs AdaptV(P0)', ('P8', 'AdaptV'), ('P0', 'AdaptV')))
    comps.append(('noT: AdaptV(P6noT) vs AdaptV(P0noT)', ('P6noT', 'AdaptV'), ('P0noT', 'AdaptV')))
    comps.append(('noT: AdaptV(P0noT) vs AdaptV(P0) [cost of dropping oracle temperature]', ('P0noT', 'AdaptV'), ('P0', 'AdaptV')))
    comps.append(('noT: AdaptV(P6noT) vs AdaptV(P0) [oracle-T P0]', ('P6noT', 'AdaptV'), ('P0', 'AdaptV')))
    for p in ('P4', 'P5', 'P6', 'P8'):
        comps.append((f'transfer: AdaptV({p}) own (a,b) vs P0 (a,b)', (p, 'AdaptV'), (p, 'AdaptV [P0 (a,b)]')))
    QA = 'single:fm:Chronos-2 (quantile-average proxy)'          # post-hoc pools (skipped when absent)
    for p in ('P4q', 'P6q'):
        comps.append((f'PH AdaptV({p}) vs AdaptV(P0)', (p, 'AdaptV'), ('P0', 'AdaptV')))
        comps.append((f'PH AdaptV({p}) vs AdaptV(P6)', (p, 'AdaptV'), ('P6', 'AdaptV')))
        comps.append((f'PH AdaptV({p}) vs Chronos-2 q-avg single', (p, 'AdaptV'), (p, QA)))
        for m in ('EW', 'MLPoly-slot', 'BOA-slot', 'two-way global@V14', 'AdaptV-unreg (Slot-SAP)'):
            comps.append((f'PH AdaptV({p}) vs {m}({p})', (p, 'AdaptV'), (p, m)))
    comps.append(('AdaptV(P6) vs EW(P0)', ('P6', 'AdaptV'), ('P0', 'EW')))
    comps.append(('EW(P6) vs EW(P0)', ('P6', 'EW'), ('P0', 'EW')))
    comps.append(('MLPoly-slot(P6) vs MLPoly-slot(P0)', ('P6', 'MLPoly-slot'), ('P0', 'MLPoly-slot')))
    comps.append(('BOA-slot(P6) vs BOA-slot(P0)', ('P6', 'BOA-slot'), ('P0', 'BOA-slot')))
    comps.append(('AdaptV-unreg(P6) vs AdaptV-unreg(P0)', ('P6', 'AdaptV-unreg (Slot-SAP)'), ('P0', 'AdaptV-unreg (Slot-SAP)')))
    # best-single-in-hindsight references (per window)
    res = []
    for lab, (pa, ma), (pb, mb) in comps + [('AdaptV(P6) vs best single of P6 (hindsight ORACLE)', ('P6', 'AdaptV'), ('P6', 'BEST')),
                                             ('AdaptV(P0) vs best single of P0 (hindsight ORACLE)', ('P0', 'AdaptV'), ('P0', 'BEST')),
                                             ('AdaptV(P6) vs best single FM (hindsight)', ('P6', 'AdaptV'), ('P6', 'BESTFM')),
                                             ('AdaptV(P8) vs best single of P8 (hindsight ORACLE)', ('P8', 'AdaptV'), ('P8', 'BEST'))]:
        for ds, ws in CELLS.items():
            lr, lb, wins_h, wins_d, ok = [], [], [], [], True
            for w in ws:
                def get(p, m):
                    if m in ('BEST', 'BESTFM'):
                        cand = [k for (d_, w_, p_, k) in [kk for kk in daily if len(kk) == 4]
                                if d_ == ds and w_ == w and p_ == p and k.startswith('single:')
                                and (m == 'BEST' or k in (f'single:{C2}', f'single:{TF}'))]
                        if not cand:
                            return None, None
                        m = min(cand, key=lambda k: daily[(ds, w, p, k)].sum())
                    return daily.get((ds, w, p, m)), hhn.get((ds, w, p, m))
                da, ha = get(pa, ma); db, hb = get(pb, mb)
                if da is None or db is None:
                    ok = False; break
                idx = daily[(ds, w, 'idx')]
                lr.append(np.log(da.sum() / db.sum())); lb.append(np.log(da[idx].sum(1) / db[idx].sum(1)))
                wins_d.append((da < db).mean())
                if ha is not None and hb is not None:
                    wins_h.append((ha < hb).mean())
            if not ok:
                continue
            bt = np.mean(lb, 0)
            per_w = [float(np.exp(x)) for x in lr]
            res.append(dict(comparison=lab, dataset=ds, ratio=float(np.exp(np.mean(lr))),
                            lo=float(np.exp(np.quantile(bt, 0.025))), hi=float(np.exp(np.quantile(bt, 0.975))),
                            ratio_w_first=per_w[0], ratio_w_second=per_w[1],
                            hh_win_rate=float(np.mean(wins_h)) if wins_h else np.nan, date_win_rate=float(np.mean(wins_d))))
    pd.DataFrame(res).to_csv(os.path.join(TAB, 'comparisons.csv'), index=False)
    print(pd.DataFrame(res).to_string())


if __name__ == '__main__':
    main()
