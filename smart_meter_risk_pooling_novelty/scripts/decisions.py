"""Pre-registered pilot decisions A-E (docs/02 §9) -> results/tables/pilot_decisions.csv, decision_A_choices.csv.

  python scripts/decisions.py

Decision A: the comparator is the conventional regulariser (M4a, M4b, M5a-d, M6r, M7) with the smallest
*tuning* loss (origins 14-27) in each window and V; test days are never used for this choice.
Geo-mean ratio over the non-diagnostic windows of a dataset; moving-block bootstrap over test dates
(drawn independently per window), as in summarize.py.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import yaml
from summarize import load_window, block_idx, day_agg, NT, DAY, TUNE0, B_BOOT

THR = 0.995                          # >= 0.5 % improvement
CONV = ['ridge_ew:glob', 'ridge_pool:glob', 'shr_I:glob', 'shr_diag:glob', 'lw_cov:fixed', 'lw_Q:fixed',
        'fgc_global:glob', 'fgc_cluster:glob']
CONV_VFREE = ['M7 EWA-hh', 'M7 EWA-slot']


def tune_loss(r, meta):
    return float((r['all'][:, :TUNE0] / meta['tvar'][:, None]).sum() / meta['N'])


def main():
    cfg = yaml.safe_load(open('configs/pilot.yaml'))
    scopes = {'london': [('london', w) for w in cfg['datasets']['london']['windows']],
              'ausgrid': [('ausgrid', 3), ('ausgrid', 6)], 'ausgrid_w7 (diagnostic)': [('ausgrid', 7)]}
    rng = np.random.default_rng(777)
    Vs = cfg['V_grid']
    # comparisons: (decision, label, A, [B, ...]) ; several B = must beat all of them
    def comps(V):
        v = f'@V{V}'
        return [
            ('A', 'two-way global vs best conventional (tuning-chosen)', f'tw|global|cur:glob{v}', ['CONV']),
            ('A', 'M12-U two-way cluster vs best conventional (tuning-chosen)', f'tw|cluster|cur:glob{v}', ['CONV']),
            ('A-sens', 'two-way global vs best conventional excl. EWA (tuning-chosen)', f'tw|global|cur:glob{v}', ['CONVnoEWA']),
            ('A-sens', 'M12-U two-way cluster vs best conventional excl. EWA (tuning-chosen)', f'tw|cluster|cur:glob{v}', ['CONVnoEWA']),
            ('A-sens', 'two-way global vs shrink->diag', f'tw|global|cur:glob{v}', [f'shr_diag:glob{v}']),
            ('A-sens', 'two-way global vs LW Q', f'tw|global|cur:glob{v}', [f'lw_Q:fixed{v}']),
            ('A-sens', 'two-way global vs LW cov', f'tw|global|cur:glob{v}', [f'lw_cov:fixed{v}']),
            ('A-sens', 'two-way global vs FGC global', f'tw|global|cur:glob{v}', [f'fgc_global:glob{v}']),
            ('A-sens', 'two-way global vs ridge->pooled w', f'tw|global|cur:glob{v}', [f'ridge_pool:glob{v}']),
            ('B', 'M14 riskK-primary (b-only, ref)', f'tw|riskK|R3|28|30|ref:b_only{v}',
             [f'tw|global|ref:b_only{v}', f'tw|randK30s0|ref:b_only{v}', f'tw|cluster|ref:b_only{v}']),
            ('B', 'M15 riskS-primary (b-only, ref)', f'tw|riskS|R3|28|1.0|ref:b_only{v}',
             [f'tw|global|ref:b_only{v}', f'tw|randK30s0|ref:b_only{v}', f'tw|cluster|ref:b_only{v}']),
            ('B', 'M16 riskS-primary (two-way, ref)', f'tw|riskS|R3|28|1.0|ref:glob{v}',
             [f'tw|global|ref:glob{v}', f'tw|randpart0|ref:glob{v}', f'tw|cluster|ref:glob{v}']),
            ('C', 'M17 hh_shr (global target)', f'tw|global|cur:hh_shr{v}', [f'tw|global|cur:glob{v}']),
            ('C', 'M17 pure household (global target)', f'tw|global|cur:hh{v}', [f'tw|global|cur:glob{v}']),
            ('C', 'M18 slot (global target)', f'tw|global|cur:slot{v}', [f'tw|global|cur:glob{v}']),
            ('C', 'M19 tree (global target)', f'tw|global|cur:tree{v}', [f'tw|global|cur:glob{v}']),
            ('C', 'M19 tree (cluster target)', f'tw|cluster|cur:tree{v}', [f'tw|cluster|cur:glob{v}']),
            ('C', 'M19 tree (riskS target)', f'tw|riskS|R3|28|1.0|ref:tree{v}', [f'tw|riskS|R3|28|1.0|ref:glob{v}']),
            ('-', 'EWA-slot vs Slot-SAP (fixed duplicate key)', 'M7 EWA-slot', [f'slot_sap:fixed{v}']),
            ('-', 'EWA-hh vs Slot-SAP', 'M7 EWA-hh', [f'slot_sap:fixed{v}']),
        ]
    store, choices = {}, []
    for sc, ws in scopes.items():
        for ds, w in ws:
            meta, M = load_window(cfg, ds, w)
            idx = block_idx(rng)
            for V in Vs:
                cands = [f'{c}@V{V}' for c in CONV if f'{c}@V{V}' in M] + [c for c in CONV_VFREE if c in M]
                tl = {c: tune_loss(M[c], meta) for c in cands}
                best = min(tl, key=tl.get)
                M[f'CONV@V{V}'] = M[best]
                tl2 = {c: x for c, x in tl.items() if c not in CONV_VFREE}
                M[f'CONVnoEWA@V{V}'] = M[min(tl2, key=tl2.get)]
                choices.append(dict(dataset=ds, window=w, V=V, chosen=best, tune_loss=tl[best],
                                    **{f'tl[{c.split("@")[0]}]': x for c, x in tl.items()}))
                for dec, lab, A, Bs in comps(V):
                    Bs = [f'{b}@V{V}' if b in ('CONV', 'CONVnoEWA') else b for b in Bs]
                    if A not in M or any(b not in M for b in Bs):
                        continue
                    da = day_agg(M[A], meta)
                    for b in Bs:
                        db = day_agg(M[b], meta)
                        store.setdefault((sc, V, dec, lab, b.split('@')[0]), []).append(
                            (np.log(da.sum() / db.sum()), np.log(da[idx].sum(1) / db[idx].sum(1))))
            print(sc, ds, w, 'done', flush=True)
    rows = []
    for (sc, V, dec, lab, b), L in store.items():
        if len(L) != len(scopes[sc]):
            continue
        pt = np.mean([x[0] for x in L]); bt = np.mean([x[1] for x in L], 0)
        rows.append(dict(scope=sc, V=V, decision=dec, comparison=lab, vs=b, ratio=np.exp(pt),
                         lo=np.exp(np.quantile(bt, 0.025)), hi=np.exp(np.quantile(bt, 0.975)),
                         relevant=bool(np.exp(pt) <= THR and np.exp(np.quantile(bt, 0.975)) < 1)))
    out = pd.DataFrame(rows).sort_values(['decision', 'comparison', 'vs', 'scope', 'V'])
    out.to_csv('results/tables/pilot_decisions.csv', index=False)
    pd.DataFrame(choices).to_csv('results/tables/decision_A_choices.csv', index=False)
    # verdicts: relevant in both datasets at V = 7 and V = 14 (against every comparator of the row)
    ver = []
    for (dec, lab), g in out[out.decision.isin(['A', 'A-sens', 'B', 'C'])].groupby(['decision', 'comparison']):
        per = {}
        for ds in ['london', 'ausgrid']:
            per[ds] = all(g[(g.scope == ds) & (g.V == V)].relevant.all() and len(g[(g.scope == ds) & (g.V == V)])
                          for V in (7, 14))
        ver.append(dict(decision=dec, comparison=lab, london=per['london'], ausgrid=per['ausgrid'],
                        holds_both=per['london'] and per['ausgrid']))
    vdf = pd.DataFrame(ver)
    vdf.to_csv('results/tables/pilot_decision_verdicts.csv', index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 500)
    print(out.round(4).to_string(index=False))
    print(vdf.to_string(index=False))


if __name__ == '__main__':
    main()
