"""Aggregate fr_cell.py outputs (POST HOC). Reuses final_validation/scripts/fv_aggregate.py unchanged (metrics, moving
day-block bootstrap, Holm, decision rule) on final_revision/work/fr/<root>/<cell>/<bb>_<lev>.npz.

Outputs (final_revision/results/):
  fr_metrics_<root>.csv         per (group, bb, level, method): coverage, miss, RMSCE, SCE (d deciles), IS, width, ...
  fr_compare_<root>_L<L>.csv    paired contrasts, block length L in {3, 7, 14}
  fr_cross_<root>.csv           crossing share, IS before and after endpoint sorting, per method
  fr_safeguard_<root>.csv       tuning-day selection of the scale cap c in {none, 3, 5, 10} (original rule) + activation
  fr_units_<root>.csv.gz        per unit-window diagnostics (scale ratio, occupancy, drift, activity) + IS / coverage
                                of M01, M03, M09, M12, R5+B
  python final_revision/scripts/fr_aggregate.py --root base --groups london,ausgrid,ssen
  python final_revision/scripts/fr_aggregate.py --root full --groups london
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(HERE, 'final_validation', 'scripts'))
sys.path.insert(0, HERE)
import fv_aggregate as FA  # noqa: E402
from hcal import metrics as MT  # noqa: E402

OUT = os.path.join(HERE, 'final_revision', 'results')
COMPARE = [('M07+B', 'M07'), ('M12', 'M07+B'), ('M12', 'M07'), ('M07+B', 'M03'), ('M12', 'M03'), ('M12', 'M01'),
           ('M09', 'M01'), ('M03', 'M01'),
           ('R3+B', 'M12'), ('R5+B', 'M12'), ('R10+B', 'M12'), ('R5+B', 'M03'), ('R3', 'M09'), ('R5', 'M09'),
           ('R10', 'M09'),
           ('D0+B', 'M12'), ('D2+B', 'M12'), ('D4+B', 'M12'), ('D2+B', 'M03'), ('D4+B', 'M03'), ('D0+B', 'M03')]
BBS = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'F09', 'C2N', 'TFN']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='base')
    ap.add_argument('--groups', default='london,ausgrid,ssen')
    ap.add_argument('--B', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261210)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    root = os.path.join('final_revision', 'work', 'fr', a.root)

    def load(res, sub, cell, bb, lev):
        if sub != 'fv':
            return None
        f = os.path.join(HERE, root, cell, f'{bb}_{lev}.npz')
        if not os.path.exists(f):
            return None
        z = np.load(f)
        meth = sorted({k.split('|')[0] for k in z.files if '|' in k and k.split('|')[0] not in ('nstrat', 'diag')})
        return z, meth

    FA.load = load
    FA.COMPARE = COMPARE
    groups = a.groups.split(',')
    if a.root == 'full':
        FA.GROUPS = dict(FA.GROUPS, london=[f'london_w{w}' for w in (0, 1, 3, 4, 5, 7)])
    Mrows, Crows = [], {L: [] for L in (3, 7, 14)}
    xrows, srows, urows = [], [], []
    for g in groups:
        for bb in BBS:
            for lev in (0.9, 0.8):
                for L in (3, 7, 14):
                    m, c = FA.run_group(root, g, bb, lev, a.B, L, a.seed)
                    Crows[L] += c
                    if L == 7:
                        Mrows += m
                if not m:
                    continue
                for cell in FA.GROUPS[g]:
                    f = os.path.join(HERE, root, cell, f'{bb}_{lev}.npz')
                    if not os.path.exists(f):
                        continue
                    z = np.load(f)
                    js = json.load(open(f[:-4] + '.json'))
                    meths = sorted({k.split('|')[0] for k in z.files if k.endswith('|ncross')})
                    for mth in meths:
                        n = z[f'{mth}|mlo'].size * 48
                        xrows.append(dict(group=g, cell=cell, bb=bb, level=lev, method=mth,
                                          cross_share=float(z[f'{mth}|ncross'].sum()) / n,
                                          IS=float(z[f'{mth}|wk'].astype(float).sum()) / n,
                                          IS_sorted=float(z[f'{mth}|wk_sorted'].astype(float).sum()) / n,
                                          cov=1 - float((z[f'{mth}|mlo'].astype(float) + z[f'{mth}|mhi']).sum()) / n,
                                          cov_sorted=float(z[f'{mth}|cov_sorted'].astype(float).sum()) / n))
                    # safeguard selection on tuning days (original rule: lowest tuning IS with coverage within 1 pp)
                    tune = js.get('tune', {})
                    cand = {k: v for k, v in tune.items() if k in ('M12', 'R3+B', 'R5+B', 'R10+B')}
                    if cand:
                        ok = {k: v for k, v in cand.items() if abs(v[1] - lev) <= 0.01}
                        sel = min(ok, key=lambda k: ok[k][0]) if ok else min(cand, key=lambda k: abs(cand[k][1] - lev))
                        act = js.get('safeguard_activation', {})
                        srows.append(dict(group=g, cell=cell, bb=bb, level=lev, selected=sel, any_ok=bool(ok),
                                          **{f'tuneIS_{k}': v[0] for k, v in cand.items()},
                                          **{f'act_hi_{c}': act.get(str(c), act.get(c, {})).get('hi') for c in (3, 5, 10)},
                                          **{f'act_unit_{c}': act.get(str(c), act.get(c, {})).get('unit_any')
                                             for c in (3, 5, 10)},
                                          **{f'testIS_{k}': float(z[f'{k}|wk'].astype(float).sum()) / (z[f'{k}|mlo'].size * 48)
                                             for k in ('M03', 'M12', 'R3+B', 'R5+B', 'R10+B') if f'{k}|wk' in z.files},
                                          **{f'testcov_{k}': 1 - float((z[f'{k}|mlo'].astype(float) + z[f'{k}|mhi']).sum())
                                             / (z[f'{k}|mlo'].size * 48)
                                             for k in ('M03', 'M12', 'R3+B', 'R5+B', 'R10+B') if f'{k}|wk' in z.files},
                                          N=int(z['M12|mlo'].shape[1]),
                                          scale_coef=json.dumps(js.get('scale_fit_coef')),
                                          eta=json.dumps(js.get('eta_sel')), seconds=js.get('seconds_total'),
                                          time=json.dumps(js.get('time')), rss=js.get('peak_rss_gb')))
                    if lev == 0.9:
                        d = {k.split('|', 1)[1]: z[k] for k in z.files if k.startswith('diag|')}
                        ids = z['ids']
                        row = pd.DataFrame(d)
                        row.insert(0, 'id', ids); row.insert(0, 'cell', cell); row.insert(0, 'bb', bb)
                        row.insert(0, 'group', g)
                        for mth in ('M01', 'M03', 'M09', 'M12', 'R3+B', 'R5+B', 'R10+B', 'M07', 'M07+B', 'D0+B', 'D2+B', 'D4+B'):
                            if f'{mth}|wk' in z.files:
                                row[f'IS_{mth}'] = z[f'{mth}|wk'].astype(float).sum(0) / (28 * 48)
                                row[f'cov_{mth}'] = 1 - (z[f'{mth}|mlo'].astype(float) +
                                                         z[f'{mth}|mhi']).sum(0) / (28 * 48)
                        urows.append(row)
                print(g, bb, lev, flush=True)
    pd.DataFrame(Mrows).to_csv(os.path.join(OUT, f'fr_metrics_{a.root}.csv'), index=False)
    for L, c in Crows.items():
        FA.decide(pd.DataFrame(c)).to_csv(os.path.join(OUT, f'fr_compare_{a.root}_L{L}.csv'), index=False)
    pd.DataFrame(xrows).to_csv(os.path.join(OUT, f'fr_cross_{a.root}.csv'), index=False)
    pd.DataFrame(srows).to_csv(os.path.join(OUT, f'fr_safeguard_{a.root}.csv'), index=False)
    if urows:
        pd.concat(urows).to_csv(os.path.join(OUT, f'fr_units_{a.root}.csv.gz'), index=False)
    print('done')


if __name__ == '__main__':
    main()
