"""Full-London robustness (RETROSPECTIVE, post hoc; nothing re-tuned on test data).

Inputs (final_revision/results/): fr_units_full.csv.gz, fr_safeguard_full.csv (fr_aggregate.py --root full).
  1. failure attribution: share of the DLAC - (Global-CP + L2) interval-score difference per unit-window (top 5).
  2. eligibility rules, defined on pre-test data only (training SD / mean of the series, share of near-zero readings
     on days 0-27). Two deployments: 'exclude' (ineligible units dropped from both arms, the earlier sensitivity) and
     'fallback' (ineligible units receive Global-CP + L2 inside the DLAC pipeline: the whole population is scored).
  3. scale safeguard sigma_hist * clip(sigma_L1 / sigma_hist, 1/c, c), c in {3, 5, 10}: fixed c, and c selected per
     window-backbone on tuning days by the original rule (lowest tuning IS among arms within +-1 pp of nominal,
     candidates: none (= DLAC), 3, 5, 10).
Outputs: fr_full_attrib.csv, fr_full_eligibility.csv, fr_full_safeguard_summary.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HERE, 'final_revision', 'results')
RULES = {'none': lambda u: np.zeros(len(u), bool),
         'sd<0.005': lambda u: u.sd_load < 0.005,
         'sd<0.01': lambda u: u.sd_load < 0.01,
         'sd<0.02': lambda u: u.sd_load < 0.02,
         'mean<0.01': lambda u: u.mean_load < 0.01,
         'zero>0.5': lambda u: u.zero_frac > 0.5,
         'zero>0.2': lambda u: u.zero_frac > 0.2,
         'sd<0.01|zero>0.5': lambda u: (u.sd_load < 0.01) | (u.zero_frac > 0.5)}


def main(root='full'):
    U = pd.read_csv(os.path.join(RES, f'fr_units_{root}.csv.gz'))
    S = pd.read_csv(os.path.join(RES, f'fr_safeguard_{root}.csv'))
    att, el, sg = [], [], []
    for bb, u in U.groupby('bb'):
        d = u.IS_M12 - u.IS_M03
        tot = d.sum()
        top = u.assign(diff=d, share=d / tot if tot != 0 else np.nan).sort_values('diff', ascending=False).head(5)
        for _, r in top.iterrows():
            att.append(dict(bb=bb, cell=r.cell, id=r.id, diff=r['diff'], share_of_total=r.share, total_diff=tot,
                            sd_load=r.sd_load, mean_load=r.mean_load, zero_frac=r.zero_frac, ratio_max=r.ratio_max,
                            ratio_med=r.ratio_med, n_units=len(u)))
        base = u.IS_M03.sum()
        for name, f in RULES.items():
            bad = np.asarray(f(u))
            ex = u.IS_M12[~bad].sum() / u.IS_M03[~bad].sum()
            fb = (u.IS_M12[~bad].sum() + u.IS_M03[bad].sum()) / base
            row = dict(bb=bb, rule=name, n_flag=int(bad.sum()), share_flag=bad.mean(), IS_ratio_exclude=ex,
                       IS_ratio_fallback=fb)
            for arm in ('R3+B', 'R5+B', 'R10+B'):
                if f'IS_{arm}' in u:
                    row[f'IS_ratio_fallback_{arm}'] = (u[f'IS_{arm}'][~bad].sum() + u.IS_M03[bad].sum()) / base
            # individual calibration (RMSCE) of the fallback pipeline vs Global-CP + L2
            cov_fb = np.where(bad, u.cov_M03, u.cov_M12)
            row['rmsce_fallback'] = float(np.sqrt(np.mean((cov_fb - 0.9) ** 2)))
            row['rmsce_M03'] = float(np.sqrt(np.mean((u.cov_M03 - 0.9) ** 2)))
            row['rmsce_M12'] = float(np.sqrt(np.mean((u.cov_M12 - 0.9) ** 2)))
            el.append(row)
    for (bb, lev), s in S.groupby(['bb', 'level']):
        # cell-level test IS weighted by N (equal unit weight, as the pooled IS)
        w = s.N.values
        agg = lambda k: float((s[k] * w).sum() / w.sum())
        sel_is = float(sum(r[f'testIS_{r.selected}'] * r.N for _, r in s.iterrows()) / w.sum())
        sel_cov = float(sum(r[f'testcov_{r.selected}'] * r.N for _, r in s.iterrows()) / w.sum())
        row = dict(bb=bb, level=lev, n_cells=len(s), selected=' '.join(s.selected), IS_M03=agg('testIS_M03'),
                   IS_M12=agg('testIS_M12'), IS_selected=sel_is, cov_selected=sel_cov,
                   ratio_M12=agg('testIS_M12') / agg('testIS_M03'), ratio_selected=sel_is / agg('testIS_M03'))
        for c in (3, 5, 10):
            row[f'ratio_R{c}'] = agg(f'testIS_R{c}+B') / agg('testIS_M03')
            row[f'act_unit_{c}'] = float(s[f'act_unit_{c}'].mean())
            row[f'act_hi_{c}'] = float(s[f'act_hi_{c}'].mean())
        sg.append(row)
    pd.DataFrame(att).to_csv(os.path.join(RES, f'fr_{root}_attrib.csv'), index=False)
    pd.DataFrame(el).to_csv(os.path.join(RES, f'fr_{root}_eligibility.csv'), index=False)
    pd.DataFrame(sg).to_csv(os.path.join(RES, f'fr_{root}_safeguard_summary.csv'), index=False)
    print(pd.DataFrame(sg).round(4).to_string())
    print(pd.DataFrame(el)[['bb', 'rule', 'n_flag', 'IS_ratio_exclude', 'IS_ratio_fallback', 'rmsce_fallback',
                            'rmsce_M03', 'rmsce_M12']].round(4).to_string())


if __name__ == '__main__':
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else 'full')
