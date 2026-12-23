"""LaTeX tables for the supplement (final revision, post hoc analyses). Reads final_revision/results/*.csv.
Writes applied_energy_revision/manuscript/overleaf/tables/supp_fr_*.tex
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(HERE, 'final_revision', 'results')
TAB = os.path.join(HERE, 'applied_energy_revision', 'manuscript', 'overleaf', 'tables')
DS = ['london', 'ausgrid', 'ssen']
DSN = {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN'}
BBN = {'F01': 'Global Ridge', 'F03': 'Global LightGBM', 'F05': 'Local LightGBM', 'F06': 'N-HiTS', 'F09': 'PatchTST',
       'F07a': 'Chronos-2 (point)', 'F08': 'TimesFM-2.5 (point)', 'C2N': 'Chronos-2 (native)',
       'TFN': 'TimesFM-2.5 (native)'}
P = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']


def wrap(label, caption, cols, head, body, small=r'\scriptsize'):
    return (f"\\begin{{table}}[!htbp]\n\\centering{small}\n\\caption{{{caption}}}\n\\label{{{label}}}\n"
            f"\\setlength{{\\tabcolsep}}{{3pt}}\n\\resizebox{{\\linewidth}}{{!}}{{%\n\\begin{{tabular}}{{{cols}}}\n"
            f"\\toprule\n{head}\\\\\n\\midrule\n" + '\n'.join(body) + "\n\\bottomrule\n\\end{tabular}}\n\\end{table}\n")


def f(x, d=2):
    return '--' if pd.isna(x) else f'{x:.{d}f}'


def indep_state():
    t = pd.read_csv(os.path.join(RES, 'state_tail_0.9.csv'))
    body = []
    for bb in ['F03', 'F07a', 'F08', 'C2N']:
        for m, lab in (('M01', 'Global-CP'), ('M03', 'Global-CP + L2'), ('M12', 'DLAC')):
            r = [BBN[bb], lab]
            for ds in DS:
                x = t[(t.ds == ds) & (t.bb == bb) & (t.method == m)]
                r += [f(x.sce_ramp.iloc[0], 1), f(x.upmiss_top_level.iloc[0], 1)] if len(x) else ['--', '--']
            body.append(' & '.join(r) + r' \\')
        body.append(r'\addlinespace')
    head = (r' & & \multicolumn{2}{c}{London} & \multicolumn{2}{c}{Ausgrid} & \multicolumn{2}{c}{SSEN} \\'
            r'\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}' '\n'
            r'Backbone & Method & SCE ramp & upper miss & SCE ramp & upper miss & SCE ramp & upper miss')
    cap = (r'States not used by Layer~1, 90\% (post hoc). SCE ramp: worst-decile coverage error (pp) over deciles of the '
           r'forecast change from the previous half-hour. Upper miss: share of outcomes above the upper bound (\%, '
           r'nominal 5\%) in the top decile of the forecast level.')
    return wrap('tab:s-indep', cap, 'llrrrrrr', head, body[:-1])


def cqr():
    c = pd.read_csv(os.path.join(RES, 'fr_compare_base_L7.csv'))
    body = []
    for lev in (0.9, 0.8):
        for bb in P + ['C2N', 'TFN']:
            r = [f'{int(lev * 100)}\\%', BBN[bb]]
            for ds in DS:
                for a, b in (('M07+B', 'M07'), ('M12', 'M07+B')):
                    x = c[(c.group == ds) & (c.bb == bb) & (c.level == lev) & (c.A == a) & (c.B_ == b)]
                    if len(x):
                        x = x.iloc[0]
                        star = '$^\\ast$' if (x.IS_hi < 1 or x.IS_lo > 1) else ''
                        r += [f'{x.IS_est:.3f}{star}', f(100 * x.sce_est, 1)] if a == 'M12' else [f'{x.IS_est:.3f}']
                    else:
                        r += ['--', '--'] if a == 'M12' else ['--']
            body.append(' & '.join(r) + r' \\')
        body.append(r'\addlinespace')
    head = (r' & & \multicolumn{3}{c}{London} & \multicolumn{3}{c}{Ausgrid} & \multicolumn{3}{c}{SSEN} \\'
            r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}' '\n'
            r'Level & Backbone & $\frac{\text{CQR+L2}}{\text{CQR}}$ & $\frac{\text{DLAC}}{\text{CQR+L2}}$ & $\Delta$SCE '
            r'& $\frac{\text{CQR+L2}}{\text{CQR}}$ & $\frac{\text{DLAC}}{\text{CQR+L2}}$ & $\Delta$SCE '
            r'& $\frac{\text{CQR+L2}}{\text{CQR}}$ & $\frac{\text{DLAC}}{\text{CQR+L2}}$ & $\Delta$SCE')
    cap = (r'CQR with the online layer (post hoc). Interval score ratios; $^\ast$ paired 95\% day-block interval excludes '
           r'one. $\Delta$SCE: DLAC minus CQR~+~L2, worst disagreement-decile error (pp). Track~I CQR uses quantile '
           r'LightGBM; native backbones use their own quantiles.')
    return wrap('tab:s-cqrl2', cap, 'll' + 'r' * 9, head, body[:-1])


def policy(fname='flex_all_cost.csv'):
    full = fname.endswith('_full.csv')        # POST HOC 18 Dec: every pipeline priced under both policies
    c = pd.read_csv(os.path.join(RES, fname))
    B = c[(c.policy == 'B_cost_sensitive') & (c.q == 95)]
    A = c[(c.policy == 'A_fixed') & (c.lev == 0.9) & (c.q == 95) & (c.price == 'util+avail')]
    meths = [('M01', 'GCP'), ('M03', 'GCP+L2'), ('M09', 'GCP+L1'), ('M12', 'DLAC'), ('M07', 'CQR')]
    body = []
    for pi in sorted(B.pi.unique()):
        for bb in ['C2N'] + P:
            r = [f'{int(pi):,}'.replace(',', '{,}'), BBN[bb]]
            for m, _ in meths:
                xa = A[(A.pi == pi) & (A.bb == bb) & (A.method == m)]
                xb = B[(B.pi == pi) & (B.bb == bb) & (B.method == m)]
                r += [f'{xa.cost.iloc[0]:,.0f}'.replace(',', '{,}') if len(xa) else '--',
                      f'{xb.cost.iloc[0]:,.0f}'.replace(',', '{,}') if len(xb) else '--']
            body.append(' & '.join(r) + r' \\')
        body.append(r'\addlinespace')
    head = (r' & & ' + ' & '.join(rf'\multicolumn{{2}}{{c}}{{{l}}}' for _, l in meths) + r' \\'
            + ''.join(rf'\cmidrule(lr){{{3 + 2 * i}-{4 + 2 * i}}}' for i in range(len(meths))) + '\n'
            + r'$\pi$ & Backbone & ' + ' & '.join(['A & B'] * len(meths)))
    cap = (r'Flexibility cost per feeder-year (\pounds), q95 threshold, \pounds424/MWh: fixed-risk policy A (0.95 quantile) '
           r'and cost-sensitive policy B (quantile $1-424/\pi$) (post hoc). ' +
           (r'Native Chronos-2 rows calibrate the native quantile pair at the largest native level not above the '
            r'target; all other priced pipelines: Supplementary Table~S28.' if full else
            r'CQR under policy~B is available only for the quantile-LightGBM track. Native Chronos-2 rows calibrate '
            r'the native quantile pair.'))
    return wrap('tab:s-policy', cap, 'll' + 'r' * 10, head, body[:-1])


def safeguard():
    s = pd.read_csv(os.path.join(RES, 'fr_full_safeguard_summary.csv'))
    e = pd.read_csv(os.path.join(RES, 'fr_full_eligibility.csv'))
    body = []
    for _, r in s.sort_values(['level', 'bb'], ascending=[False, True]).iterrows():
        ee = e[(e.bb == r.bb) & (e.rule == 'sd<0.01')]
        fb = f(ee.IS_ratio_fallback.iloc[0], 3) if (len(ee) and r.level == 0.9) else '--'
        body.append(' & '.join([f'{int(r.level * 100)}\\%', BBN[r.bb], f(r.ratio_M12, 3), f(r.ratio_R3, 3),
                                f(r.ratio_R5, 3), f(r.ratio_R10, 3), f(r.ratio_selected, 3),
                                r.selected.replace('M12', '$\\infty$').replace('+B', '').replace('R', ''), fb,
                                f(100 * r.act_hi_3, 2)]) + r' \\')
    head = (r'Level & Backbone & DLAC & $c=3$ & $c=5$ & $c=10$ & $c$ selected & selected $c$ (w0,1,3,4,5,7) & '
            r'SD rule & clipped (\%)')
    cap = (r'Full London (about 3,960 households per window), retrospective. Interval score ratio to Global-CP~+~L2 of '
           r'DLAC, of DLAC with the scale safeguard at fixed $c$, and with $c$ selected per window on tuning days by '
           r'the selection rule of the main text ($\infty$: no cap). SD rule: households with training SD $<0.01$~kWh '
           r'fall back to Global-CP~+~L2. Clipped: share of test half-hours with the cap active at $c=3$.')
    return wrap('tab:s-safeguard', cap, 'llrrrrrlrr', head, body)


def ensembles():
    c = pd.read_csv(os.path.join(RES, 'fr_compare_base_L7.csv'))
    body = []
    for bb in P + ['C2N', 'TFN']:
        r = [BBN[bb]]
        for ds in DS:
            for a in ('D0+B', 'D2+B', 'D4+B'):
                x = c[(c.group == ds) & (c.bb == bb) & (c.level == 0.9) & (c.A == a) & (c.B_ == 'M12')]
                r.append(f'{x.IS_est.iloc[0]:.3f}' if len(x) else '--')
        body.append(' & '.join(r) + r' \\')
    head = (r' & \multicolumn{3}{c}{London} & \multicolumn{3}{c}{Ausgrid} & \multicolumn{3}{c}{SSEN} \\'
            r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}' '\n'
            r'Backbone & none & 2 & 4 & none & 2 & 4 & none & 2 & 4')
    cap = (r'Reduced disagreement ensembles, 90\% (post hoc): interval score of DLAC with no disagreement, a two-model '
           r'(Global LightGBM, Chronos-2) and a four-model (plus Ridge, TimesFM-2.5) ensemble, relative to the '
           r'seven-model ensemble. Subsets fixed a priori.')
    return wrap('tab:s-ens', cap, 'l' + 'r' * 9, head, body)


def sim():
    s = pd.read_csv(os.path.join(RES, 'sim_results.csv'))
    body = []
    for sc, g in s.groupby('scenario', sort=False):
        for _, r in g.iterrows():
            body.append(' & '.join([sc if r.method == 'Global-CP' else '', r.method, f(r.cov_mean, 1),
                                    f(r.rmsce_mean, 2), f(r.sce_mean, 2), f(r.IS_mean, 2),
                                    f(r.upmiss_high_mean, 1)]) + r' \\')
        body.append(r'\addlinespace')
    head = r'Scenario & Method & Coverage & RMSCE & State error & IS & upper miss, high state'
    cap = (r'Controlled simulation (Section~S9): means over 20 replications, 300 units, 90\%. RMSCE and state error '
           r'in pp; upper miss in \% (nominal 5\%).')
    return wrap('tab:s-sim', cap, 'llrrrrr', head, body[:-1])


def main():
    for name, fn in (('indep', indep_state), ('cqrl2', cqr), ('policy', policy), ('safeguard', safeguard),
                     ('ens', ensembles), ('sim', sim)):
        open(os.path.join(TAB, f'supp_fr_{name}.tex'), 'w').write(fn())
        print('wrote', name)


if __name__ == '__main__':
    main()
