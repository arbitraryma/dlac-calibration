"""Supplementary tables S2-S13 (LaTeX + CSV) from the unified reanalysis and the committed final-validation /
full-London tables (read only). Table S1 (selected hyperparameters) is copied from the first manuscript with names
mapped to the final nomenclature.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import ae_tables as T

ROOT = Path(__file__).resolve().parents[1]
FV = ROOT.parent / 'final_validation' / 'tables'
FLV = ROOT.parent / 'full_london_validation' / 'tables'
V1 = ROOT.parent / 'final_validation' / 'manuscript' / 'overleaf' / 'tables'
RES = ROOT / 'results'
NAME = {'M00': 'Native', 'M01': 'Global-CP', 'M02': 'Individual-CP', 'M03': 'Global-CP + L2', 'M04': 'Native + L2',
        'M09': 'Global-CP + L1', 'M12': 'DLAC', 'M14': 'partial pooling', 'M05': 'ACI', 'M06': 'Conformal PID',
        'M07': 'CQR'}
BBN = T.BB_NAME
ALLBB = T.I_BB + ['F07m', 'AV-P0', 'AV-P2', 'AV-P3', 'AV-P6', 'AV-P7'] + T.II_BB
BBN.update({'AV-P0': 'Combination P0', 'AV-P2': 'Combination P2', 'AV-P3': 'Combination P3',
            'AV-P6': 'Combination P6', 'AV-P7': 'Combination P7'})


def tab(name, label, caption, header, rows, colspec, df, size='scriptsize'):
    tex = (r'\begin{table}[!htbp]' '\n' r'\centering' '\n' rf'\caption{{{caption}}}' '\n' rf'\label{{{label}}}' '\n'
           rf'\{size}' '\n' r'\begin{adjustbox}{max width=\textwidth}' '\n' rf'\begin{{tabular}}{{{colspec}}}' '\n'
           r'\toprule' '\n' + header + r' \\' '\n' r'\midrule' '\n' + '\n'.join(rows) + '\n'
           r'\bottomrule' '\n' r'\end{tabular}' '\n' r'\end{adjustbox}' '\n' r'\end{table}' '\n')
    T.write(name, tex, df)


def s1_selected():
    s = (V1 / 'table_selected_settings.tex').read_text()
    s = s.replace(r'$\eta$ (M12)', r'$\eta$ (DLAC)').replace(r'$\eta$ (M03)', r'$\eta$ (Global-CP + L2)')
    s = s.replace(r'$\kappa$ (M14)', r'$\kappa$ (partial pooling)')
    s = s.replace('Order: $W$ (on M01)', 'Order: $W$ (on Global-CP)')
    (T.TEX / 'supp_selected.tex').write_text(s)


def s2_naming():
    m = pd.read_csv(ROOT / 'METHOD_NAMING_MAPPING.csv')
    rows = [' & '.join([str(r.legacy_id).replace('_', r'\_'), str(r.final_name).replace('&', r'\&'),
                        str(r.kind)]) + r' \\' for r in m.itertuples()]
    tab('supp_naming', 'tab:s-naming', 'Final names and legacy identifiers of the research records.',
        'Legacy ID & Name in this paper & Kind', rows, 'lll', m[['legacy_id', 'final_name', 'kind']])


def s3_main80():
    a, c = T.rd('arms'), T.rd('contrasts')
    rows, out = [], []
    for ds in T.DSS:
        rows.append(r'\multicolumn{10}{l}{\textit{' + T.DS_NAME[ds] + r'}} \\')
        for b in T.I_BB + T.II_BB:
            g = a[(a.ds == ds) & (a.bb == b) & (a.lev == 0.8)].set_index('arm')
            if 'M12' not in g.index:
                continue
            k = c[(c.ds == ds) & (c.bb == b) & (c.lev == 0.8) & (c.arm == 'M12') & (c.ref == 'M03')].iloc[0]
            p, q = g.loc['M01'], g.loc['M12']
            rows.append(' & '.join([BBN[b], T.f(p['cov'], 1), T.f(p.rmsce), T.f(p.sce, 1), T.f(p.IS, 3),
                                    T.f(q['cov'], 1), T.f(q.rmsce), T.f(q.sce, 1), T.f(q.IS, 3),
                                    f'{k.IS:.3f} [{k.IS_lo:.3f}, {k.IS_hi:.3f}]']) + r' \\')
            out.append(dict(ds=ds, bb=b, cov_GCP=p['cov'], rmsce_GCP=p.rmsce, sce_GCP=p.sce, IS_GCP=p.IS,
                            cov_DLAC=q['cov'], rmsce_DLAC=q.rmsce, sce_DLAC=q.sce, IS_DLAC=q.IS, ratio=k.IS))
    tab('supp_main80', 'tab:s-main80', r'As Table~4 of the main text, at 80\% nominal coverage.',
        r' & \multicolumn{4}{c}{Global-CP} & \multicolumn{4}{c}{DLAC} & DLAC / Global-CP + L2 \\ '
        r'Backbone & Cov & RMSCE & SCE & IS & Cov & RMSCE & SCE & IS & IS ratio [95\% CI]', rows, 'lccccccccc',
        pd.DataFrame(out))


def s4_baselines():
    c = T.rd('contrasts')
    refs = ['M01', 'M03', 'M09', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B', 'A1+B']
    rows, out = [], []
    for lev in (0.9, 0.8):
        rows.append(r'\multicolumn{10}{l}{\textit{' + f'{int(lev * 100)}' + r'\% nominal}} \\')
        for ref in refs:
            r = [T.REF_NAME[ref]]
            for ds in T.DSS:
                d = c[(c.ds == ds) & (c.lev == lev) & (c.arm == 'M12') & (c.ref == ref) & c.bb.isin(T.I_BB)]
                if d.empty:
                    r += ['--'] * 3
                    continue
                r += [T.f(100 * (d.IS.median() - 1), 1, True), T.f(d.rmsce.median(), 2, True),
                      T.f(d.sce.median(), 1, True)]
                out.append(dict(lev=lev, ref=ref, ds=ds, IS_pct=100 * (d.IS.median() - 1), dRMSCE=d.rmsce.median(),
                                dSCE=d.sce.median(), n=len(d)))
            rows.append(' & '.join(r) + r' \\')
    tab('supp_baselines', 'tab:s-baselines', r'DLAC against each comparator (Interface-I backbones, medians): '
        r'$\Delta$IS in \%, $\Delta$RMSCE and $\Delta$SCE in pp; negative values favour DLAC. Level-only L1 + L2: '
        r'Layer~1 with the forecast level as the only state, followed by Layer~2.',
        r' & \multicolumn{3}{c}{London} & \multicolumn{3}{c}{Ausgrid} & \multicolumn{3}{c}{SSEN} \\ Comparator & '
        r'$\Delta$IS & $\Delta$RMSCE & $\Delta$SCE & $\Delta$IS & $\Delta$RMSCE & $\Delta$SCE & $\Delta$IS & '
        r'$\Delta$RMSCE & $\Delta$SCE', rows, 'lccccccccc', pd.DataFrame(out))


def s5_state():
    t = pd.read_csv(FV / 'T08_disagreement_ablation.csv')
    keep = {'L-yud+B vs L-yu+B': 'add disagreement to (level, hist. scale)',
            'L-d+B vs L-u+B': 'disagreement instead of hist. scale',
            'L-yd+B vs A1+B': 'add disagreement to level'}
    t = t[t.contrast.isin(keep) & (t.backbone != 'TFN')]    # TimesFM native 90%: unmatched base, omitted
    rows = [' & '.join([str(r.dataset).replace('ssen', 'SSEN').replace('london', 'London').replace('ausgrid', 'Ausgrid'),
                        BBN.get(r.backbone, r.backbone), keep[r.contrast], str(r._6), str(r._7), str(r._8)]) + r' \\'
            for r in t.itertuples()]
    tab('supp_state', 'tab:s-state', r'State-variable ablation at 90\% (preregistered; all arms with Layer~2; '
        r'localisation on a state built from the historical scale rather than the fitted scale). Estimates with '
        r'95\% basic block-bootstrap intervals; TimesFM-2.5 native rows at 90\% use an unmatched base and are omitted.',
        r'Data & Backbone & Contrast & $\Delta$RMSCE (pp) & $\Delta$SCE (pp) & IS ratio',
        rows, 'llllll', t)


def s6_interaction():
    it = pd.concat([T.rd('interaction'), T.rd('interaction', 'full')])
    it = it[(it.lev == 0.9) & it.bb.isin(T.I_BB + T.II_BB)]
    rows = []
    for r in it.itertuples():
        g = 'Full London' if r.root == 'full' else T.DS_NAME[r.ds]
        rows.append(' & '.join([g, BBN[r.bb], f'{r.int_IS:+.2f} [{r.int_IS_lo:+.2f}, {r.int_IS_hi:+.2f}]',
                                f'{r.int_rmsce:+.2f}', f'{r.int_sce:+.2f} [{r.int_sce_lo:+.2f}, {r.int_sce_hi:+.2f}]',
                                f'{r.int_dl:+.2f} [{r.int_dl_lo:+.2f}, {r.int_dl_hi:+.2f}]']) + r' \\')
    tab('supp_interaction', 'tab:s-interaction', r'Interaction contrast by backbone at 90\% (IS and decision cost '
        r'as \% of Global-CP; RMSCE and SCE in pp), with paired 95\% basic intervals. RMSCE intervals are biased '
        r'(root of a mean square) and omitted.',
        r'Data & Backbone & IS & RMSCE & SCE & Cost (19:1)', rows, 'llllll',
        it[['root', 'ds', 'bb', 'int_IS', 'int_IS_lo', 'int_IS_hi', 'int_rmsce', 'int_sce', 'int_dl']])


def s7_hetero():
    h = pd.concat([T.rd('hetero'), T.rd('hetero', 'full')])
    h = h[(h.lev == 0.9) & (h.arm == 'M12') & (h.ref == 'M03') & h.bb.isin(T.I_BB + T.II_BB)]
    rows = []
    for r in h.itertuples():
        g = 'Full London' if r.root == 'full' else T.DS_NAME[r.ds]
        rows.append(' & '.join([g, BBN[r.bb], str(int(r.n_unit_windows)), f'{100 * r.median_rel:+.1f}',
                                f'{100 * r.q05_rel:+.1f}', f'{100 * r.q95_rel:+.1f}', f'{100 * r.max_rel:+.0f}',
                                f'{100 * r.win_rate_unit_window:.0f}', f'{100 * r.win_rate_unit:.0f}',
                                f'{100 * r.worse_5pct:.1f}', f'{100 * r.dl_win_rate:.0f}']) + r' \\')
    tab('supp_hetero', 'tab:s-hetero', r'Unit-level change of the interval score, DLAC vs Global-CP + L2 at 90\%. '
        r'Relative changes use a floor of 5\% of the median reference score; win rates by unit-window and by unit '
        r'(averaged over windows); worse: share of unit-windows more than 5\% worse; cost: share with lower 19:1 cost.',
        r'Data & Backbone & $n$ & median & p5 & p95 & max & win (u-w) & win (unit) & worse & cost win',
        rows, 'llrrrrrrrrr', h)


def s8_point():
    t = pd.read_csv(FV / 'T14a_decision_loss.csv')
    t = t[t.arm.str.startswith('point')]
    rows = [' & '.join([str(r.dataset).replace('ssen', 'SSEN').replace('london', 'London').replace('ausgrid', 'Ausgrid'),
                        r._2.replace(' (', ' ('), str(int(r.backbones)), f'{r._5:.4f}', f'{r._6:.4f}',
                        f'{r._7:.3f}', r._8]) + r' \\' for r in t.itertuples()]
    tab('supp_point', 'tab:s-point', r'Provisioning at the point forecast vs at DLAC\textquotesingle s bound: '
        r'expected cost (kWh per unit-half-hour; SSEN per meter; median over backbones) and ratio.',
        r'Data & $\tau$ (ratio) & backbones & point & DLAC & ratio (median) & ratio range', rows, 'llrrrrl', t)


def s9_exclusion():
    r = pd.read_csv(RES / 'failure' / 'full_london_exclusion_sensitivity.csv')
    r = r[(r.lev == 0.9) & r.bb.isin(T.I_BB + ['C2N', 'AV-P6'])]
    p = r.pivot_table(index=['bb', 'arm', 'ref'], columns='scenario', values='IS_ratio').reset_index()
    rows = [' & '.join([BBN[x.bb], f'{NAME[x.arm]} / {NAME[x.ref]}', f'{x.S0_all:.4f}',
                        f'{x.S1_excl_MAC002612_w0:.4f}', f'{x.S2:.4f}']) + r' \\'
            for x in p.rename(columns={'S2_excl_sd_lt_0.01kWh': 'S2'}).itertuples()]
    tab('supp_exclusion', 'tab:s-exclusion', r'Full London, 90\%: IS ratios with all households (primary) and two '
        r'post-hoc sensitivity analyses without re-tuning: excluding the diagnosed household-window, and excluding the '
        r'33 household-windows with a training standard deviation below 0.01 kWh.',
        r'Backbone & Contrast & all units & excl. 1 & excl. 33', rows, 'llrrr', p)


def s10_robust():
    t = pd.read_csv(FV / 'T15b_temperature_sensitivity.csv')
    t = t[(t.A == 'M12') & (t.B_ == 'M03')]
    rows = [' & '.join(['temperature', T.DS_NAME[x.group], BBN[x.bb], f'{x.IS_est_main:.4f}', f'{x.IS_est_leak:.4f}',
                        f'{x.sce_est_main:+.2f}', f'{x.sce_est_leak:+.2f}']) + r' \\' for x in t.itertuples()]
    l = pd.read_csv(FLV / 'T14a_latency.csv')
    l = l[l.source.str.startswith('full') & l.contrast.str.startswith('M12')]
    lab = {'M12-lag2 vs M12-lag1': 'delay: 2 days vs 1 day', 'M12-lag2sel vs M03-lag2sel': 'delay: vs Global-CP + L2, $\\eta$ re-selected', 'M12-lag2 vs M03-lag2': 'delay: vs Global-CP + L2, $\\eta$ unchanged'}
    rows += [' & '.join([lab[x.contrast], 'Full London', BBN[x.backbone], x._7, '', x._6, '']) + r' \\'
             for x in l.itertuples()]
    tab('supp_robust', 'tab:s-robust', r'Robustness at 90\%. Temperature: DLAC / Global-CP + L2 IS ratio and '
        r'$\Delta$SCE with realised (oracle) and persistence (lag-48 h) temperature for the Ridge and LightGBM '
        r'backbones. Delay (IS ratio [CI], $\Delta$SCE [CI]): first DLAC with two days of feedback delay vs DLAC with one; then DLAC vs Global-CP + L2, both with two days of delay, with the online learning rate $\eta$ re-selected under that delay or left unchanged.',
        r'Check & Data & Backbone & IS (main) & IS (alt.) & $\Delta$SCE (main) & $\Delta$SCE (alt.)', rows,
        'lllllll', pd.concat([t, l]))


def s11_combinations():
    c = pd.concat([T.rd('contrasts'), T.rd('contrasts', 'full')])
    c = c[(c.lev == 0.9) & (c.arm == 'M12') & c.ref.isin(['M03', 'M01']) & c.bb.str.startswith('AV')]
    rows = []
    for r in c.itertuples():
        g = 'Full London' if r.root == 'full' else T.DS_NAME[r.ds]
        rows.append(' & '.join([g, BBN[r.bb], NAME[r.ref], f'{r.IS:.3f} [{r.IS_lo:.3f}, {r.IS_hi:.3f}]',
                                f'{r.rmsce:+.2f}', f'{r.sce:+.2f}']) + r' \\')
    tab('supp_combinations', 'tab:s-comb', r'Forecast combinations (adaptive-weight pools of the single backbones; '
        r'P0 conventional, P6 conventional + foundation models, P2/P3/P7 variants) as backbones, 90\%: DLAC vs '
        r'Global-CP + L2 and Global-CP.', r'Data & Pool & Reference & IS ratio [95\% CI] & $\Delta$RMSCE & $\Delta$SCE',
        rows, 'llllrr', c)


def s12_pooling():
    t = pd.read_csv(FV / 'T10a_pooling_m14_vs_m12.csv')
    rows = [' & '.join([r.set, f'{r.level:.1f}', 'partial pooling vs DLAC', str(r._4), str(r.met), str(r._6),
                        f'{r._8:.3f}', r._9, f'{r._10:+.2f}', f'{r._11:+.2f}']) + r' \\' for r in t.itertuples()
            if 'M14 vs M12' in r.contrast]
    tab('supp_pooling', 'tab:s-pooling', r'Method-selection record: the preregistered primary method (DLAC with '
        r'adaptive partial pooling of unit and population distributions) against DLAC. Groups meeting the '
        r'preregistered improvement rule, groups with significant harm, and medians.',
        r'Set & Level & Contrast & groups & met & IS harm & IS ratio & range & $\Delta$RMSCE & $\Delta$SCE',
        rows, 'llllrrrlrr', t)


if __name__ == '__main__':
    s1_selected(); s2_naming(); s3_main80(); s4_baselines(); s5_state(); s6_interaction(); s7_hetero(); s8_point()
    s9_exclusion(); s10_robust(); s11_combinations(); s12_pooling()
    print('supplementary tables written')
