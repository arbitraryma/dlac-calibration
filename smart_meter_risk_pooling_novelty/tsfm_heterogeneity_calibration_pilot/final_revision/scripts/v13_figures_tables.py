"""V13 main-text figure and tables, from stored results only (nothing is re-run or re-tuned).

  figure_05_heterogeneity.pdf  unit-level coverage under the four arms (moved from the supplement to Section 5.2)
  table_layers.tex             successive steps from Global-CP to DLAC, Global LightGBM (main text)
  supp_layer1.tex              the same decomposition by backbone, with intervals (supplement)
  table_ablation.tex           interaction of the two layers (decomposition columns moved to the two tables above)
  table_baselines.tex, supp_baselines.tex   RMSCE added for all comparators
Usage: python v13_figures_tables.py <applied_energy_revision/results> <paper src dir>
Inputs besides <results>: final_revision/results/{fr_compare_base_L7,v13_rmsce_comparators}.csv. The latter holds RMSCE
computed from the stored per-unit miss counts of results/fv (12 arms x 7 backbones x 3 data sets x 2 levels).
"""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE.parent / 'applied_energy_revision' / 'scripts'))
import ae_figures as F
RES, SRC = Path(sys.argv[1]), Path(sys.argv[2])
F.RES, F.FIG, F.DAT = RES, SRC / 'figures', HERE / 'results'
plt = F.plt
DSS, MAIN = F.DSS, F.MAIN_BB
ARMS = ['M01', 'M09', 'M03', 'M12']
TAB = SRC / 'tables'


def n(x, d=1, sign=True):
    s = f'{x:+.{d}f}' if sign else f'{x:.{d}f}'
    if float(s) == 0:
        s = ('+' if sign else '') + f'{0:.{d}f}'
    return s.replace('-', '$-$')


def figure():
    u = pd.concat([pd.read_csv(RES / 'figdata' / f'units_{r}.csv.gz', low_memory=False) for r in ('base', 'ptst')])
    u = u[(u.lev == 0.9) & u.method.isin(ARMS) & u.bb.isin(MAIN)]
    h = pd.concat([F.rd('hetero'), F.rd('hetero', 'full')])
    h = h[(h.lev == 0.9) & (h.arm == 'M12') & (h.ref == 'M03')]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1.05, 1.0]))
    rows = []
    for j, ds in enumerate(DSS):
        for k, arm in enumerate(ARMS):
            x = j + (k - 1.5) * 0.2
            v = u[(u.ds == ds) & (u.method == arm)]
            q = np.percentile(v[v.bb == 'F03'].coverage, [5, 25, 50, 75, 95])
            ax[0].plot([x, x], [q[0], q[4]], color=F.ARM_COL[arm], lw=0.9)
            ax[0].add_patch(plt.Rectangle((x - 0.08, q[1]), 0.16, q[3] - q[1], fc=F.ARM_COL[arm], ec='white', lw=0.4,
                                          label=F.ARM_NAME[arm] if j == 0 else None))
            ax[0].plot([x - 0.08, x + 0.08], [q[2]] * 2, color='white', lw=0.9)
            rows += [dict(panel='a', ds=ds, arm=arm, bb='F03', stat=f'p{p}', value=z) for p, z in zip((5, 25, 50, 75, 95), q)]
            s = v.assign(off=(v.coverage - 90).abs() > 3).groupby('bb').off.mean() * 100
            assert len(s) == 7
            ax[1].bar(x, s.median(), width=0.17, color=F.ARM_COL[arm], alpha=0.55, lw=0)
            ax[1].plot(np.full(7, x), s, 'o', ms=2.3, color=F.INK, mec='white', mew=0.3)
            rows += [dict(panel='b', ds=ds, arm=arm, bb=b, stat='share_off_3pp', value=z) for b, z in s.items()]
    ax[0].axhline(90, color=F.INK, lw=0.7, ls='--')
    ax[0].set_ylabel('unit coverage (%)'); ax[0].set_title('(a) coverage across units', loc='left')
    ax[1].set_ylabel('unit-windows (%)'); ax[1].set_title('(b) coverage error above 3 pp', loc='left')
    for a in ax[:2]:
        a.set_xlim(-0.55, 2.55); a.set_xticks(range(3)); a.set_xticklabels(['London', 'Ausgrid', 'SSEN']); a.grid(axis='y'); a.set_axisbelow(True)
    groups = [('base', 'london', 'London'), ('base', 'ausgrid', 'Ausgrid'), ('base', 'ssen', 'SSEN'), ('full', 'london', 'Full London')]
    for g, (root, ds, lab) in enumerate(groups):
        d = h[(h.root == root) & (h.ds == ds)].set_index('bb').reindex(MAIN)
        y = np.arange(7) + (g - 1.5) * 0.19
        col = '#6a4ce2' if root == 'full' else F.DS_COL[ds]
        ax[2].errorbar(100 * d.median_rel, y, xerr=[100 * (d.median_rel - d.q05_rel), 100 * (d.q95_rel - d.median_rel)],
                       fmt='o', ms=2.6, lw=0.7, color=col, label=lab)
        rows += [dict(panel='c', ds=lab, arm='M12 vs M03', bb=b, stat=k, value=d.loc[b, k]) for b in d.index for k in ('median_rel', 'q05_rel', 'q95_rel', 'win_rate_unit_window')]
    ax[2].axvline(0, color=F.INK, lw=0.7, ls='--'); ax[2].set_yticks(range(7)); ax[2].set_yticklabels([F.BB_NAME[b] for b in MAIN])
    ax[2].invert_yaxis(); ax[2].grid(axis='x'); ax[2].set_xlabel('change of unit interval score (%)')
    ax[2].set_title('(c) DLAC vs Global-CP + L2', loc='left')
    h0, l0 = ax[0].get_legend_handles_labels(); h1, l1 = ax[2].get_legend_handles_labels()
    fig.legend(h0, l0, loc='upper left', ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(0.03, 1.04), columnspacing=1.0, handletextpad=0.4)
    fig.legend(h1, l1, loc='upper right', ncol=4, frameon=False, fontsize=6.6, bbox_to_anchor=(1.0, 1.04), columnspacing=0.8, handletextpad=0.2)
    fig.tight_layout(rect=(0, 0, 1, 0.95), w_pad=0.7)
    d = pd.DataFrame(rows)
    F.save(fig, 'figure_05_heterogeneity')
    d.to_csv(HERE / 'results' / 'figure_05_heterogeneity_v13_data.csv', index=False)
    print(d[d.panel == 'b'].groupby(['ds', 'arm']).value.agg(['min', 'median', 'max']).round(1))


arms, con = F.rd('arms'), F.rd('contrasts')
arms, con = arms[arms.lev == 0.9], con[con.lev == 0.9]


def layers():
    lab = [('M01', 'Global-CP'), ('S-fitd', '+ state-dependent scale'), ('M09', '+ localised quantiles (= Global-CP + L1)'),
           ('M12', '+ individual online layer (= DLAC)')]
    body = []
    for i, (m, name) in enumerate(lab):
        r = [name]
        for ds in DSS:
            q = arms[(arms.ds == ds) & (arms.bb == 'F03')].set_index('arm')
            r += ['--', '--'] if i == 0 else [n(100 * (q.IS[m] / q.IS['M01'] - 1)), n(100 * (q.IS[m] / q.IS[lab[i - 1][0]] - 1))]
            r += [n(q.sce[m], 1, False), n(q.rmsce[m], 2, False)]
        body.append(' & '.join(r) + r' \\')
    (TAB / 'table_layers.tex').write_text(r"""\begin{table}[!t]
\centering
\caption{From Global-CP to DLAC in three steps, Global LightGBM at 90\%. Each row adds one component to the row above. IS: change of
the interval score against the common baseline Global-CP (\%). Step: change against the row above (\%); the steps compound and do
not add up exactly. SCE and RMSCE: state and individual calibration error (pp). Other backbones, with intervals: Supplementary Table~\Sx{tab:s-layer1}.}
\label{tab:layers}
\small
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccccccccccc}
\toprule
 & \multicolumn{4}{c}{London} & \multicolumn{4}{c}{Ausgrid} & \multicolumn{4}{c}{SSEN} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
Method & IS & Step & SCE & RMSCE & IS & Step & SCE & RMSCE & IS & Step & SCE & RMSCE \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    print('\n'.join(body))


def layer1_full():
    nm = {'F03': 'Global LightGBM', 'AV-P6': 'Combination P6', 'F07a': 'Chronos-2', 'C2N': 'Chronos-2 (native)'}
    pc = lambda v: n(100 * (v - 1), 1)
    body = []
    for bb in nm:
        for ds in DSS:
            c = con[(con.ds == ds) & (con.bb == bb)]
            q = arms[(arms.ds == ds) & (arms.bb == bb)].set_index('arm')
            r = [nm[bb], {'london': 'London', 'ausgrid': 'Ausgrid', 'ssen': 'SSEN'}[ds]]
            for a, b in (('S-fitd', 'M01'), ('M09', 'S-fitd'), ('S-fitnu', 'M01'), ('M12', 'S-fitd+B')):
                x = c[(c.arm == a) & (c.ref == b)]
                if not len(x):
                    r += ['--'] * (1 if a in ('S-fitnu', 'M12') else 3); continue
                x = x.iloc[0]
                r.append(f'{pc(x.IS)} [{pc(x.IS_lo)}, {pc(x.IS_hi)}]')
                if a in ('S-fitd', 'M09'):
                    r += [n(q.sce[a] - q.sce[b], 1), n(q.rmsce[a] - q.rmsce[b], 2)]
            body.append(' & '.join(r) + r' \\')
        body.append(r'\addlinespace')
    (TAB / 'supp_layer1.tex').write_text(r"""\begin{table}[!htbp]
\centering
\caption{Decomposition of Layer~1 by backbone, 90\%, on the four backbones for which it was run. $\Delta$IS in \% with paired 95\% basic
interval, $\Delta$SCE and $\Delta$RMSCE in pp. Scale only: state-dependent scale from disagreement, with the global quantile. Rest of Layer~1:
Global-CP~+~L1 against scale only; for Global LightGBM and the combination this is localisation alone, for the two Chronos-2 rows it
also adds the native width $\nu$ to the scale and to the state. Width scale: scale from $\nu$ without disagreement, global quantile.
Last column: DLAC against scale only followed by Layer~2.}
\label{tab:s-layer1}
\scriptsize
\setlength{\tabcolsep}{3pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{llcccccccc}
\toprule
 & & \multicolumn{3}{c}{Scale only vs Global-CP} & \multicolumn{3}{c}{Rest of Layer~1 vs scale only} & Width scale vs Global-CP & With Layer~2 \\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-9}\cmidrule(lr){10-10}
Backbone & Data & $\Delta$IS & $\Delta$SCE & $\Delta$RMSCE & $\Delta$IS & $\Delta$SCE & $\Delta$RMSCE & $\Delta$IS & $\Delta$IS \\
\midrule
""" + '\n'.join(body[:-1]) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    print('\n'.join(body))


def ablation():
    t = (TAB / 'table_ablation.tex').read_text()
    if 'scale only' not in t:
        return
    cap = r"""\caption{Interaction of the two layers (90\%, Interface-I backbones). Interaction
$=\mathrm{L}(\text{DLAC})-\mathrm{L}(\text{L1})-\mathrm{L}(\text{L2})+\mathrm{L}(\text{Global-CP})$ for loss L, from
matched outputs; IS as \% of Global-CP, RMSCE and SCE in pp (medians); negative values mean that the two layers together do
better than the sum of their separate effects. $-$/$+$/$n$: backbones with the paired 95\% interval entirely below
/ above zero.}"""
    a, b = t.index(r'\caption{'), t.index(r'\label{')
    t = t[:a] + cap + '\n' + t[b:]
    out = []
    for l in t.split('\n'):
        if l.count(' & ') == 7 and l.endswith(r'\\'):
            l = ' & '.join(l[:-3].split(' & ')[:6]) + r' \\'
        out.append(l)
    t = '\n'.join(out).replace('{lccccccc}', '{lccccc}').replace('\n & \\multicolumn{5}{c}{Interaction (DLAC)} & \\multicolumn{2}{c}{Layer 1 decomposition} \\\\\n\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}', '')
    (TAB / 'table_ablation.tex').write_text(t); print(t)


def baselines():
    R = pd.read_csv(HERE / 'results' / 'v13_rmsce_comparators.csv')
    P = R.pivot_table(index=['lev', 'ds', 'bb'], columns='arm', values='rmsce')
    t = (TAB / 'table_baselines.tex').read_text(); names = {}
    fr = pd.read_csv(HERE / 'results' / 'fr_compare_base_L7.csv')
    fr = fr[(fr.level == 0.9) & (fr.A == 'M12') & (fr.B_ == 'M07+B') & fr.bb.isin(MAIN)]
    rows = [('M01', 'Global-CP'), ('M03', 'Global-CP + L2'), ('M09', 'Global-CP + L1'), ('M05', 'ACI'), ('AgACI', 'AgACI'), ('M06', 'Conformal PID'),
            ('PID-SC', 'PID with scorecaster'), ('CC', 'Conditional Conformal'), ('CC+B', 'Conditional Conformal + L2'), ('M07', 'CQR'), ('X', r'CQR + L2$^{\dagger}$')]
    c = con[con.bb.isin(MAIN) & (con.arm == 'M12')]
    body = []
    for m, name in rows:
        r = [name]
        for ds in DSS:
            if m == 'X':
                d = fr[fr.group == ds]; v = (d.IS_est, 100 * d.sce_est, 100 * d.rmsce_est, d.IS_hi, d.IS_lo)
            else:
                d = c[(c.ds == ds) & (c.ref == m)]; p = P.loc[0.9, ds]; v = (d.IS, d.sce, p.M12 - p[m], d.IS_hi, d.IS_lo)
            assert len(d) == 7
            r += [n(100 * (v[0].median() - 1)), n(v[1].median()), n(v[2].median(), 2), f'{(v[3] < 1).sum()}/{(v[4] > 1).sum()}']
        body.append(' & '.join(r) + r' \\')
        if name in ('Global-CP + L1', 'PID with scorecaster', 'Conditional Conformal + L2'):
            body.append(r'\addlinespace')
    (TAB / 'table_baselines.tex').write_text(r"""\begin{table}[!htbp]
\centering
\caption{DLAC against each comparator at 90\%: medians over the seven point-forecast backbones; negative values favour DLAC. $\Delta$IS: relative
change of the interval score (\%); $\Delta$SCE and $\Delta$RMSCE: change of the state and individual calibration error (pp); B/W: number of
the seven backbones with the paired 95\% interval of the IS ratio entirely below / above one. Population coverage is within 1~pp of nominal for every
method. 80\% results: Supplementary Table~\Sx{tab:s-baselines}. CQR rows compare DLAC with a separate quantile-LightGBM
pipeline whose intervals do not depend on the backbone. $^{\dagger}$Post hoc: CQR with the same online Layer~2, $\eta$ selected on tuning days by the paper's rule.}
\label{tab:baselines}
\small
\setlength{\tabcolsep}{4pt}
\begin{adjustbox}{max width=\textwidth}
\begin{tabular}{lcccccccccccc}
\toprule
 & \multicolumn{4}{c}{London} & \multicolumn{4}{c}{Ausgrid} & \multicolumn{4}{c}{SSEN} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}
Comparator & $\Delta$IS & $\Delta$SCE & $\Delta$RMSCE & B/W & $\Delta$IS & $\Delta$SCE & $\Delta$RMSCE & B/W & $\Delta$IS & $\Delta$SCE & $\Delta$RMSCE & B/W \\
\midrule
""" + '\n'.join(body) + r"""
\bottomrule
\end{tabular}
\end{adjustbox}
\end{table}
""")
    print('\n'.join(body))
    # supplement: fill the RMSCE entries that were left blank
    s = (TAB / 'supp_baselines.tex').read_text().split('\n'); lev = None; k = 0
    key = {v: m for m, v in rows}; key['Level-only L1 + L2'] = 'A1+B'
    for i, l in enumerate(s):
        if r'\% nominal' in l:
            lev = 0.9 if '90' in l else 0.8
        f = l.replace(r' \\', '').split(' & ')
        if lev and f[0] in key and len(f) == 10:
            for j, ds in enumerate(DSS):
                v = P.loc[lev, ds]; val = n((v.M12 - v[key[f[0]]]).median(), 2)
                if f[3 * j + 2] != '--':
                    assert f[3 * j + 2].replace('$', '') == val.replace('$', ''), (l, val)
                else:
                    k += 1
                f[3 * j + 2] = val
            s[i] = ' & '.join(f) + r' \\'
    (TAB / 'supp_baselines.tex').write_text('\n'.join(s)); print('filled', k)


figure(); layers(); layer1_full(); ablation(); baselines()
