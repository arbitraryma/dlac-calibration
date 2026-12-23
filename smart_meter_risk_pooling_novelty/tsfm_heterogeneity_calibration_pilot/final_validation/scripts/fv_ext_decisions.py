"""Evaluate the frozen SSEN external-validation decision rules E1-E6 (EXTERNAL_VALIDATION_PROTOCOL.md section 6).

Input: final aggregation fv_compare_ext.csv (fv_aggregate.py --groups ssen --levels 0.9,0.8 --B 2000 --L 7 --tag ext;
all 5 windows for every backbone). Thresholds are the preregistered ones: RMSCE -0.5 pp, SCE_max -1 pp, IS ratio <= 0.99,
each with the basic 95 % CI excluding 0 (1 for ratios) and p < 0.05. Guardrails: IS upper basic bound < 1.01, coverage
of the proposed arm within +-1 pp of nominal.

Multiplicity, as written in the protocol: Holm within each backbone across the E1-E2 tests (E1: SCE_max, IS of
M12 vs M03; E2: RMSCE, SCE_max, IS of M12 vs M01 -> 5 p-values per backbone). The protocol names no Holm family for
E3-E6, so those use unadjusted p; as a conservative sensitivity, every rule is also evaluated with the aggregator's
wider Holm family (all comparisons of the backbone and level, per metric), reported in column met_wideholm.

-> final_validation/results/ext/fv_ext_decisions.csv, fv_ext_decisions_summary.csv, EXT_DECISIONS.md
"""
import os
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'ext')
C = pd.read_csv(os.path.join(D, 'fv_compare_ext.csv'))
C = C[C.source == 'fv'].copy()
PRIMARY = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'AV-P0', 'AV-P6']
SECOND = ['F07m', 'AV-P3', 'AV-P2', 'AV-P7']
THR = dict(rmsce=-0.005, sce=-0.01, IS=0.99)


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def row(bb, lev, a, b):
    r = C[(C.bb == bb) & (C.level == lev) & (C.A == a) & (C.B_ == b)]
    return None if r.empty else r.iloc[0]


def guard(r):
    return bool((r.IS_hi < 1.01) and abs(r.cov_A - r.level) <= 0.01)


def met_metric(r, m, p):
    if m == 'IS':
        return bool(r.IS_est <= THR['IS'] and r.IS_hi < 1 and p < 0.05)
    return bool(r[f'{m}_est'] <= THR[m] and r[f'{m}_hi'] < 0 and p < 0.05)


def harm(r):
    return bool(r.IS_lo > 1 or r.rmsce_lo > 0 or r.sce_lo > 0)


rows = []


def add(rule, bb, lev, a, b, metrics, padj=None, is_only_guard=False):
    r = row(bb, lev, a, b)
    if r is None:
        rows.append(dict(rule=rule, bb=bb, level=lev, A=a, B=b, available=False))
        return
    g = guard(r)
    met = {}
    met_w = {}
    for m in metrics:
        p = padj[m] if padj is not None else r[f'{m}_p']
        cond_g = abs(r.cov_A - r.level) <= 0.01 if m == 'IS' else g
        met[m] = met_metric(r, m, p) and cond_g
        met_w[m] = met_metric(r, m, r[f'{m}_p_holm']) and cond_g
    rows.append(dict(rule=rule, bb=bb, level=lev, A=a, B=b, available=True, n_cells=int(r.n_cells),
                     set='primary' if bb in PRIMARY else 'secondary' if bb in SECOND else 'Track II',
                     cov_A=r.cov_A, cov_B=r.cov_B, guard=g,
                     d_rmsce_pp=100 * r.rmsce_est, rmsce_ci=f'[{100 * r.rmsce_lo:+.2f}, {100 * r.rmsce_hi:+.2f}]',
                     d_sce_pp=100 * r.sce_est, sce_ci=f'[{100 * r.sce_lo:+.2f}, {100 * r.sce_hi:+.2f}]',
                     IS_ratio=r.IS_est, IS_ci=f'[{r.IS_lo:.4f}, {r.IS_hi:.4f}]',
                     IS_ci_pct=f'[{r.IS_plo:.4f}, {r.IS_phi:.4f}]',
                     p_rmsce=r.rmsce_p, p_sce=r.sce_p, p_IS=r.IS_p,
                     metrics='+'.join(metrics), met_by=','.join(m for m in metrics if met[m]) or '-',
                     met=any(met.values()), met_wideholm=any(met_w.values()), harm=harm(r)))


# ---- E1 / E2 with the protocol's Holm family (5 tests per backbone, 90 %)
for bb in PRIMARY + SECOND:
    r1, r2 = row(bb, 0.9, 'M12', 'M03'), row(bb, 0.9, 'M12', 'M01')
    ps = [r1.sce_p, r1.IS_p, r2.rmsce_p, r2.sce_p, r2.IS_p]
    pa = holm(ps)
    add('E1', bb, 0.9, 'M12', 'M03', ['sce', 'IS'], padj=dict(sce=pa[0], IS=pa[1]))
    add('E2', bb, 0.9, 'M12', 'M01', ['rmsce', 'sce', 'IS'], padj=dict(rmsce=pa[2], sce=pa[3], IS=pa[4]))
# ---- E3 native FM intervals (C2N 90 %, TFN 80 % = native 0.1-0.9)
for bb, lev in (('C2N', 0.9), ('TFN', 0.8)):
    for b in ('M04', 'M01'):
        add('E3', bb, lev, 'M12', b, ['rmsce', 'sce', 'IS'])
# ---- E4 advanced baselines: IS improvement >= 1 % with CI excluding 1, coverage guardrail
for bb in PRIMARY + SECOND + ['C2N', 'TFN']:
    for b in ('M05', 'AgACI', 'M06', 'PID-SC', 'CC+B'):
        add('E4', bb, 0.9, 'M12', b, ['IS'])
# ---- E5 partial pooling
for bb in PRIMARY + SECOND + ['C2N', 'TFN']:
    add('E5', bb, 0.9, 'M14', 'M12', ['rmsce', 'sce', 'IS'])
# ---- E6 disagreement ablation (90 %, ablation backbones)
for bb in ['F03', 'F07a', 'AV-P6', 'C2N', 'TFN']:
    add('E6a', bb, 0.9, 'L-yud+B', 'L-yu+B', ['sce', 'IS'])
    add('E6b', bb, 0.9, 'L-yd+B', 'A1+B', ['sce', 'IS'])

R = pd.DataFrame(rows)
R.to_csv(os.path.join(D, 'fv_ext_decisions.csv'), index=False)


def classify(g):
    k = int(g.met.sum())
    if k >= 6:
        return 'SUPPORTED'
    if k >= 1 and not g[~g.met].harm.any():
        return 'PARTIALLY SUPPORTED'
    return 'NOT SUPPORTED'


summ = []
for rule, a, b in (('E1', 'M12', 'M03'), ('E2', 'M12', 'M01')):
    g = R[(R.rule == rule) & (R.set == 'primary')]
    summ.append(dict(rule=rule, comparison=f'{a} vs {b} (90 %)', scope='8 primary', met=f'{int(g.met.sum())}/8',
                     met_wide_holm=f'{int(g.met_wideholm.sum())}/8', harm=int(g.harm.sum()), classification=classify(g)))
    g2 = R[(R.rule == rule) & (R.set == 'secondary')]
    summ.append(dict(rule=rule, comparison=f'{a} vs {b} (90 %)', scope='4 secondary (descriptive)',
                     met=f'{int(g2.met.sum())}/4', met_wide_holm=f'{int(g2.met_wideholm.sum())}/4', harm=int(g2.harm.sum()),
                     classification='reported'))
for _, r in R[R.rule == 'E3'].iterrows():
    summ.append(dict(rule='E3', comparison=f'{r.A} vs {r.B} ({r.bb}, {int(100 * r.level)} %)', scope=r.bb,
                     met='yes' if r.met else 'no', met_wide_holm='yes' if r.met_wideholm else 'no', harm=int(r.harm),
                     classification=f'met by {r.met_by}' if r.met else 'not met'))
for b in ('M05', 'AgACI', 'M06', 'PID-SC', 'CC+B'):
    g = R[(R.rule == 'E4') & (R.B == b) & (R.set == 'primary')]
    k = int(g.met.sum())
    summ.append(dict(rule='E4', comparison=f'M12 vs {b} (90 %, IS)', scope='8 primary', met=f'{k}/8',
                     met_wide_holm=f'{int(g.met_wideholm.sum())}/8', harm=int(g.harm.sum()),
                     classification=f'"M12 beats {b}" CLAIMED' if k >= 6 else f'"M12 beats {b}" NOT claimed'))
g = R[(R.rule == 'E5') & (R.set == 'primary')]
summ.append(dict(rule='E5', comparison='M14 vs M12 (90 %)', scope='8 primary', met=f'{int(g.met.sum())}/8',
                 met_wide_holm=f'{int(g.met_wideholm.sum())}/8', harm=int(g.harm.sum()),
                 classification='pooling re-admitted' if classify(g) == 'SUPPORTED' else f'{classify(g)}: pooling not re-admitted'))
for rule, lab in (('E6a', 'L-yud+B vs L-yu+B'), ('E6b', 'L-yd+B vs A1+B')):
    g = R[R.rule == rule]
    k = int(g.met.sum())
    summ.append(dict(rule='E6', comparison=lab + ' (90 %)', scope='5 ablation backbones', met=f'{k}/5',
                     met_wide_holm=f'{int(g.met_wideholm.sum())}/5', harm=int(g.harm.sum()),
                     classification='met for all ablation backbones' if k == 5 else 'no universal-usefulness claim'))
S = pd.DataFrame(summ)
S.to_csv(os.path.join(D, 'fv_ext_decisions_summary.csv'), index=False)


def md(df):
    cols = list(df.columns)
    s = '| ' + ' | '.join(cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n'
    for _, r in df.iterrows():
        s += '| ' + ' | '.join(f'{v:.4f}' if isinstance(v, float) else str(v) for v in r[cols]) + ' |\n'
    return s


det = R[R.available].copy()
for k in ('cov_A', 'cov_B'):
    det[k] = (100 * det[k]).round(2)
for k in ('d_rmsce_pp', 'd_sce_pp'):
    det[k] = det[k].round(2)
det['IS_ratio'] = det.IS_ratio.round(4)
cols = ['rule', 'bb', 'level', 'A', 'B', 'cov_A', 'guard', 'd_rmsce_pp', 'rmsce_ci', 'd_sce_pp', 'sce_ci', 'IS_ratio',
        'IS_ci', 'met_by', 'met', 'met_wideholm', 'harm']
with open(os.path.join(D, 'EXT_DECISIONS.md'), 'w') as f:
    f.write('# SSEN external validation: frozen decision rules E1-E6 (final, B = 2000, 5/5 windows)\n\n'
            'Generated by final_validation/scripts/fv_ext_decisions.py from fv_compare_ext.csv. Rules exactly as in '
            'EXTERNAL_VALIDATION_PROTOCOL.md section 6; no threshold, hyperparameter or design was changed. Holm family '
            'for E1-E2 = the 5 E1/E2 tests of each backbone (protocol wording); `met_wideholm` re-evaluates each rule '
            'with the aggregator\'s wider family (all comparisons of a backbone and level) as a conservative '
            'sensitivity. CIs are 95 % basic block-bootstrap intervals (percentile intervals in the CSV).\n\n'
            '## Summary\n\n' + md(S) + '\n## Per-backbone detail\n\n' + md(det[cols]))
print(S.to_string(index=False))
