"""Final-validation report tables T01-T16 (CSV + Markdown) from the committed aggregates. No new computation of
results: every number is read from an aggregate written by an IBEX job (see EXPERIMENT_COMPLETION_STATUS.md).
-> final_validation/tables/T??_*.csv and .md
"""
import glob
import os
import numpy as np
import pandas as pd

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIL = os.path.dirname(FV)
R = lambda *p: os.path.join(FV, 'results', *p)
TB = lambda *p: os.path.join(PIL, 'results', 'tables', *p)
OUT = os.path.join(FV, 'tables')
os.makedirs(OUT, exist_ok=True)

MAIN_C = pd.read_csv(R('main', 'fv_compare_main.csv'))
MAIN_M = pd.read_csv(R('main', 'fv_metrics_main.csv'))
EXT_C = pd.read_csv(R('ext', 'fv_compare_ext.csv'))
EXT_M = pd.read_csv(R('ext', 'fv_metrics_ext.csv'))
NH_C = pd.read_csv(R('nhits', 'fv_compare_nhits.csv'))
NH_M = pd.read_csv(R('nhits', 'fv_metrics_nhits.csv'))
for d in (MAIN_C, MAIN_M, EXT_C, EXT_M, NH_C, NH_M):
    d.drop(d[d.source != 'fv'].index if 'source' in d else [], inplace=True)
PRIMARY = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'AV-P0', 'AV-P6']
CONF_PRIMARY = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']   # F06 held-out = extension (T11)
SECOND = ['F07m', 'AV-P3']
NAMES = {'M00': 'native FM', 'M01': 'global conformal', 'M03': 'global + B', 'M04': 'native + B', 'M05': 'ACI',
         'AgACI': 'AgACI', 'M06': 'Conformal PID (P+I)', 'PID-SC': 'Conformal PID + scorecaster', 'M07': 'CQR',
         'CC': 'conditional conformal', 'CC+B': 'conditional conformal + B', 'M09': 'Layer A', 'M12': 'M12 = A + B',
         'M14': 'M14 = A + pooling + B', 'A1+B': 'level-only localisation + B', 'M11': 'A + pooling'}
WRITTEN = []


def md(df, floatfmt=None):
    cols = list(df.columns)
    s = '| ' + ' | '.join(str(c) for c in cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n'
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append('' if np.isnan(v) else (floatfmt.get(c, '{:.3f}') if floatfmt else '{:.3f}').format(v))
            else:
                cells.append(str(v))
        s += '| ' + ' | '.join(cells) + ' |\n'
    return s


def save(name, df, title, note='', floatfmt=None):
    df.to_csv(os.path.join(OUT, f'{name}.csv'), index=False)
    with open(os.path.join(OUT, f'{name}.md'), 'w') as f:
        f.write(f'### {title}\n\n' + (note + '\n\n' if note else '') + md(df, floatfmt))
    WRITTEN.append(name)


def ci(r, m, scale=100, ratio=False):
    e, lo, hi = r[f'{m}_est'], r[f'{m}_lo'], r[f'{m}_hi']
    if ratio:
        return f'{e:.3f} [{lo:.3f}, {hi:.3f}]'
    return f'{scale * e:+.2f} [{scale * lo:+.2f}, {scale * hi:+.2f}]'


def summ(C, bbs, a, b, lev, label=''):
    g = C[(C.level == lev) & (C.A == a) & (C.B_ == b) & C.bb.isin(bbs)]
    if g.empty:
        return None
    return {'set': label, 'level': lev, 'contrast': f'{a} vs {b}', 'backbone-groups': len(g),
            'met': int(g.met_any.sum()), 'IS harm': int(g.harm_IS.sum()), 'RMSCE harm': int(g.harm_rmsce.sum()),
            'IS ratio median': g.IS_est.median(), 'IS ratio min-max': f'{g.IS_est.min():.3f}-{g.IS_est.max():.3f}',
            'dRMSCE pp median': 100 * g.rmsce_est.median(), 'dSCE_max pp median': 100 * g.sce_est.median()}


FF = {'IS ratio median': '{:.3f}', 'dRMSCE pp median': '{:+.2f}', 'dSCE_max pp median': '{:+.2f}'}

# ------------------------------------------------------------------ T01 datasets and protocol
cells = pd.read_csv(TB('table02_cells.csv'))
rows = []
for ds, g in cells.groupby('dataset', sort=False):
    rows.append(dict(dataset=ds, role='confirmatory (+ dev windows)', households=int(g.N.iloc[0]),
                     windows=f"{int((g.role == 'confirmatory').sum())} confirmatory, {int((g.role == 'dev').sum())} dev",
                     resolution='30 min', unit='household kWh / half-hour',
                     pretraining_overlap='London: documented overlap (Chronos/TimesFM corpora include LCL)' if ds == 'london'
                     else 'Ausgrid: no documented overlap (not verified absent)'))
rows.append(dict(dataset='ssen', role='external validation (frozen protocol, amendment A1)', households=300,
                 windows='5 (w0, w1, w3, w4, w5; w2 excluded by A1)', resolution='30 min',
                 unit='LV-feeder kWh per meter / half-hour',
                 pretraining_overlap='observations 2025-11-01..2026-08-31, after both checkpoints were published'))
T = pd.DataFrame(rows)
T['protocol'] = '56 calendar days per window: days 0-7 burn-in, 8-27 calibration/tuning (tuning 14-27), 28-55 test; day-ahead, 48 half-hours; 84-day FM context'
save('T01_datasets_protocol', T, 'T01. Datasets and forecasting protocol')

# ------------------------------------------------------------------ T02 backbones and methods
bb = pd.read_csv(TB('table01_backbones.csv'))
bb.loc[bb.ID == 'F06', 'cells'] = 'all (held-out completed in final validation)'
bb.loc[bb.ID == 'AV-P2 / AV-P7', 'cells'] = 'all (held-out completed in final validation)'
bb.loc[bb.ID == 'F01', 'notes'] = 'stage-1 cache; uses realised temperature (oracle exogenous input; sensitivity in T15)'
bb.loc[bb.ID == 'TFN', 'notes'] = 'TimesFM-2.5 native deciles; 0.1-0.9 = native 80 % (primary); the "90 %" arm is a non-native 90 % built on the 80 % pair'
meth = pd.DataFrame([
    ('M00', 'native FM quantile interval (Track II only)', 'baseline'),
    ('M01', 'pooled split conformal, recency window W, leave-one-household-out', 'baseline'),
    ('M03', 'M01 + Layer B (per-household online offset)', 'baseline / ablation'),
    ('M04', 'M00 + Layer B', 'baseline (Track II)'),
    ('M05', 'ACI (Gibbs & Candès 2021) per household on the M01 score', 'baseline'),
    ('AgACI', 'aggregated ACI over 8 learning rates (Zaffran et al. 2022), own gamma grid', 'baseline (approximation: own grid)'),
    ('M06', 'Conformal PID, P + I terms (Angelopoulos et al. 2023)', 'baseline (no scorecaster)'),
    ('PID-SC', 'Conformal PID with a ridge scorecaster on lagged scores', 'baseline (approximation of the scorecaster)'),
    ('M07', 'CQR on LightGBM quantiles (Track I) / native quantiles (Track II)', 'baseline'),
    ('CC', 'conditional conformal with a linear quantile on forecast-state features (Gibbs, Cherian & Candès)', 'baseline (approximation: sub-sampled linear class)'),
    ('CC+B', 'CC + Layer B', 'baseline'),
    ('A1+B', 'kernel localisation on forecast level only + Layer B', 'level-only localisation baseline'),
    ('M09', 'Layer A: kernel-localised weighted conformal quantile on (level, scale, disagreement[, native width])', 'component'),
    ('M12', 'M09 + Layer B (= global conformal + Layer A + Layer B; provisional name DDAC)', 'final candidate (post-confirmatory)'),
    ('M14', 'Layer A + adaptive partial pooling + Layer B (original preregistered full method)', 'original method / ablation'),
], columns=['ID', 'definition', 'role'])
save('T02a_backbones', bb, 'T02a. Forecasting backbones')
save('T02b_methods', meth, 'T02b. Calibration methods', 'M12 was selected after the original confirmatory analysis; it is not the preregistered primary method (M14).')

# ------------------------------------------------------------------ T03 H1-H9
H = pd.read_csv(TB('table12_hypotheses.csv'))
H['source'] = 'original confirmatory analysis (unchanged)'
h9 = pd.read_csv(TB('fv_cold_h9.csv'))
p = h9[(h9.A == 'M14') & (h9.B_ == 'M03') & (h9.D != 'none')]
met = p[p.met.astype(bool)]
H = pd.concat([H, pd.DataFrame([dict(level=0.9, hyp='H9',
               classification='not supported for the primary backbone (C2N); partially supported for AV-P6 at short horizons',
               met=';'.join(f"{r.dataset}:{r.bb}:D={r.D}:h={r.horizon}" for _, r in met.iterrows()),
               harm=';'.join(f"{r.dataset}:{r.bb}:D={r.D}:h={r.horizon}" for _, r in p[p.sig_harm.astype(bool)].iterrows()),
               missing='', source='completed in final validation (deviation FV-D3: operationalisation fixed after the descriptive table)')])])
save('T03_hypotheses', H[['level', 'hyp', 'classification', 'met', 'harm', 'source']], 'T03. Original hypotheses H1-H9')

# ------------------------------------------------------------------ T04 model-agnostic calibration performance
rows = []
for src, M_, grp_bbs in (('confirmatory', MAIN_M, CONF_PRIMARY + SECOND), ('held-out N-HiTS (extension)', NH_M, ['F06', 'AV-P2', 'AV-P7']),
                         ('SSEN external', EXT_M, PRIMARY + SECOND)):
    for (g, b, lev), d in M_[M_.bb.isin(grp_bbs) & M_.level.isin([0.9, 0.8])].groupby(['group', 'bb', 'level']):
        r = {'source': src, 'dataset': g, 'backbone': b, 'level': lev}
        for m in ('M01', 'M03', 'M12'):
            x = d[d.method == m]
            if len(x):
                x = x.iloc[0]
                r[f'{m} cov %'] = 100 * x['cov']
                r[f'{m} RMSCE pp'] = 100 * x.rmsce
                r[f'{m} SCE_max pp'] = 100 * x.sce
                r[f'{m} IS'] = x.IS
        rows.append(r)
T4 = pd.DataFrame(rows)
save('T04_model_agnostic', T4, 'T04. Model-agnostic calibration performance (Track I): global conformal (M01), global + B (M03) and M12',
     'IS in standardised load units; pooled over the windows of each dataset.', {c: '{:.2f}' for c in T4.columns if c not in ('level',)})

# ------------------------------------------------------------------ T05 native FM interval calibration
rows = []
for src, M_ in (('confirmatory', MAIN_M), ('SSEN external', EXT_M)):
    for (g, b, lev), d in M_[M_.bb.isin(['C2N', 'TFN'])].groupby(['group', 'bb', 'level']):
        for m in ('M00', 'M04', 'M01', 'M03', 'M12', 'M14'):
            x = d[d.method == m]
            if not len(x):
                continue
            x = x.iloc[0]
            note = ''
            if b == 'TFN' and m in ('M00', 'M04'):
                note = 'native 80 % (0.1-0.9)' if lev == 0.8 else ('NOT native: 0.1-0.9 pair used as base for a 90 % interval' if lev == 0.9 else 'native 0.2-0.8')
            if b == 'C2N' and m in ('M00', 'M04'):
                note = {0.9: 'native 0.05-0.95', 0.8: 'native 0.1-0.9', 0.6: 'native 0.2-0.8'}[lev]
            rows.append({'source': src, 'dataset': g, 'backbone': b, 'level': lev, 'method': m,
                         'cov %': 100 * x['cov'], 'miss lo %': 100 * x.miss_lo, 'miss hi %': 100 * x.miss_hi,
                         'RMSCE pp': 100 * x.rmsce, 'SCE_max pp': 100 * x.sce, 'IS': x.IS, 'width': x.width, 'note': note})
T5 = pd.DataFrame(rows)
save('T05_native_fm', T5, 'T05. Native foundation-model interval calibration (Track II)', '',
     {'level': '{:.1f}', 'IS': '{:.3f}', 'width': '{:.3f}', 'cov %': '{:.2f}', 'miss lo %': '{:.2f}', 'miss hi %': '{:.2f}', 'RMSCE pp': '{:.2f}', 'SCE_max pp': '{:.2f}'})

# ------------------------------------------------------------------ T06 M12 vs M03 and advanced baselines
rows = []
BASE = ['M03', 'M01', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B', 'A1+B']
for lev in (0.9, 0.8, 0.6):
    for b in BASE:
        for lab, C_, bbs in (('confirmatory primary', MAIN_C, CONF_PRIMARY), ('confirmatory secondary', MAIN_C, SECOND),
                             ('N-HiTS held-out', NH_C, ['F06', 'AV-P2', 'AV-P7']), ('SSEN primary', EXT_C, PRIMARY)):
            s = summ(C_, bbs, 'M12', b, lev, lab)
            if s:
                s['baseline'] = f'{b} ({NAMES.get(b, b)})'
                rows.append(s)
T6 = pd.DataFrame(rows)[['level', 'baseline', 'set', 'backbone-groups', 'met', 'IS harm', 'RMSCE harm', 'IS ratio median',
                         'IS ratio min-max', 'dRMSCE pp median', 'dSCE_max pp median']]
save('T06_m12_vs_baselines', T6, 'T06. M12 versus M03 and the advanced baselines (Track I)',
     'A backbone-group = one backbone in one dataset (London, Ausgrid: 6 windows each; SSEN: 5). "met" = preregistered threshold rule '
     '(RMSCE -0.5 pp, SCE_max -1 pp or IS ratio <= 0.99, CI excluding 0, Holm within backbone, guardrails). Harm = basic 95 % CI entirely on the wrong side.', FF)

# ------------------------------------------------------------------ T07 Layer A ablation
rows = []
for lev in (0.9, 0.8):
    for a, b in (('M09', 'M01'), ('M12', 'M03'), ('M12', 'A1+B'), ('M12', 'CC+B')):
        for lab, C_, bbs in (('confirmatory Track I', MAIN_C, CONF_PRIMARY + SECOND), ('confirmatory Track II', MAIN_C, ['C2N', 'TFN']),
                             ('SSEN Track I', EXT_C, PRIMARY + SECOND), ('SSEN Track II', EXT_C, ['C2N', 'TFN'])):
            s = summ(C_, bbs, a, b, lev, lab)
            if s:
                rows.append(s)
save('T07_layerA_ablation', pd.DataFrame(rows), 'T07. Layer A ablation', 'M09 vs M01 = Layer A alone; M12 vs M03 = Layer A after online correction; '
     'M12 vs A1+B = full state vs forecast-level-only localisation; M12 vs CC+B = kernel localisation vs a linear conditional-conformal class.', FF)

# ------------------------------------------------------------------ T08 disagreement ablation
ABL = [('L-u+B', 'A1+B', 'scale vs level'), ('L-d+B', 'L-u+B', 'd instead of scale'), ('L-yd+B', 'A1+B', 'add d to level'),
       ('L-yud+B', 'L-yu+B', 'add d to (level, scale)'), ('L-nud+B', 'L-nu+B', 'add d to native width'),
       ('L-yunud+B', 'L-yunu+B', 'add d to (level, scale, native width)'), ('L-yud', 'L-yu', 'add d, no Layer B'),
       ('L-yd', 'A1', 'add d to level, no Layer B'), ('S-fitd+B', 'M03', 'fitted scale with d vs global + B')]
rows = []
for lab, C_ in (('confirmatory', MAIN_C), ('SSEN', EXT_C)):
    for a, b, meaning in ABL:
        for (g, bbn), d in C_[(C_.A == a) & (C_.B_ == b) & (C_.level == 0.9)].groupby(['group', 'bb']):
            r = d.iloc[0]
            rows.append({'source': lab, 'dataset': g, 'backbone': bbn, 'contrast': f'{a} vs {b}', 'meaning': meaning,
                         'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True),
                         'met': bool(r.met_any), 'IS harm': bool(r.harm_IS)})
save('T08_disagreement_ablation', pd.DataFrame(rows), 'T08. Model-disagreement ablation (90 %)',
     'Ablation backbones fixed in the design (F03, F07a, AV-P6, C2N, TFN). y = forecast level, u = historical residual scale, '
     'd = disagreement (SD of the 7 P6 point forecasts), nu = native FM width. Estimates with 95 % basic block-bootstrap CIs.')

# ------------------------------------------------------------------ T09 Layer B ablation (+ latency)
rows = []
for lev in (0.9, 0.8):
    for a, b in (('M03', 'M01'), ('M12', 'M09'), ('M04', 'M00')):
        for lab, C_, bbs in (('confirmatory Track I', MAIN_C, CONF_PRIMARY + SECOND), ('confirmatory Track II', MAIN_C, ['C2N', 'TFN']),
                             ('SSEN Track I', EXT_C, PRIMARY + SECOND), ('SSEN Track II', EXT_C, ['C2N', 'TFN'])):
            s = summ(C_, bbs, a, b, lev, lab)
            if s:
                rows.append(s)
lag = pd.read_csv(R('main', 'fv_compare_main.csv'))
lag = lag[lag.source == 'fv_lag']
for (a, b), d in lag.groupby(['A', 'B_']):
    rows.append({'set': 'feedback latency (confirmatory, 90 %)', 'level': 0.9, 'contrast': f'{a} vs {b}', 'backbone-groups': len(d),
                 'met': int(d.met_any.sum()), 'IS harm': int(d.harm_IS.sum()), 'RMSCE harm': int(d.harm_rmsce.sum()),
                 'IS ratio median': d.IS_est.median(), 'IS ratio min-max': f'{d.IS_est.min():.3f}-{d.IS_est.max():.3f}',
                 'dRMSCE pp median': 100 * d.rmsce_est.median(), 'dSCE_max pp median': 100 * d.sce_est.median()})
save('T09_layerB_ablation', pd.DataFrame(rows), 'T09. Layer B ablation and feedback-latency sensitivity',
     'lag1 = feedback of day k available for day k+1 (main protocol); lag2 = one extra day of delay; lag2sel = eta re-selected under lag 2 on tuning days.', FF)

# ------------------------------------------------------------------ T10 pooling / shrinkage
rows = []
for lev in (0.9, 0.8, 0.6):
    for lab, C_, bbs in (('confirmatory Track I', MAIN_C, CONF_PRIMARY + SECOND), ('confirmatory Track II', MAIN_C, ['C2N', 'TFN']),
                         ('N-HiTS held-out', NH_C, ['F06', 'AV-P2', 'AV-P7']), ('SSEN', EXT_C, PRIMARY + SECOND + ['C2N', 'TFN'])):
        s = summ(C_, bbs, 'M14', 'M12', lev, lab)
        if s:
            rows.append(s)
T10a = pd.DataFrame(rows)
pool = pd.read_csv(TB('table07_pooling_ablation.csv'))
T10b = pool.groupby('method')[['cover', 'rmsce', 'sce', 'wink']].median().reset_index().rename(
    columns={'cover': 'cov % (median over groups)', 'rmsce': 'RMSCE pp', 'sce': 'SCE_max pp', 'wink': 'IS'})
save('T10a_pooling_m14_vs_m12', T10a, 'T10a. Partial pooling: M14 vs M12', '', FF)
save('T10b_pooling_shrinkage_phase1', T10b, 'T10b. Partial pooling and shrinkage variants (phase-1 confirmatory, 90 %, median over dataset x backbone)',
     'M02 individual, PP* fixed/validated pooling, M10 adaptive pooling, M15* heterogeneity-aware shrinkage, EBq empirical-Bayes quantile, M11 = A + pooling. '
     'From results/tables/table07_pooling_ablation.csv (unchanged).', {c: '{:.2f}' for c in T10b.columns})

# ------------------------------------------------------------------ T11 N-HiTS held-out
rows = []
for _, r in NH_C[NH_C.A.isin(['M12', 'M14']) & NH_C.B_.isin(['M03', 'M01', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC+B', 'M12'])].iterrows():
    rows.append({'dataset': r.group, 'backbone': r.bb, 'level': r.level, 'contrast': f'{r.A} vs {r.B_}', 'cells': int(r.n_cells),
                 'cov A %': 100 * r.cov_A, 'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True),
                 'met': bool(r.met_any), 'IS harm': bool(r.harm_IS)})
save('T11a_nhits_heldout', pd.DataFrame(rows), 'T11a. N-HiTS held-out results (extension of the confirmatory study; 6 windows per dataset)',
     'F06 = N-HiTS Global seed 0; AV-P2 / AV-P7 = AdaptV pools containing N-HiTS. Not part of the original confirmatory analysis.', {'cov A %': '{:.2f}', 'level': '{:.1f}'})
sd = pd.read_csv(TB('fv_nhits_seeds.csv'))
sd['ds'] = sd.cell.str.split('_').str[0]
pv = sd.groupby(['ds', 'bb', 'level', 'method'])[['cover', 'rmsce', 'wink']].mean().unstack('method')
T11b = pd.DataFrame({'IS M12 / M03 (mean of window ratios)': (pv[('wink', 'M12')] / pv[('wink', 'M01+B')]),
                     'dRMSCE pp (M12 - M03)': 100 * (pv[('rmsce', 'M12')] - pv[('rmsce', 'M01+B')]),
                     'M12 cov %': 100 * pv[('cover', 'M12')]}).reset_index()
save('T11b_nhits_seeds', T11b, 'T11b. N-HiTS seed sensitivity (descriptive, run_cell summaries, 6 windows per dataset)',
     'Seeds 0, 1, 2 of the unchanged N-HiTS Global training specification.', {'IS M12 / M03 (mean of window ratios)': '{:.4f}', 'dRMSCE pp (M12 - M03)': '{:+.2f}', 'M12 cov %': '{:.2f}', 'level': '{:.1f}'})

# ------------------------------------------------------------------ T12 cold start
h9 = pd.read_csv(TB('fv_cold_h9.csv'))
h9['D'] = h9.D.astype(str)
T12 = h9[h9.horizon.isin([7, 28])][['dataset', 'bb', 'D', 'horizon', 'A', 'B_', 'n_targets', 'rmsce_A', 'rmsce_B', 'd_rmsce', 'ci_lo', 'ci_hi',
                                     'is_ratio', 'is_lo', 'is_hi', 'met', 'sig_harm']].copy()
for c in ('rmsce_A', 'rmsce_B', 'd_rmsce', 'ci_lo', 'ci_hi'):
    T12[c] = 100 * T12[c]
save('T12_cold_start', T12, 'T12. Cold-start results (target households; RMSCE in pp over the first h test days)',
     'D = days of own feedback before the test period (0, 1, 3, 7, 14, 28; "none" = no own feedback during the whole test period = unseen household). '
     'Target-household cluster bootstrap, B = 2000. H9 primary contrast: M14 vs M03.',
     {'rmsce_A': '{:.2f}', 'rmsce_B': '{:.2f}', 'd_rmsce': '{:+.2f}', 'ci_lo': '{:+.2f}', 'ci_hi': '{:+.2f}', 'is_ratio': '{:.3f}', 'is_lo': '{:.3f}', 'is_hi': '{:.3f}'})

# ------------------------------------------------------------------ T13 external validation
S = pd.read_csv(R('ext', 'fv_ext_decisions_summary.csv'))
save('T13a_external_decisions', S, 'T13a. SSEN external validation: frozen decision rules E1-E6 (B = 2000, 5/5 windows)')
rows = []
for b in PRIMARY + SECOND + ['AV-P2', 'AV-P7']:
    for lev in (0.9, 0.8):
        for a, bb_ in (('M12', 'M03'), ('M12', 'M01'), ('M14', 'M12')):
            r = EXT_C[(EXT_C.bb == b) & (EXT_C.level == lev) & (EXT_C.A == a) & (EXT_C.B_ == bb_)]
            if len(r):
                r = r.iloc[0]
                rows.append({'backbone': b, 'level': lev, 'contrast': f'{a} vs {bb_}', 'cov A %': 100 * r.cov_A,
                             'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True), 'met': bool(r.met_any)})
save('T13b_external_detail', pd.DataFrame(rows), 'T13b. SSEN external validation: per-backbone effects', '', {'cov A %': '{:.2f}', 'level': '{:.1f}'})

# ------------------------------------------------------------------ T14 decision loss
DC = pd.read_csv(TB('fv_decision_compare.csv'))
DL = pd.read_csv(TB('fv_decision.csv'))
rows = []
for (g, tau), d in DC[DC.bb.isin(PRIMARY)].groupby(['group', 'tau']):
    for arm, x in d.groupby('arm'):
        rows.append({'dataset': g, 'tau (cost ratio)': f'{tau} ({round(tau / (1 - tau))}:1)', 'arm': f'{arm} ({NAMES.get(arm, arm)})',
                     'backbones': len(x), 'loss arm kWh (median)': x.loss_arm.median(), 'loss M12 kWh (median)': x.loss_M12.median(),
                     'ratio arm / M12 median': x.ratio.median(), 'ratio min-max': f'{x.ratio.min():.3f}-{x.ratio.max():.3f}',
                     'arm worse (CI > 0)': int((x.diff_lo > 0).sum()), 'arm better (CI < 0)': int((x.diff_hi < 0).sum())})
T14 = pd.DataFrame(rows)
save('T14a_decision_loss', T14, 'T14a. Energy decision loss (Track I primary backbones): arm vs M12',
     'Loss c_u (y-a)+ + c_o (a-y)+, c_o = 1, c_u = tau/(1-tau), kWh per household-half-hour (SSEN: per meter), test days. '
     'Calibrated arms provision the upper bound of the (2 tau - 1) interval. Paired day-block bootstrap (L = 7, B = 2000), basic CIs. '
     'tau = 0.5 is available only for the point forecast. Equivalent to the tau-pinball loss scaled by 1/(1-tau).',
     {'loss arm kWh (median)': '{:.4f}', 'loss M12 kWh (median)': '{:.4f}', 'ratio arm / M12 median': '{:.3f}'})
T14b = DC[DC.bb.isin(['C2N', 'TFN'])][['group', 'bb', 'tau', 'arm', 'loss_arm', 'loss_M12', 'ratio', 'ratio_lo', 'ratio_hi']]
save('T14b_decision_loss_fm', T14b, 'T14b. Decision loss for the foundation models (point = FM median; rawq = native FM quantile at tau; M00 = native interval bound)',
     'For TimesFM-2.5 there is no native 0.95 quantile; its tau = 0.95 "M00" arm uses the 0.9 quantile (unmatched; shown for completeness only).',
     {'loss_arm': '{:.4f}', 'loss_M12': '{:.4f}', 'ratio': '{:.4f}', 'ratio_lo': '{:.4f}', 'ratio_hi': '{:.4f}'})
dd = pd.read_csv(R('figdata', 'decision_detail.csv'))
T14c = dd[dd.bb.isin(PRIMARY) & (dd.level == 0.9)].groupby(['group', 'method'])[
    ['loss_kwh', 'shortage_freq', 'mean_shortage_kwh', 'excess_kwh', 'hh_ratio_p10', 'hh_ratio_p50', 'hh_ratio_p90', 'share_hh_worse_than_M12']].median().reset_index()
save('T14c_decision_detail', T14c, 'T14c. Decision-loss detail at tau = 0.95 (19:1), median over primary backbones',
     'shortage_freq = share of half-hours with y > a (= upper-tail miss rate); mean_shortage_kwh = mean (y - a) given shortage; excess_kwh = mean (a - y)+; '
     'hh_ratio = per-household loss ratio method / M12 (p10, p50, p90 across households); share_hh_worse = share of households with a higher loss than under M12.',
     {c: '{:.4f}' for c in ['loss_kwh', 'shortage_freq', 'mean_shortage_kwh', 'excess_kwh', 'hh_ratio_p10', 'hh_ratio_p50', 'hh_ratio_p90', 'share_hh_worse_than_M12']})
st = pd.read_csv(R('main', 'fv_strata_main.csv'))
st = st[st.bb.isin(CONF_PRIMARY) & (st.level == 0.9) & st.method.isin(['M01', 'M03', 'M12']) & st.stratum.isin(['level', 'd', 'vol', 'ramp', 'slot', 'weekend', 'realised'])]
top = st[((st.stratum.isin(['level', 'd', 'vol', 'ramp', 'realised'])) & (st.bin == 9)) | ((st.stratum == 'slot') & st.bin.isin([2, 6])) | ((st.stratum == 'weekend'))]
T14d = top.groupby(['group', 'stratum', 'bin', 'method'])[['cov', 'miss_hi', 'IS', 'width', 'dloss']].median().reset_index()
T14d['stratum'] = T14d.stratum.map({'level': 'top decile forecast level (high demand)', 'd': 'top decile disagreement', 'vol': 'top decile historical volatility',
                                    'ramp': 'top decile forecast ramp (rapid increase)', 'slot': 'slot', 'weekend': 'weekend flag',
                                    'realised': 'top decile REALISED demand (descriptive only)'})
T14d.loc[T14d.stratum == 'slot', 'stratum'] = T14d.loc[T14d.stratum == 'slot', 'bin'].map({2: 'morning 06-09', 6: 'evening peak 18-21'})
T14d.loc[T14d.stratum == 'weekend flag', 'stratum'] = T14d.loc[T14d.stratum == 'weekend flag', 'bin'].map({0: 'weekday', 1: 'weekend'})
save('T14d_risk_periods', T14d.drop(columns='bin'), 'T14d. Operationally important periods (forecast-time strata; 90 %; median over primary confirmatory backbones)',
     'All strata except "REALISED" are defined from information available at forecast time (thresholds from days 1-27). dloss in kWh at tau = 0.95.',
     {'cov': '{:.3f}', 'miss_hi': '{:.3f}', 'IS': '{:.3f}', 'width': '{:.3f}', 'dloss': '{:.4f}'})

# ------------------------------------------------------------------ T15 statistical robustness
I = pd.read_csv(TB('fv_inference_robust.csv'))
I['null'] = np.where(I.metric == 'IS', 1.0, 0.0)
I['basic_excl'] = (I.basic_hi < I.null) | (I.basic_lo > I.null)
I['perc_excl'] = (I.perc_hi < I.null) | (I.perc_lo > I.null)
T15a = I.groupby(['A', 'B_', 'metric', 'scheme']).agg(groups=('est', 'size'), basic_CI_excludes_null=('basic_excl', 'sum'),
                                                        percentile_CI_excludes_null=('perc_excl', 'sum'),
                                                        basic_CI_contains_estimate=('basic_contains_est', 'mean'),
                                                        median_abs_bias=('bias', lambda x: x.abs().median()),
                                                        p_at_floor=('p_floor', 'sum')).reset_index()
save('T15a_inference_robustness', T15a, 'T15a. Statistical robustness: block length (3, 7, 14 days), two-way (household x day-block) bootstrap, basic vs percentile intervals (B = 5000)',
     'groups = dataset x backbone x level (London, Ausgrid, SSEN). p_at_floor = number of comparisons whose bootstrap p-value is at the Monte-Carlo floor 1/B; these are reported as p <= 2e-4, never as 0.',
     {'basic_CI_contains_estimate': '{:.3f}', 'median_abs_bias': '{:.5f}'})
L = pd.read_csv(TB('fv_leak_vs_main.csv'))
L = L[L.A.isin(['M12', 'M14', 'M03']) & L.B_.isin(['M03', 'M01', 'AgACI', 'M05', 'M12'])]
T15b = L[['group', 'bb', 'A', 'B_', 'IS_est_main', 'IS_est_leak', 'rmsce_est_main', 'rmsce_est_leak', 'sce_est_main', 'sce_est_leak', 'met_any_main', 'met_any_leak']].copy()
for c in ('rmsce_est_main', 'rmsce_est_leak', 'sce_est_main', 'sce_est_leak'):
    T15b[c] = 100 * T15b[c]
save('T15b_temperature_sensitivity', T15b, 'T15b. Exogenous-information sensitivity: realised (oracle) vs persistence (lag-48 h) temperature for the stage-1 models (90 %, 6 windows each)',
     '', {'IS_est_main': '{:.4f}', 'IS_est_leak': '{:.4f}', 'rmsce_est_main': '{:+.2f}', 'rmsce_est_leak': '{:+.2f}', 'sce_est_main': '{:+.2f}', 'sce_est_leak': '{:+.2f}'})

# ------------------------------------------------------------------ T16 compute
cp = pd.read_csv(TB('fv_compute.csv'))
cols = {'t_M01': 'M01 calibration', 't_M12_fixed': 'M12 at fixed (tau, lam)', 't_M12_tuned_est': 'M12 incl. (tau, lam) grid search',
        't_M14_extra': 'M14 extra over M12', 't_AgACI': 'ACI experts + AgACI', 't_PIDSC': 'PID-SC tuning + run', 't_CC': 'conditional conformal fit',
        'peak_rss_gb': 'peak RSS (GB)'}
g = cp[cp.level == 0.9].groupby(['dataset', 'track'])
T16 = g[list(cols)].median().rename(columns=cols).reset_index()
T16.insert(2, 'households', g.N.median().values)
T16.insert(3, 'runs', g.size().values)
T16['M12 ms per household and forecast day (fixed)'] = 1000 * T16['M12 at fixed (tau, lam)'] / (T16.households * 48)
save('T16a_compute_calibration', T16, 'T16a. Measured calibration cost per window (seconds, one CPU core; median over backbones, 90 %)',
     'One window = 48 calendar days of rolling calibration (days 8-55) for all households, all 48 half-hours. Layer B is included in M12; its measured cost is 6 ms per window for M12 (median 0.17 %, max 1.6 % of M12 time over 560 runs).',
     {c: '{:.1f}' for c in list(cols.values()) + ['households', 'M12 ms per household and forecast day (fixed)']})
fmc = pd.DataFrame([
    ('Chronos-2 (amazon/chronos-2 @29ec376)', 'A100-80GB', 300, 56, 4032, 65.2, 2.97, 'SSEN, per window (16,800 series)'),
    ('TimesFM-2.5 (google/timesfm-2.5-200m-pytorch @1d95242)', 'A100-80GB', 300, 56, 4032, 63.6, 13.0, 'SSEN, per window (16,800 series)'),
    ('Ridge + LightGBM stage-1 (6 models incl. pools)', '8 CPU cores', 300, 56, None, 35.0, None, 'SSEN, per window wall time (28-43 s)'),
    ('N-HiTS Global (fit + predict)', 'A100-80GB', 299, 56, None, 270.0, None, 'per window and seed, 59 s-5.9 min'),
], columns=['model', 'hardware', 'series (households)', 'origins', 'context (half-hours)', 'seconds', 'peak GPU GB', 'note'])
save('T16b_compute_forecasting', fmc, 'T16b. Measured forecasting cost (from job logs)', 'Seconds are inference wall time per window; N-HiTS value is the median job time.')
print('wrote', WRITTEN)
