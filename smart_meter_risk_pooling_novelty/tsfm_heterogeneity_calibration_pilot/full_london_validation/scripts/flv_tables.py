"""Full-London report tables T01-T22 (CSV + Markdown) from the aggregates in results/ (no new estimation).

Sources: results/cfg{A,B}[_n*|_r200]/tables (fv_aggregate, fv_inference, fv_decision_agg outputs, unchanged
scripts), results/cfg{A,B}/point (fm_summarize + flv_point_extra), results/tables (population, compute, extracts),
and the preserved 200-household / Ausgrid / SSEN aggregates in final_validation/results (read only).
  python full_london_validation/scripts/flv_tables.py   -> full_london_validation/tables/
"""
import os
import numpy as np
import pandas as pd

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.dirname(FLV)
FV = os.path.join(TS, 'final_validation')
RES = os.path.join(FLV, 'results')
OUT = os.path.join(FLV, 'tables')
os.makedirs(OUT, exist_ok=True)

PRIMARY = ['F01', 'F03', 'F05', 'F07a', 'F08', 'AV-P0', 'AV-P6']
TRACK2 = ['C2N', 'TFN']
SECOND = ['F07m', 'AV-P3']
NHITS = ['F06', 'AV-P2', 'AV-P7']
ABL = ['F03', 'F07a', 'AV-P6', 'C2N', 'TFN']
ADV = ['M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B']
LABEL = {'M00': 'native FM interval', 'M01': 'global split conformal', 'M03': 'global + B', 'M04': 'native + B',
         'M05': 'ACI', 'AgACI': 'AgACI', 'M06': 'PID', 'PID-SC': 'PID-SC', 'M07': 'CQR (LightGBM quantiles)',
         'CC': 'conditional conformal', 'CC+B': 'conditional conformal + B', 'M09': 'Layer A', 'M12': 'M12 = A + B',
         'M14': 'M14 = A + pooling + B', 'A1+B': 'level-only localisation + B', 'M11': 'A + pooling'}
WRITTEN = []


def rd(p):
    return pd.read_csv(p) if os.path.exists(p) else None


def T(root, name):
    return rd(os.path.join(RES, root, 'tables', f'{name}.csv'))


C = {k: T(k, 'fv_compare_main') for k in ('cfgA', 'cfgB', 'cfgA_r200', 'cfgB_r200', 'cfgA_n200', 'cfgA_n500',
                                         'cfgA_n1000', 'cfgA_n2000')}
M = {k: T(k, 'fv_metrics_main') for k in ('cfgA', 'cfgB', 'cfgA_r200', 'cfgB_r200', 'cfgA_n200', 'cfgA_n500',
                                         'cfgA_n1000', 'cfgA_n2000')}
OC = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_compare_main.csv'))
OM = pd.read_csv(os.path.join(FV, 'results', 'main', 'fv_metrics_main.csv'))
EC = pd.read_csv(os.path.join(FV, 'results', 'ext', 'fv_compare_ext.csv'))
EM = pd.read_csv(os.path.join(FV, 'results', 'ext', 'fv_metrics_ext.csv'))
C['orig200'] = OC[OC.group == 'london']
M['orig200'] = OM[OM.group == 'london']
SRC = {'cfgA': 'full London, Config A (primary)', 'cfgB': 'full London, Config B (oracle temperature)',
       'orig200': 'original 200 (Config B)', 'cfgA_r200': 'full-A calibration scored on the 200',
       'cfgB_r200': 'full-B calibration scored on the 200', 'cfgA_n200': 'N = 200 nested (Config A)'}


def md(df, ff=None):
    ff = ff or {}
    cols = list(df.columns)
    s = '| ' + ' | '.join(str(c) for c in cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n'
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append('' if np.isnan(v) else ff.get(c, '{:.3f}').format(v))
            else:
                cells.append(str(v))
        s += '| ' + ' | '.join(cells) + ' |\n'
    return s


def save(name, df, title, note='', ff=None):
    df.to_csv(os.path.join(OUT, f'{name}.csv'), index=False)
    with open(os.path.join(OUT, f'{name}.md'), 'w') as f:
        f.write(f'### {title}\n\n' + (note + '\n\n' if note else '') + md(df, ff))
    WRITTEN.append(name)


def summ(Cd, bbs, a, b, lev, label=''):
    if Cd is None:
        return None
    g = Cd[(Cd.level == lev) & (Cd.A == a) & (Cd.B_ == b) & Cd.bb.isin(bbs)]
    if g.empty:
        return None
    return {'set': label, 'level': lev, 'contrast': f'{a} vs {b}', 'backbone-groups': len(g),
            'met': int(g.met_any.sum()), 'IS harm': int(g.harm_IS.sum()), 'RMSCE harm': int(g.harm_rmsce.sum()),
            'IS ratio median': g.IS_est.median(), 'IS ratio min-max': f'{g.IS_est.min():.3f}-{g.IS_est.max():.3f}',
            'dRMSCE pp median': 100 * g.rmsce_est.median(), 'dSCE_max pp median': 100 * g.sce_est.median()}


FF = {'IS ratio median': '{:.3f}', 'dRMSCE pp median': '{:+.2f}', 'dSCE_max pp median': '{:+.2f}', 'level': '{:.1f}'}


def detail(Cd, a, b, bbs, lev):
    g = Cd[(Cd.level == lev) & (Cd.A == a) & (Cd.B_ == b) & Cd.bb.isin(bbs)]
    out = []
    for _, r in g.iterrows():
        out.append({'backbone': r.bb, 'level': lev, 'contrast': f'{a} vs {b}', 'cov A %': 100 * r.cov_A,
                    'dRMSCE pp [CI]': f'{100 * r.rmsce_est:+.2f} [{100 * r.rmsce_lo:+.2f}, {100 * r.rmsce_hi:+.2f}]',
                    'dSCE_max pp [CI]': f'{100 * r.sce_est:+.2f} [{100 * r.sce_lo:+.2f}, {100 * r.sce_hi:+.2f}]'
                    if 'sce_est' in r and pd.notna(r.sce_est) else '',
                    'IS ratio [CI]': f'{r.IS_est:.3f} [{r.IS_lo:.3f}, {r.IS_hi:.3f}]',
                    'met': 'yes' if r.met_any else 'no', 'IS harm': 'yes' if r.harm_IS else 'no'})
    return out


# ------------------------------------------------------------------ T01 population and windows
P = pd.read_csv(os.path.join(RES, 'tables', 'population.csv'))
save('T01_population_windows', P.rename(columns={'td': 'test day index', 'first_test_date': 'first test date'}),
     'T01. Population and windows (London, 6 confirmatory windows)',
     'Eligible = live mask of the original protocol (per-household SD > 1e-3 kWh in training, validation and test). '
     'Each window: 84 training, 28 validation, 28 test days; day-ahead, 48 half-hours. Dev windows w2, w6 used for '
     'implementation checks only.', {})

# ------------------------------------------------------------------ T02 cache audit
rows = [
    ('Ridge/LightGBM G/K/L, realised temperature', 'w0-w7', 'all eligible', 'yes', 'Config B'),
    ('Ridge/LightGBM G/K/L, persistence temperature', 'w0,w1,w3,w4,w5,w7', 'all eligible', 'yes', 'Config A'),
    ('LightGBM pooled quantiles (CQR base)', 'w0-w7', 'all eligible', 'yes (oracle temperature in both configs)', 'labelled'),
    ('Chronos-2 / TimesFM-2.5 full panel, dev', 'w2, w6', 'all eligible', 'yes', 'reused'),
    ('Chronos-2 / TimesFM-2.5, confirmatory', 'w0,w1,w3,w4,w5,w7', '200 cached', 'generated for all (12 GPU jobs)', 'new'),
    ('N-HiTS G (frozen) + L-ft', 'w0,w1,w3,w4,w5,w7', '200 cached; G trained on all', 'G retrained with the original script; L-ft per household (seed 0)', 'new, Config B'),
    ('AdaptV pools P0/P6 (A,B), P3 (B), P2/P7 (B)', 'all', '200 cached', 'rebuilt on the full population with unchanged rpool', 'new'),
    ('200-household calibration outputs', 'all', '200', 'reference only, checksummed', 'read only'),
]
save('T02_cache_audit', pd.DataFrame(rows, columns=['cache', 'windows', 'households cached', 'action', 'status']),
     'T02. Cache audit (details and checksums: CACHE_REUSE_AUDIT.md, results/manifest_pre.csv)')

# ------------------------------------------------------------------ T03 backbones and pools
bb = [('F01', 'Ridge Global (stage 1)', 'I', 'A, B'), ('F03', 'LightGBM Global', 'I', 'A, B'),
      ('F05', 'Ridge Local (per household)', 'I', 'A, B'), ('F06', 'N-HiTS L-ft (seed 0)', 'I', 'B only'),
      ('F07a', 'Chronos-2 quantile-average point (not an exact predictive mean)', 'I', 'A, B'),
      ('F07m', 'Chronos-2 median point', 'I', 'A, B (secondary)'), ('F08', 'TimesFM-2.5 median point', 'I', 'A, B'),
      ('AV-P0', 'AdaptV over P0 (5 conventional)', 'I', 'A, B'), ('AV-P3', 'AdaptV over P3 (2 FMs)', 'I', 'A, B (secondary)'),
      ('AV-P6', 'AdaptV over P6 (5 conventional + 2 FMs)', 'I', 'A, B'),
      ('AV-P2', 'AdaptV over P2 (P0 + 2 N-HiTS)', 'I', 'B only'), ('AV-P7', 'AdaptV over P7 (P0 + N-HiTS + FMs)', 'I', 'B only'),
      ('C2N', 'Chronos-2 native quantiles', 'II', 'A, B'),
      ('TFN', 'TimesFM-2.5 native quantiles (0.1-0.9 = native 80 %; at 90 %: 80 % base for 90 % construction)', 'II', 'A, B')]
save('T03_backbones_pools', pd.DataFrame(bb, columns=['ID', 'backbone', 'track', 'configs']),
     'T03. Backbones and AdaptV pools',
     'P0 = lin:Global, lin:Local, lgbm:Global, lgbm:K4, lgbm:Local. London is in the pretraining corpora of both FMs.')

# ------------------------------------------------------------------ T04 method definitions
md_ = [(k, v) for k, v in LABEL.items()] + [('M12-lag2', 'M12 with one extra day of feedback delay'),
                                             ('L-*', 'Layer A with state subsets: y level, u residual scale, d disagreement, nu native width'),
                                             ('S-fit*', 'scale-fit variant (linear in d or nu)')]
save('T04_method_definitions', pd.DataFrame(md_, columns=['ID', 'method']),
     'T04. Calibration methods (definitions unchanged; see final_validation/FINAL_METHODS.md)',
     'Hyper-parameter grids, selection rule and tuning days identical to the 200-household study.')

# ------------------------------------------------------------------ T05 point accuracy
rows = []
for cfg in 'AB':
    d = rd(os.path.join(RES, f'cfg{cfg}', 'point', 'methods_dataset.csv'))
    if d is None:
        continue
    d = d[d.method.str.startswith('single:') | d.method.isin(['AdaptV', 'EW'])]
    for _, r in d.iterrows():
        if r.method.startswith('single:') and r.pool not in ('P6', 'P2', 'P7'):
            continue
        rows.append({'config': cfg, 'pool': r.pool, 'method': r.method.replace('single:', ''), 'nMSE': r.nmse,
                     'nMAE': r.nmae, 'ratio vs best single of pool': r.ratio_vs_best_single})
T5 = pd.DataFrame(rows).drop_duplicates(['config', 'method', 'nMSE'])
save('T05_point_accuracy', T5, 'T05. Point accuracy on the full population (mean household nMSE / nMAE, 6 windows)',
     'Singles listed once. Ratio vs best single uses the hindsight-best single of the same pool (descriptive).',
     {'nMSE': '{:.4f}', 'nMAE': '{:.4f}', 'ratio vs best single of pool': '{:.4f}'})

# ------------------------------------------------------------------ T06 AdaptV pairwise CIs
rows = []
for cfg in 'AB':
    d = rd(os.path.join(RES, f'cfg{cfg}', 'point', 'extra_comparisons.csv'))
    if d is None:
        continue
    for _, r in d.iterrows():
        rows.append({'config': cfg, 'comparison': r.comparison, 'nMSE ratio': r.ratio,
                     '95 % basic CI': f'[{r.basic_lo:.4f}, {r.basic_hi:.4f}]',
                     'Holm p': r.p_holm, 'household win rate': r.hh_win_rate, 'date win rate': r.date_win_rate})
save('T06_adaptv_pairwise', pd.DataFrame(rows), 'T06. AdaptV pairwise comparisons (ratio of mean household nMSE, A / B)',
     'Geometric mean over windows; paired moving-block bootstrap over test days (L = 7, B = 2000); Holm over the main '
     'comparison list. HINDSIGHT candidates are oracle and descriptive only.',
     {'nMSE ratio': '{:.4f}', 'Holm p': '{:.4f}', 'household win rate': '{:.3f}', 'date win rate': '{:.3f}'})

# ------------------------------------------------------------------ T07 family weights
fw = rd(os.path.join(RES, 'tables', 'family_weights_hh.csv'))
if fw is not None:
    T7 = fw.groupby(['config', 'pool', 'family'])[['mean', 'q05', 'q50', 'q95', 'share_hh_majority']].mean().reset_index()
    save('T07_family_weights', T7, 'T07. AdaptV family weights (mean over windows of household-level mean weights)',
         'q05/q50/q95 = household quantiles of the family weight (averaged over windows). share_hh_majority = share of '
         'households whose mean family weight exceeds 0.5.')

# ------------------------------------------------------------------ T08 absolute calibration
METH = ['M00', 'M04', 'M01', 'M03', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B', 'M09', 'M11', 'M12', 'M14']
rows = []
for cfg in ('cfgA', 'cfgB'):
    m = M[cfg]
    m = m[m.method.isin(METH) & m.bb.isin(PRIMARY + TRACK2 + SECOND + NHITS)]
    for _, r in m.iterrows():
        rows.append({'config': cfg[-1], 'backbone': r.bb, 'level': r.level, 'method': r.method, 'N hh-windows': r.N,
                     'cov %': 100 * r['cov'], 'miss lo %': 100 * r.miss_lo, 'miss hi %': 100 * r.miss_hi,
                     'RMSCE pp': 100 * r.rmsce, 'within 5 pp %': 100 * r.within5,
                     'SCE_max pp': 100 * r.sce if pd.notna(r.get('sce', np.nan)) else np.nan,
                     'IS': r.IS, 'width': r.width, 'dloss': r.dloss,
                     'inf share': r.get('inf', np.nan), 'cross share': r.get('cross', np.nan)})
T8 = pd.DataFrame(rows)
T8['method'] = pd.Categorical(T8.method, METH, ordered=True)
T8 = T8.sort_values(['config', 'level', 'backbone', 'method'], ascending=[True, False, True, True])
save('T08_absolute_calibration', T8, 'T08. Absolute calibration, all methods (pooled over 6 windows)',
     'IS and width in standardised load units.',
     {'level': '{:.1f}', 'cov %': '{:.2f}', 'miss lo %': '{:.2f}', 'miss hi %': '{:.2f}', 'RMSCE pp': '{:.2f}',
      'within 5 pp %': '{:.1f}', 'SCE_max pp': '{:.2f}', 'IS': '{:.4f}', 'width': '{:.4f}', 'dloss': '{:.4f}',
      'inf share': '{:.2e}', 'cross share': '{:.2e}'})

# ------------------------------------------------------------------ T09 four-arm ablation
FOUR = [('M09', 'M01'), ('M03', 'M01'), ('M12', 'M03'), ('M12', 'M09'), ('M12', 'M01'), ('M14', 'M12')]
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    for lev in (0.9, 0.8):
        for tr, bbs in (('Track I primary', PRIMARY), ('Track II', TRACK2), ('N-HiTS block', NHITS)):
            for a, b in FOUR:
                s = summ(C[src], bbs, a, b, lev, f'{SRC[src]}; {tr}')
                if s:
                    rows.append(s)
save('T09_four_arm_ablation', pd.DataFrame(rows), 'T09. Four-arm ablation (M01, M09 = A, M03 = B, M12 = A + B)',
     'met = preregistered rule (RMSCE -0.5 pp, SCE_max -1 pp or IS ratio <= 0.99; Holm p < 0.05 and basic CI excluding '
     'the null; guardrails). Harm = basic 95 % CI entirely on the wrong side.', FF)

# ------------------------------------------------------------------ T10 M12 vs advanced
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    for lev in (0.9, 0.8, 0.6):
        for tr, bbs in (('Track I primary', PRIMARY), ('Track II', TRACK2)):
            for b in ['M03', 'M01'] + ADV:
                s = summ(C[src], bbs, 'M12', b, lev, f'{SRC[src]}; {tr}')
                if s:
                    rows.append(s)
save('T10_m12_vs_advanced', pd.DataFrame(rows), 'T10. M12 versus M03, M01 and the advanced baselines',
     'Same rule as T09. M07 (CQR) uses an oracle-temperature LightGBM quantile base in both configurations.', FF)
rows = []
for b in ['M03', 'M01'] + ADV:
    for lev in (0.9, 0.8):
        rows += detail(C['cfgA'], 'M12', b, PRIMARY + TRACK2 + SECOND, lev)
save('T10b_m12_detail', pd.DataFrame(rows), 'T10b. M12 versus each baseline per backbone (Config A, full population)',
     'Basic 95 % block-bootstrap CIs (L = 7, B = 2000).', {'cov A %': '{:.2f}', 'level': '{:.1f}'})

# ------------------------------------------------------------------ T11 feature and disagreement ablations
FEAT = [('L-yud+B', 'L-yu+B', 'adds d to (level, scale), with B'), ('L-yd+B', 'A1+B', 'adds d to level, with B'),
        ('L-d+B', 'L-u+B', 'd vs scale alone, with B'), ('L-nud+B', 'L-nu+B', 'adds d to native width, with B'),
        ('L-yunud+B', 'L-yunu+B', 'adds d to (level, scale, native width), with B'),
        ('L-yud', 'L-yu', 'adds d, without B'), ('L-yd', 'A1', 'adds d to level, without B'),
        ('L-nud', 'L-nu', 'adds d to native width, without B'), ('L-yunud', 'L-yunu', 'adds d to all, without B'),
        ('M12', 'L-yunu+B', 'M12 vs full state without d'), ('M12', 'L-yu+B', 'M12 vs (level, scale) + B'),
        ('M12', 'A1+B', 'kernel state vs level-only + B'), ('M12', 'CC+B', 'kernel vs linear conditional + B'),
        ('S-fitd+B', 'M03', 'scale fit on d + B vs global + B')]
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    Cd = C[src]
    for a, b, mean in FEAT:
        g = Cd[(Cd.level == 0.9) & (Cd.A == a) & (Cd.B_ == b)]
        for _, r in g.iterrows():
            rows.append({'source': SRC[src], 'backbone': r.bb, 'contrast': f'{a} vs {b}', 'meaning': mean,
                         'dRMSCE pp': 100 * r.rmsce_est, 'dSCE_max pp': 100 * r.sce_est, 'IS ratio': r.IS_est,
                         'IS CI': f'[{r.IS_lo:.3f}, {r.IS_hi:.3f}]', 'met': 'yes' if r.met_any else 'no',
                         'IS harm': 'yes' if r.harm_IS else 'no'})
save('T11_feature_disagreement_ablation', pd.DataFrame(rows), 'T11. Feature and disagreement ablations (90 %)',
     'y = forecast level, u = historical residual scale, d = disagreement (SD of the 7 P6 point forecasts), nu = '
     'native FM width. Ablation backbones fixed in the design (F03, F07a, AV-P6, C2N, TFN).',
     {'dRMSCE pp': '{:+.2f}', 'dSCE_max pp': '{:+.2f}', 'IS ratio': '{:.3f}'})

# ------------------------------------------------------------------ T12 pooling and shrinkage
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    for lev in (0.9, 0.8):
        for tr, bbs in (('Track I primary', PRIMARY), ('Track II', TRACK2)):
            for a, b in (('M14', 'M12'), ('M14', 'M03')):
                s = summ(C[src], bbs, a, b, lev, f'{SRC[src]}; {tr}')
                if s:
                    rows.append(s)
save('T12_pooling_shrinkage', pd.DataFrame(rows), 'T12. Partial pooling (M14 = A + pooling + B) at full scale',
     'Heterogeneity-aware shrinkage variants of phase 1 were not rerun (not in the final London scope).', FF)

# ------------------------------------------------------------------ T13 native FM
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    m = M[src]
    m = m[m.bb.isin(TRACK2) & m.method.isin(['M00', 'M04', 'M01', 'M03', 'M07', 'M09', 'M12'])]
    for _, r in m.iterrows():
        note = ''
        if r.bb == 'TFN' and abs(r.level - 0.9) < 1e-9 and r.method in ('M00', 'M04', 'M09', 'M12'):
            note = '80 % base for 90 % construction'
        rows.append({'source': SRC[src], 'backbone': r.bb, 'level': r.level, 'method': r.method,
                     'cov %': 100 * r['cov'], 'miss lo %': 100 * r.miss_lo, 'miss hi %': 100 * r.miss_hi,
                     'RMSCE pp': 100 * r.rmsce, 'SCE_max pp': 100 * r.sce if pd.notna(r.get('sce', np.nan)) else np.nan,
                     'IS': r.IS, 'width': r.width, 'cross share': r.get('cross', np.nan), 'note': note})
save('T13_native_fm', pd.DataFrame(rows), 'T13. Native foundation-model intervals: raw (M00) and calibrated, matched levels',
     'Chronos-2 native 0.05-0.95 / 0.1-0.9 / 0.2-0.8; TimesFM-2.5 native 0.1-0.9 (80 %).',
     {'level': '{:.1f}', 'cov %': '{:.2f}', 'miss lo %': '{:.2f}', 'miss hi %': '{:.2f}', 'RMSCE pp': '{:.2f}',
      'SCE_max pp': '{:.2f}', 'IS': '{:.4f}', 'width': '{:.4f}', 'cross share': '{:.2e}'})
rows = []
for src in ('cfgA', 'cfgB', 'orig200'):
    for lev in (0.9, 0.8, 0.6):
        for a, b in (('M04', 'M00'), ('M12', 'M04'), ('M03', 'M04'), ('M12', 'M03'), ('M12', 'M01')):
            for x in detail(C[src], a, b, TRACK2, lev):
                x['source'] = SRC[src]; rows.append(x)
save('T13b_native_fm_contrasts', pd.DataFrame(rows), 'T13b. Native FM contrasts', '', {'cov A %': '{:.2f}', 'level': '{:.1f}'})

# ------------------------------------------------------------------ T14 latency and cold start
rows = []
for a, b in (('M12-lag2', 'M12-lag1'), ('M03-lag2', 'M03-lag1'), ('M12-lag2sel', 'M03-lag2sel'), ('M12-lag2', 'M03-lag2'),
             ('M04-lag2', 'M04-lag1')):
    for src in ('cfgA', 'orig200'):
        for x in detail(C[src], a, b, ['C2N', 'F03', 'F07a', 'AV-P6'], 0.9):
            x['source'] = SRC[src]; rows.append(x)
save('T14a_latency', pd.DataFrame(rows), 'T14a. Feedback latency (90 %)',
     'lag1 = feedback of day k available for day k+1 (main protocol); lag2 = one extra day of delay; lag2sel = eta '
     're-selected under lag 2 on tuning days.', {'cov A %': '{:.2f}', 'level': '{:.1f}'})
cold = []
for root in ('cfgA',):
    d = os.path.join(RES, root, 'fv_cold')
    if os.path.isdir(d):
        for f in sorted(os.listdir(d)):
            if f.endswith('.csv'):
                cold.append(pd.read_csv(os.path.join(d, f)))
if cold:
    cd = pd.concat(cold)
    cd = cd[cd.horizon.isin([7, 28])]
    T14b = cd.groupby(['bb', 'D', 'horizon', 'method'])[['cover', 'rmsce', 'wink', 'n_targets']].agg(
        {'cover': 'mean', 'rmsce': 'mean', 'wink': 'mean', 'n_targets': 'sum'}).reset_index()
    T14b['windows'] = cd.groupby(['bb', 'D', 'horizon', 'method']).cell.nunique().values
    for c in ('cover', 'rmsce'):
        T14b[c] = 100 * T14b[c]
    save('T14b_cold_start', T14b, 'T14b. Cold start (target households, 30 %; mean over windows; Config A, full population)',
         'Original protocol (fv_cold.py, path-only copy). D = days of own feedback before the test period.',
         {'cover': '{:.2f}', 'rmsce': '{:.2f}', 'wink': '{:.4f}'})

h9p = os.path.join(RES, 'cfgA', 'tables', 'fv_cold_h9.csv')
if os.path.exists(h9p):
    h9 = pd.read_csv(h9p)
    h9['D'] = h9.D.astype(str)
    T14c = h9[h9.horizon.isin([7, 28])][['dataset', 'bb', 'D', 'horizon', 'A', 'B_', 'n_targets', 'rmsce_A', 'rmsce_B',
                                         'd_rmsce', 'ci_lo', 'ci_hi', 'is_ratio', 'is_lo', 'is_hi', 'met', 'sig_harm']].copy()
    for c in ('rmsce_A', 'rmsce_B', 'd_rmsce', 'ci_lo', 'ci_hi'):
        T14c[c] = 100 * T14c[c]
    save('T14c_cold_start_h9', T14c, 'T14c. Cold-start contrasts, full London (Config A; target households; RMSCE in pp over the first h test days)',
         'Same analysis as the 200-household T12 (flv_cold_analysis.py = path-only copy of fv_cold_analysis.py): target-household '
         'cluster bootstrap, B = 2000; met = dRMSCE <= -0.5 pp, basic CI < 0, IS ratio upper CI < 1.01. H9 primary contrast: M14 vs M03.',
         {'rmsce_A': '{:.2f}', 'rmsce_B': '{:.2f}', 'd_rmsce': '{:+.2f}', 'ci_lo': '{:+.2f}', 'ci_hi': '{:+.2f}', 'is_ratio': '{:.3f}',
          'is_lo': '{:.3f}', 'is_hi': '{:.3f}'})

# ------------------------------------------------------------------ T15 energy decisions and risk strata
rows = []
for cfg in ('cfgA', 'cfgB'):
    dc = T(cfg, 'fv_decision_compare')
    if dc is None:
        continue
    dc = dc[dc.group == 'london']
    for _, r in dc.iterrows():
        rows.append({'config': cfg[-1], 'backbone': r.bb, 'tau': r.tau, 'arm': r.arm, 'loss arm': r.loss_arm,
                     'loss M12': r.loss_M12, 'ratio arm / M12': r.ratio, 'ratio CI': f'[{r.ratio_lo:.3f}, {r.ratio_hi:.3f}]',
                     'M12 better (CI)': 'yes' if r.ratio_lo > 1 else ('no, arm better' if r.ratio_hi < 1 else 'n.s.')})
T15 = pd.DataFrame(rows)
save('T15a_energy_decisions', T15, 'T15a. Energy provisioning loss: arm vs M12 (tau = 0.80, 0.90, 0.95)',
     'Provision a = upper bound of the (2 tau - 1) central interval; loss c_u (y - a)+ + (a - y)+, c_u = tau/(1 - tau), '
     'kWh per household half-hour; equals the pinball loss at tau scaled by 1/(1 - tau). Paired block bootstrap over '
     'days (L = 7, B = 2000). A stylised provisioning backtest; no monetary claim.',
     {'tau': '{:.2f}', 'loss arm': '{:.4f}', 'loss M12': '{:.4f}', 'ratio arm / M12': '{:.3f}'})
if not T15.empty:
    S15 = T15[T15.backbone.isin(PRIMARY)].groupby(['config', 'tau', 'arm']).agg(
        backbones=('backbone', 'size'), ratio_median=('ratio arm / M12', 'median'),
        ratio_min=('ratio arm / M12', 'min'), ratio_max=('ratio arm / M12', 'max'),
        M12_better=('M12 better (CI)', lambda x: int((x == 'yes').sum())),
        arm_better=('M12 better (CI)', lambda x: int((x == 'no, arm better').sum()))).reset_index()
    save('T15b_energy_summary', S15, 'T15b. Energy loss summary over the primary Track I backbones',
         'ratio > 1: M12 cheaper.', {'tau': '{:.2f}', 'ratio_median': '{:.3f}', 'ratio_min': '{:.3f}', 'ratio_max': '{:.3f}'})
st = T('cfgA', 'fv_strata_main')
if st is not None:
    st = st[(st.level == 0.9) & st.bb.isin(PRIMARY) & st.method.isin(['M01', 'M09', 'M03', 'M12', 'AgACI', 'CC+B'])]
    top = pd.concat([st[(st.stratum.isin(['d', 'level', 'ramp', 'vol'])) & (st.bin == st.bin.max())],
                     st[(st.stratum == 'slot') & st.bin.isin([2, 6])]])
    T15c = top.groupby(['stratum', 'bin', 'method'])[['cov', 'miss_hi', 'IS', 'width', 'dloss']].median().reset_index()
    T15c['stratum'] = T15c.apply(lambda r: {'d': 'top decile disagreement', 'level': 'top decile forecast level',
                                            'ramp': 'top decile forecast ramp', 'vol': 'top decile historical volatility'}.get(
        r.stratum, {2: 'morning 06-09', 6: 'evening peak 18-21'}.get(r.bin, r.stratum)), axis=1)
    T15c['cov'] *= 100; T15c['miss_hi'] *= 100
    save('T15c_risk_strata', T15c.drop(columns='bin'), 'T15c. Forecast-time high-risk strata (90 %, Config A; median over primary Track I backbones)',
         'Strata defined at forecast time; realised-outcome strata are reported separately in results (descriptive).',
         {'cov': '{:.2f}', 'miss_hi': '{:.2f}', 'IS': '{:.4f}', 'width': '{:.4f}', 'dloss': '{:.4f}'})

# ------------------------------------------------------------------ T16 inference robustness
rows = []
for cfg in ('cfgA', 'cfgB'):
    I = T(cfg, 'fv_inference_robust')
    if I is None:
        continue
    null = np.where(I.metric == 'IS', 1.0, 0.0)
    I['basic_excl'] = (I.basic_lo > null) | (I.basic_hi < null)
    I['perc_excl'] = (I.perc_lo > null) | (I.perc_hi < null)
    g = I.groupby(['A', 'B_', 'metric', 'scheme']).agg(groups=('est', 'size'), basic_CI_excludes_null=('basic_excl', 'sum'),
                                                       percentile_CI_excludes_null=('perc_excl', 'sum'),
                                                       basic_CI_contains_estimate=('basic_contains_est', 'sum'),
                                                       median_abs_bias=('bias', lambda x: float(np.median(np.abs(x)))),
                                                       p_at_floor=('p_floor', 'sum')).reset_index()
    g.insert(0, 'config', cfg[-1])
    rows.append(g)
T16 = pd.concat(rows)
T16['scheme'] = pd.Categorical(T16.scheme, ['L3', 'L7', 'L14', 'twoway'], ordered=True)
T16 = T16.sort_values(['config', 'A', 'B_', 'metric', 'scheme'])
save('T16_inference_robustness', T16, 'T16. Inference robustness: block length 3/7/14 days, two-way (household x day-block) bootstrap, basic vs percentile (B = 5000)',
     'groups = backbone x level (London full population). p_at_floor = bootstrap p at the floor 1/B (reported as p <= 2e-4).',
     {'median_abs_bias': '{:.2e}'})

# ------------------------------------------------------------------ T17 temperature (Config A vs B)
rows = []
for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'AgACI'), ('M12', 'CC+B'), ('M14', 'M12')):
    for lev in (0.9, 0.8):
        ga = C['cfgA'][(C['cfgA'].A == a) & (C['cfgA'].B_ == b) & (C['cfgA'].level == lev)]
        gb = C['cfgB'][(C['cfgB'].A == a) & (C['cfgB'].B_ == b) & (C['cfgB'].level == lev)]
        m = ga.merge(gb, on='bb', suffixes=('_A', '_B'))
        for _, r in m.iterrows():
            rows.append({'contrast': f'{a} vs {b}', 'level': lev, 'backbone': r.bb, 'IS ratio A': r.IS_est_A,
                         'IS ratio B': r.IS_est_B, 'dRMSCE pp A': 100 * r.rmsce_est_A, 'dRMSCE pp B': 100 * r.rmsce_est_B,
                         'dSCE_max pp A': 100 * r.sce_est_A, 'dSCE_max pp B': 100 * r.sce_est_B,
                         'met A': 'yes' if r.met_any_A else 'no', 'met B': 'yes' if r.met_any_B else 'no',
                         'same decision': 'yes' if r.met_any_A == r.met_any_B else 'NO'})
T17 = pd.DataFrame(rows)
save('T17_temperature', T17, 'T17. Temperature configuration: persistence (A, primary) vs realised (B, oracle)',
     'Point accuracy under A and B: T05.', {'level': '{:.1f}', 'IS ratio A': '{:.3f}', 'IS ratio B': '{:.3f}',
                                            'dRMSCE pp A': '{:+.2f}', 'dRMSCE pp B': '{:+.2f}', 'dSCE_max pp A': '{:+.2f}',
                                            'dSCE_max pp B': '{:+.2f}'})

# ------------------------------------------------------------------ T18 runtime and memory
ct = rd(os.path.join(RES, 'tables', 'compute_tasks.csv'))
cc = rd(os.path.join(RES, 'tables', 'compute_components.csv'))
if ct is not None:
    ct = ct[ct.cell.astype(str).str.startswith('london_w')]
    T18 = ct.groupby(['cfg', 'N_label', 'target']).agg(tasks=('wall_s', 'size'), wall_s_median=('wall_s', 'median'),
                                                        wall_s_max=('wall_s', 'max'), cpu_s_median=('cpu_s', 'median'),
                                                        workers=('workers', 'median'),
                                                        rss_parent_gb_max=('maxrss_parent_gb', 'max'),
                                                        rss_worker_gb_max=('maxrss_worker_gb', 'max')).reset_index()
    save('T18a_runtime_tasks', T18, 'T18a. Measured runtime and memory per task (wall seconds on IBEX CPU nodes; median and max)',
         'run_cell = M01-M11 grid tuning + M09 fit; fv_cell = all final-validation methods and ablations. CPU = parent + '
         'forked workers. Exact parallel engine (identical estimator; IMPLEMENTATION_EQUIVALENCE_AUDIT.md).',
         {'wall_s_median': '{:.0f}', 'wall_s_max': '{:.0f}', 'cpu_s_median': '{:.0f}', 'workers': '{:.0f}',
          'rss_parent_gb_max': '{:.1f}', 'rss_worker_gb_max': '{:.1f}'})
if cc is not None:
    comp = ['M01_calibrate', 'M09_fixed', 'M09_states', 'M11_all_kappas', 'layerB_M12', 'aci_experts', 'agaci', 'pidsc',
            'cc_fit', 'A1_grid6']
    cc = cc[cc.cell.astype(str).str.startswith('london_w')]
    T18b = cc.groupby(['root', 'N_label'])[['N', 'fv_seconds_total', 'peak_rss_gb'] + comp + ['M09_fallback_hi', 'M09_ess_i_med']].median().reset_index()
    T18b['M12 ms per household-day (fixed)'] = 1000 * (T18b.M09_fixed + T18b.layerB_M12) / (T18b.N * 48)
    save('T18b_runtime_components', T18b, 'T18b. Calibration component times (seconds of wall time with the parallel engine; median over tasks)',
         'M09_fixed = Layer A at the selected (tau, lam); A1_grid6 = level-only grid; Layer B (layerB_M12) is negligible.',
         {c: '{:.1f}' for c in ['fv_seconds_total', 'peak_rss_gb'] + comp} | {'N': '{:.0f}', 'M09_fallback_hi': '{:.2e}',
                                                                              'M09_ess_i_med': '{:.1f}',
                                                                              'M12 ms per household-day (fixed)': '{:.3f}'})

# ------------------------------------------------------------------ T19 nested N
rows = []
NSET = [('cfgA_n200', 200), ('cfgA_n500', 500), ('cfgA_n1000', 1000), ('cfgA_n2000', 2000), ('cfgA', 'all')]
for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'M09'), ('M12', 'AgACI')):
    for bbx in ('C2N', 'F03', 'F07a', 'AV-P6'):
        for root, n in NSET:
            g = C[root][(C[root].A == a) & (C[root].B_ == b) & (C[root].bb == bbx) & (C[root].level == 0.9)]
            for _, r in g.iterrows():
                rows.append({'contrast': f'{a} vs {b}', 'backbone': bbx, 'N': n, 'IS ratio': r.IS_est,
                             'IS CI': f'[{r.IS_lo:.3f}, {r.IS_hi:.3f}]', 'dRMSCE pp': 100 * r.rmsce_est,
                             'dSCE_max pp': 100 * r.sce_est, 'met': 'yes' if r.met_any else 'no'})
save('T19_nested_n', pd.DataFrame(rows), 'T19. Calibration vs number of households (nested subsets, Config A, 90 %)',
     'Nested: the original 200, then one fixed permutation (seed 20261210) of the remaining ids per window; forecasts '
     'fixed (full-population caches, full-population AdaptV restricted to the subset). Overlapping households are not '
     'independent replications.', {'IS ratio': '{:.3f}', 'dRMSCE pp': '{:+.2f}', 'dSCE_max pp': '{:+.2f}'})
rows = []
for root, n in NSET:
    m = M[root]
    m = m[(m.level == 0.9) & m.method.isin(['M01', 'M09', 'M03', 'M12']) & m.bb.isin(['C2N', 'F03', 'F07a', 'AV-P6'])]
    for _, r in m.iterrows():
        rows.append({'N': n, 'backbone': r.bb, 'method': r.method, 'cov %': 100 * r['cov'], 'RMSCE pp': 100 * r.rmsce,
                     'SCE_max pp': 100 * r.sce, 'IS': r.IS, 'width': r.width})
save('T19b_nested_absolute', pd.DataFrame(rows), 'T19b. Absolute calibration vs N (Config A, 90 %)', '',
     {'cov %': '{:.2f}', 'RMSCE pp': '{:.2f}', 'SCE_max pp': '{:.2f}', 'IS': '{:.4f}', 'width': '{:.4f}'})

# ------------------------------------------------------------------ T20 original 200 vs full
rows = []
for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'M09'), ('M12', 'AgACI'), ('M12', 'CC+B'), ('M14', 'M12')):
    for bbx in PRIMARY + TRACK2 + NHITS:
        r = {'contrast': f'{a} vs {b}', 'backbone': bbx}
        for src, lab in (('orig200', 'orig 200 (B)'), ('cfgB_r200', 'full B on 200'), ('cfgB', 'full B'),
                         ('cfgA_n200', 'nested 200 (A)'), ('cfgA_r200', 'full A on 200'), ('cfgA', 'full A')):
            g = C[src][(C[src].A == a) & (C[src].B_ == b) & (C[src].bb == bbx) & (C[src].level == 0.9)]
            r[f'IS {lab}'] = g.IS_est.iloc[0] if len(g) else np.nan
            r[f'met {lab}'] = ('yes' if g.met_any.iloc[0] else 'no') if len(g) else ''
        rows.append(r)
T20 = pd.DataFrame(rows)
T20 = T20[T20[[c for c in T20.columns if c.startswith('IS ')]].notna().any(axis=1)]
save('T20_original_vs_full', T20, 'T20. Original 200-household results vs full London (90 %), separating effects',
     'orig 200 (B) -> full B on 200: calibration population (and AdaptV / FM inference population) changes, evaluation '
     'population fixed. full B on 200 -> full B: evaluation population changes. nested 200 (A) -> full A on 200: '
     'calibration population effect under Config A. Restricted results have no SCE (stratum arrays are '
     'household-aggregated). Global models are not retrained, so a retraining effect is zero by construction.',
     {c: '{:.3f}' for c in T20.columns if c.startswith('IS ')})
f5 = rd(os.path.join(RES, 'tables', 'f05_influence.csv'))
if f5 is not None:
    save('T20b_f05_influence', f5, 'T20b. F05 (Ridge Local): influence of single household-windows on M12 vs M03 (post hoc, descriptive)',
         'Primary results are unchanged (all household-windows); this table only explains the F05 reversal.',
         {'level': '{:.1f}', 'IS_ratio_M12_M03': '{:.4f}', 'share_hh_M12_better': '{:.3f}', 'median_hh_ratio': '{:.4f}'})
rp = rd(os.path.join(RES, 'tables', 'representativeness.csv'))
if rp is not None:
    g = rp[rp.smd.notna()].groupby('variable').agg(mean_subset=('mean_subset', 'mean'), mean_full=('mean_full', 'mean'),
                                                   median_subset=('median_subset', 'mean') if 'median_subset' in rp else ('mean_subset', 'mean'),
                                                   median_full=('median_full', 'mean') if 'median_full' in rp else ('mean_full', 'mean'),
                                                   smd_mean=('smd', 'mean'), smd_maxabs=('smd', lambda x: float(np.abs(x).max())),
                                                   ks_mean=('ks', 'mean'), ks_p_min=('ks_p', 'min'),
                                                   pct_among_random_200=('pct_among_random_200', 'mean')).reset_index()
    save('T20c_representativeness', g, 'T20c. Representativeness of the original 200 subset (mean over the 6 windows)',
         'SMD = standardised mean difference subset vs full; KS two-sample statistic and min p over windows (6 x 17 '
         'tests, no multiplicity correction); pct_among_random_200 = percentile of the subset mean among 1,000 random '
         '200-household subsets.', {})

# ------------------------------------------------------------------ T21 formal decisions
rows = []


def rule(rid, comp, Cd, a, b, bbs, lev, scope):
    g = Cd[(Cd.A == a) & (Cd.B_ == b) & (Cd.level == lev) & Cd.bb.isin(bbs)]
    if g.empty:
        return
    met, harm, n = int(g.met_any.sum()), int(g.harm_IS.sum() + g.harm_rmsce.sum()), len(g)
    cls = 'SUPPORTED' if met == n and harm == 0 else ('MOSTLY SUPPORTED' if met >= np.ceil(0.75 * n) else
                                                      ('MIXED' if met > 0 else 'NOT SUPPORTED'))
    rows.append({'rule': rid, 'comparison': comp, 'scope': scope, 'met': f'{met}/{n}', 'harm (IS or RMSCE)': harm,
                 'failed': ', '.join(g[~g.met_any].bb), 'classification': cls})


for cfg, lab in (('cfgA', 'A'), ('cfgB', 'B')):
    Cd = C[cfg]
    for lev in (0.9, 0.8):
        p = f'{int(lev * 100)} %'
        rule('F1', f'M12 vs M03 ({p}, Config {lab})', Cd, 'M12', 'M03', PRIMARY, lev, '7 primary Track I')
        rule('F2', f'M12 vs M01 ({p}, Config {lab})', Cd, 'M12', 'M01', PRIMARY, lev, '7 primary Track I')
        rule('F3', f'M03 vs M01 ({p}, Config {lab})', Cd, 'M03', 'M01', PRIMARY, lev, 'Layer B alone')
        rule('F3', f'M12 vs M09 ({p}, Config {lab})', Cd, 'M12', 'M09', PRIMARY, lev, 'B on top of A')
        rule('F4', f'M09 vs M01 ({p}, Config {lab})', Cd, 'M09', 'M01', PRIMARY, lev, 'Layer A alone')
        for b in ADV:
            rule('F5', f'M12 vs {b} ({p}, Config {lab})', Cd, 'M12', b, PRIMARY, lev, '7 primary Track I')
        rule('F6', f'M14 vs M12 ({p}, Config {lab})', Cd, 'M14', 'M12', PRIMARY, lev, 'pooling re-admitted?')
        rule('F7', f'M12 vs M04 ({p}, Config {lab})', Cd, 'M12', 'M04', TRACK2, lev, 'native FM')
        rule('F7', f'M04 vs M00 ({p}, Config {lab})', Cd, 'M04', 'M00', TRACK2, lev, 'native FM + B')
    for a, b in (('L-yud+B', 'L-yu+B'), ('L-yd+B', 'A1+B')):
        rule('F8', f'{a} vs {b} (90 %, Config {lab})', Cd, a, b, ABL, 0.9, '5 ablation backbones')
save('T21_formal_decisions', pd.DataFrame(rows), 'T21. Formal decisions under the frozen rules (full London)',
     'Classification: SUPPORTED = met on every backbone with no harm; MOSTLY SUPPORTED >= 75 % met; MIXED = some met; '
     'NOT SUPPORTED = none. Same thresholds, Holm families and guardrails as the 200-household study; nothing re-tuned.')

# ------------------------------------------------------------------ T22 cross-dataset summary
rows = []
SETS = [('London full (A, primary)', C['cfgA'], PRIMARY), ('London full (B, oracle temp.)', C['cfgB'], PRIMARY),
        ('London 200 (orig.)', C['orig200'], PRIMARY), ('Ausgrid (orig.)', OC[OC.group == 'ausgrid'], PRIMARY),
        ('SSEN external (orig.)', EC, None)]
for lab, Cd, bbs in SETS:
    bbs_ = bbs if bbs is not None else sorted(set(Cd.bb) - set(TRACK2) - set(SECOND))
    for a, b in (('M12', 'M03'), ('M12', 'M01'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'AgACI'), ('M12', 'CC+B'), ('M14', 'M12')):
        s = summ(Cd, bbs_, a, b, 0.9, lab)
        if s:
            rows.append(s)
save('T22_cross_dataset', pd.DataFrame(rows), 'T22. Cross-dataset summary (90 %, Track I primary backbones)',
     'Ausgrid and SSEN rows are the preserved results of the final validation (not rerun). Full London is not an '
     'independent external validation (same windows, overlapping households); SSEN remains the independent one.', FF)

with open(os.path.join(OUT, 'INDEX.md'), 'w') as f:
    f.write('# Full-London tables\n\n' + '\n'.join(f'- [{n}]({n}.md) ([csv]({n}.csv))' for n in WRITTEN) + '\n')
print('wrote', len(WRITTEN), 'tables')
