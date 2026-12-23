"""Tables 1-7 of the FM pilot (CSV + markdown) and RESULTS_SUMMARY.csv, from results/tables. EXPLORATORY.
  python scripts/fm_tables.py -> results/tables/table{1..7}_*.{csv,md}, RESULTS_SUMMARY.csv
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(HERE, 'results', 'tables')
gm = lambda x: float(np.exp(np.log(x).mean()))
md = pd.read_csv(os.path.join(TAB, 'methods_dataset.csv'))
cmp_ = pd.read_csv(os.path.join(TAB, 'comparisons.csv'))
ph = os.path.join(TAB, 'comparisons_posthoc.csv')
cmp_all = pd.concat([cmp_, pd.read_csv(ph)]) if os.path.exists(ph) else cmp_
ph2 = os.path.join(HERE, 'results', 'tables_posthoc', 'comparisons.csv')
if os.path.exists(ph2):
    x = pd.read_csv(ph2)
    x = x[x.comparison.str.startswith('PH ')].assign(posthoc=True)
    cmp_all = pd.concat([cmp_all, x])
sa = pd.read_csv(os.path.join(TAB, 'singles_all.csv'))


def ci(lab, ds):
    r = cmp_all[(cmp_all.comparison == lab) & (cmp_all.dataset == ds)]
    if not len(r):
        return ''
    r = r.iloc[0]
    return f'{r.ratio:.3f} [{r.lo:.3f}, {r.hi:.3f}]'


def write(df, name, note=''):
    df.to_csv(os.path.join(TAB, f'{name}.csv'), index=False)
    with open(os.path.join(TAB, f'{name}.md'), 'w') as f:
        if note:
            f.write(note + '\n\n')
        f.write(df.to_markdown(index=False, floatfmt='.3f'))
        f.write('\n')


# ---------------- Table 1: single models
T1M = [('fm:TimesFM-2.5', 'TimesFM-2.5 (mean head; preregistered point)'),
       ('fm:Chronos-2', 'Chronos-2 (median; preregistered point)'),
       ('fm:Chronos-2 (quantile-average proxy)', 'Chronos-2 quantile-average proxy (post hoc)'),
       ('fm:TimesFM-2.5 (median)', 'TimesFM-2.5 median (post hoc)'),
       ('lgbm:Global', 'LightGBM Global'), ('lgbm:K4', 'LightGBM K4'), ('lgbm:Local', 'LightGBM Local'),
       ('lin:Global', 'Ridge Global'), ('lin:Local', 'Ridge Local'),
       ('nhits:Global#s0', 'N-HiTS Global (seed 0)'), ('nhits:L-ft#s0', 'N-HiTS L-ft (seed 0)'),
       ('lgbm:Global|noT', 'LightGBM Global, no temperature'), ('lin:Global|noT', 'Ridge Global, no temperature'),
       ('snaive:week', 'Seasonal naive (week)'), ('snaive:day', 'Seasonal naive (day)')]
rows = []
for m, lab in T1M:
    r = dict(model=lab)
    for ds in ('london', 'ausgrid'):
        d = sa[(sa.dataset == ds) & (sa.model == m)]
        r[f'{ds} nMSE'] = gm(d.nmse); r[f'{ds} nMAE'] = gm(d.nmae)
        r[f'{ds} nMSE per window'] = ' / '.join(f'{x:.3f}' for x in d.sort_values('window').nmse)
    rows.append(r)
rows.append(dict(model='AdaptV(P0) (reference)', **{f'{ds} nMSE': md[(md.dataset == ds) & (md.pool == 'P0') & (md.method == 'AdaptV')].nmse.iloc[0]
                                                    for ds in ('london', 'ausgrid')},
                 **{f'{ds} nMAE': md[(md.dataset == ds) & (md.pool == 'P0') & (md.method == 'AdaptV')].nmae.iloc[0]
                    for ds in ('london', 'ausgrid')}))
t1 = pd.DataFrame(rows)
for ds in ('london', 'ausgrid'):
    t1[f'{ds} TimesFM vs this [95% CI]'] = ''
for i, (m, _) in enumerate(T1M):
    for ds in ('london', 'ausgrid'):
        if m in ('lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'nhits:Global#s0', 'nhits:L-ft#s0'):
            t1.loc[i, f'{ds} TimesFM vs this [95% CI]'] = ci(f'A/B fm:TimesFM-2.5 vs {m}', ds)
for ds in ('london', 'ausgrid'):
    t1.loc[len(t1) - 1, f'{ds} TimesFM vs this [95% CI]'] = ci('A/B fm:TimesFM-2.5 vs AdaptV(P0)', ds)
write(t1, 'table1_single_models', 'Table 1. Single-model test accuracy (geo-mean over the two windows; nMSE/nMAE normalised by '
      'household training variance / MAD). FMs zero-shot. Ratios < 1 favour TimesFM-2.5. EXPLORATORY.')

# ---------------- Table 2: AdaptV by pool
PL = [('P0', 'Ridge + LightGBM (5)'), ('P3', 'two FMs only (2)'), ('P4', 'P0 + Chronos-2 (6)'), ('P5', 'P0 + TimesFM-2.5 (6)'),
      ('P6', 'P0 + both FMs (7)'), ('P7', 'P0 + N-HiTS (7)'), ('P8', 'P7 + both FMs (9)'),
      ('P0noT', 'P0 without temperature (5)'), ('P6noT', 'P0noT + both FMs (7)')]
CL = {'P3': 'P3 AdaptV(P3) vs AdaptV(P0)', 'P4': 'C AdaptV(P4) vs AdaptV(P0)', 'P5': 'D AdaptV(P5) vs AdaptV(P0)',
      'P6': 'E AdaptV(P6) vs AdaptV(P0)', 'P7': 'AdaptV(P7) vs AdaptV(P0)', 'P8': 'AdaptV(P8) vs AdaptV(P0)',
      'P0noT': 'noT: AdaptV(P0noT) vs AdaptV(P0) [cost of dropping oracle temperature]',
      'P6noT': 'noT: AdaptV(P6noT) vs AdaptV(P0) [oracle-T P0]'}
rows = []
for p, lab in PL:
    r = dict(pool=p, members=lab)
    for ds in ('london', 'ausgrid'):
        d = md[(md.dataset == ds) & (md.pool == p)].set_index('method')
        if 'AdaptV' not in d.index:
            continue
        r[f'{ds} AdaptV nMSE'] = d.loc['AdaptV', 'nmse']
        r[f'{ds} vs AdaptV(P0) [95% CI]'] = ci(CL[p], ds) if p in CL else '1'
        o = 'ORACLE ex-post convex (hh)'
        r[f'{ds} ex-post oracle'] = d.loc[o, 'nmse'] if o in d.index else np.nan
    rows.append(r)
rows.append(dict(pool='G', members='AdaptV(P8) vs AdaptV(P7)', **{f'{ds} vs AdaptV(P0) [95% CI]': ci('G AdaptV(P8) vs AdaptV(P7)', ds)
                                                                for ds in ('london', 'ausgrid')}))
rows.append(dict(pool='noT', members='AdaptV(P6noT) vs AdaptV(P0noT)',
                 **{f'{ds} vs AdaptV(P0) [95% CI]': ci('noT: AdaptV(P6noT) vs AdaptV(P0noT)', ds) for ds in ('london', 'ausgrid')}))
write(pd.DataFrame(rows), 'table2_pools', 'Table 2. AdaptV test nMSE by candidate pool; paired moving-block bootstrap ratio '
      '(block 7, B = 2000) against AdaptV(P0) unless stated in the row. Ex-post oracle = household-wise convex weights fitted '
      'on the test days (unattainable). EXPLORATORY.')

# ---------------- Table 3: combiners
METH = ['two-way global@V7', 'two-way global@V14', 'AdaptV-unreg (Slot-SAP)', 'AdaptV shrink->diag', 'MLPoly-hh', 'MLPoly-slot',
        'BOA-hh', 'BOA-slot', 'Qin-static', 'EW']
rows = []
for p in ('P0', 'P6', 'P8'):
    for ds in ('london', 'ausgrid'):
        d = md[(md.dataset == ds) & (md.pool == p)].set_index('method')
        rows.append(dict(pool=p, dataset=ds, method='AdaptV', nMSE=d.loc['AdaptV', 'nmse'], **{'AdaptV vs method [95% CI]': ''}))
        for m in METH:
            rows.append(dict(pool=p, dataset=ds, method=m, nMSE=d.loc[m, 'nmse'],
                             **{'AdaptV vs method [95% CI]': ci(f'F AdaptV({p}) vs {m}({p})', ds)}))
write(pd.DataFrame(rows), 'table3_combiners', 'Table 3. Combination methods on matched pools. Ratio = nMSE(AdaptV) / '
      'nMSE(method); < 1 favours AdaptV. EXPLORATORY.')

# ---------------- Table 4: complementarity and weights
e = pd.read_csv(os.path.join(TAB, 'diag_error_dependence.csv'))
e = e[e.scope == 'all'].groupby(['dataset', 'a', 'b'])['corr'].mean().reset_index()
w = pd.read_csv(os.path.join(TAB, 'diag_fm_weights.csv'))
rows = []
for ds in ('london', 'ausgrid'):
    for fm in ('Chronos-2', 'TimesFM'):
        x = e[(e.dataset == ds) & ((e.a == fm) | (e.b == fm))].copy()
        x['other'] = np.where(x.a == fm, x.b, x.a)
        for o in ('linG', 'linL', 'gbmG', 'gbmK4', 'gbmL', 'nhG', 'nhL', 'Chronos-2', 'TimesFM'):
            v = x[x.other == o]['corr']
            if len(v):
                rows.append(dict(dataset=ds, fm=fm, other=o, mean_error_corr=float(v.iloc[0])))
t4a = pd.DataFrame(rows).pivot_table(index=['dataset', 'fm'], columns='other', values='mean_error_corr').reset_index()
comp = pd.read_csv(os.path.join(TAB, 'diag_fm_complementarity.csv'))
wt = w[w.weight.isin(['Chronos-2', 'TimesFM', 'total FM'])].groupby(['pool', 'dataset', 'weight'])[
    ['mean', 'hh_mean_q10', 'hh_mean_q50', 'hh_mean_q90', 'share_hs_gt_0.1', 'share_hsd_zero']].mean().reset_index()
write(t4a, 'tableS1_error_correlation', 'Table S1. Mean household test-error correlation between each FM and each other '
      'candidate (both windows averaged). EXPLORATORY.')
write(wt, 'tableS2_fm_weights', 'Table S2. AdaptV weight on the FMs (test days; household means; share of household-slot '
      'cells with weight > 0.1; share of household-slot-days with zero weight). EXPLORATORY.')
comp.to_csv(os.path.join(TAB, 'tableS3_complementarity_raw.csv'), index=False)

# ---------------- Table 5: regularisation, adaptivity, transfer, operational
rows = []
for lab, key in (('AdaptV(P4) vs AdaptV(P0): + Chronos-2', 'C AdaptV(P4) vs AdaptV(P0)'),
                 ('AdaptV(P5) vs AdaptV(P0): + TimesFM-2.5', 'D AdaptV(P5) vs AdaptV(P0)'),
                 ('AdaptV(P6) vs AdaptV(P0): + both FMs', 'E AdaptV(P6) vs AdaptV(P0)'),
                 ('AdaptV(P3) vs AdaptV(P0): FMs only', 'P3 AdaptV(P3) vs AdaptV(P0)'),
                 ('AdaptV(P7) vs AdaptV(P0): + N-HiTS', 'AdaptV(P7) vs AdaptV(P0)'),
                 ('AdaptV(P8) vs AdaptV(P7): + both FMs given N-HiTS', 'G AdaptV(P8) vs AdaptV(P7)'),
                 ('AdaptV(P6q) vs AdaptV(P6) (post hoc: Chronos-2 q-avg instead of median)', 'PH AdaptV(P6q) vs AdaptV(P6)'),
                 ('AdaptV(P6q) vs Chronos-2 q-avg single (post hoc)', 'PH AdaptV(P6q) vs Chronos-2 q-avg single'),
                 ('AdaptV vs unregularised slot risk (P0)', 'F AdaptV(P0) vs AdaptV-unreg (Slot-SAP)(P0)'),
                 ('AdaptV vs unregularised slot risk (P6)', 'F AdaptV(P6) vs AdaptV-unreg (Slot-SAP)(P6)'),
                 ('AdaptV vs unregularised slot risk (P8)', 'F AdaptV(P8) vs AdaptV-unreg (Slot-SAP)(P8)'),
                 ('AdaptV vs fixed V=14 (P0)', 'F AdaptV(P0) vs two-way global@V14(P0)'),
                 ('AdaptV vs fixed V=14 (P6)', 'F AdaptV(P6) vs two-way global@V14(P6)'),
                 ('AdaptV vs fixed V=14 (P8)', 'F AdaptV(P8) vs two-way global@V14(P8)'),
                 ('AdaptV(P6): own (a,b) vs P0 (a,b)', 'transfer: AdaptV(P6) own (a,b) vs P0 (a,b)'),
                 ('AdaptV(P8): own (a,b) vs P0 (a,b)', 'transfer: AdaptV(P8) own (a,b) vs P0 (a,b)'),
                 ('AdaptV(P6) vs best single of P6 in hindsight', 'AdaptV(P6) vs best single of P6 (hindsight ORACLE)'),
                 ('AdaptV(P0) vs best single of P0 in hindsight', 'AdaptV(P0) vs best single of P0 (hindsight ORACLE)'),
                 ('Chronos-2 q-avg (post hoc) vs AdaptV(P6)', 'Chronos-2 q-avg vs AdaptV(P6)'),
                 ('TimesFM-2.5 vs AdaptV(P6)', 'TimesFM-2.5 (mean head) vs AdaptV(P6)'),
                 ('Chronos-2 median vs TimesFM-2.5', 'Chronos-2 vs TimesFM-2.5'),
                 ('Chronos-2 q-avg vs Chronos-2 median (post hoc)', 'Chronos-2 q-avg vs Chronos-2 median'),
                 ('AdaptV(P6noT) vs AdaptV(P0noT)', 'noT: AdaptV(P6noT) vs AdaptV(P0noT)'),
                 ('AdaptV(P0noT) vs AdaptV(P0): cost of no temperature', 'noT: AdaptV(P0noT) vs AdaptV(P0) [cost of dropping oracle temperature]'),
                 ('AdaptV(P6noT) vs AdaptV(P0) (oracle T)', 'noT: AdaptV(P6noT) vs AdaptV(P0) [oracle-T P0]')):
    r = dict(comparison=lab)
    for ds in ('london', 'ausgrid'):
        r[f'{ds} ratio [95% CI]'] = ci(key, ds)
        x = cmp_all[(cmp_all.comparison == key) & (cmp_all.dataset == ds)]
        r[f'{ds} households improved'] = float(x.hh_win_rate.iloc[0]) if len(x) else np.nan
    rows.append(r)
write(pd.DataFrame(rows), 'table4_paired_differences', 'Table 4. Paired differences (ratio of test nMSE, first / second; '
      '< 1 favours the first) with 95 % moving-block bootstrap CIs (block 7 days, B = 2000, dates resampled jointly '
      'across households, geo-mean over the two windows); share of households improved. Includes regularisation, '
      'adaptive window, hyper-parameter transfer, value of combining given the FMs, and the no-temperature setting. '
      'Post-hoc rows are not preregistered. EXPLORATORY.')

# ---------------- Table 5: heterogeneity
h = pd.read_csv(os.path.join(TAB, 'diag_heterogeneity.csv'))
h = h.rename(columns={'mean_ratio': 'geo-mean nMSE ratio', 'share_improved': 'share improved', 'fm_weight': 'mean FM weight'})
write(h, 'table5_heterogeneity', 'Table 5. FM benefit by household subgroup (training-window terciles / lab4 cluster; '
      'both windows pooled, so n counts household-windows): geo-mean household nMSE ratio, share of households improved '
      'and mean total FM weight in the target pool. EXPLORATORY.')

# ---------------- Table 6: UQ (needs uq_main.csv)
uq = os.path.join(TAB, 'uq_main.csv')
if os.path.exists(uq):
    u = pd.read_csv(uq)
    keep = [c for c in ('dataset', 'kind', 'source', 'method', 'level', 'W', 'cover', 'width', 'wink', 'hh_within2',
                        'hh_within5', 'cover_top_d', 'cover_top_d_common', 'cover_top_yhat', 'native') if c in u.columns]
    t6 = u[(u.level == 0.9) & (u.W == 14)][keep]
    num = [c for c in t6.columns if c not in ('dataset', 'kind', 'source', 'method', 'level', 'W', 'native')]
    t6 = t6.groupby([c for c in ('dataset', 'kind', 'source', 'method') if c in t6.columns])[num].mean().reset_index()
    write(t6, 'table6_uq', 'Table 6. 90 % intervals, W = 14, averaged over the two windows: coverage, mean width '
          '(standardised), Winkler score, share of households within ±2 / ±5 pp, coverage on the top-decile disagreement '
          'subset. EXPLORATORY.')

# ---------------- Table 7: compute
c7 = os.path.join(TAB, 'compute_costs.csv')
if os.path.exists(c7):
    c = pd.read_csv(c7)
    c['run_type'] = np.where(c.run.str.contains('_all'), 'full London panel (2 windows)',
                             np.where(c.run.str.contains('_ctx'), 'context 7/14/28 d (4 cells x 3)', 'primary pilot (4 cells)'))
    t7 = c.groupby(['run_type', 'model']).agg(runs=('run', 'size'), households_per_cell=('households', 'max'),
                                              origins=('origins', 'first'), series=('series', 'sum'),
                                              gpu_wall_s=('wall_s', 'sum'), series_per_s=('series_per_s', 'median'),
                                              peak_gpu_gb=('peak_gpu_gb', 'max'), gpu=('gpu', 'first')).reset_index()
    t7['gpu_hours'] = t7.gpu_wall_s / 3600
    jobs = os.path.join(TAB, 'compute_jobs.csv')
    note = ''
    if os.path.exists(jobs):
        j = pd.read_csv(jobs)
        tot = lambda pat: float(j[j.name.str.match(pat)].cpu_core_h.sum())
        note = (f' CPU (allocated core-hours, sacct): rpool evaluation {tot("fm_eval$"):.1f} (pilot + post hoc), full panel '
                f'{tot("fm_evalfull"):.1f} so far; UQ {tot("fm_uq_"):.1f}; everything else < 3. Storage on IBEX: FM caches '
                f'7.4 GB (+ full panel), pool caches 1.3 GB, rpool outputs 5.4 GB, checkpoints 1.4 GB.')
    write(t7, 'table7_compute', 'Table 7. FM inference cost (V100-SXM2-32GB, fp32, batch 256; wall-clock incl. model load). '
          'Peak GPU memory from torch.' + note + ' EXPLORATORY.')

# ---------------- RESULTS_SUMMARY.csv: every paired comparison + headline nMSEs
rs = cmp_all.copy()
rs['kind'] = np.where(rs.get('posthoc', False) == True, 'paired comparison (post hoc)', 'paired comparison')
h = md[md.method.isin(['AdaptV'] + [f'single:{m}' for m in ('fm:Chronos-2', 'fm:TimesFM-2.5', 'lgbm:Global', 'lgbm:K4')])]
h = h.assign(kind='nMSE (geo-mean over windows)', comparison=h.pool + ' ' + h.method, ratio=h.nmse)[['kind', 'comparison', 'dataset', 'ratio']]
out = pd.concat([h, rs[['kind', 'comparison', 'dataset', 'ratio', 'lo', 'hi', 'ratio_w_first', 'ratio_w_second', 'hh_win_rate',
                        'date_win_rate']]]).rename(columns={'ratio': 'value'})
out.insert(0, 'status', 'EXPLORATORY')
out.to_csv(os.path.join(HERE, 'RESULTS_SUMMARY.csv'), index=False)
print('tables written')
