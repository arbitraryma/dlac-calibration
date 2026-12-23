"""PRELIMINARY, DESCRIPTIVE tables for the SSEN external validation from the tasks completed so far.

Reads the aggregator output fv_{metrics,compare}_ext_prelim.csv (fv_aggregate.py --groups ssen --levels 0.9,0.8
--B 1000 --strata 0 --tag ext_prelim; same metrics, block bootstrap (L = 7, basic CIs) and pairing as the frozen
protocol, but B = 1000 instead of 2000 and incomplete groups). No decision rule (E1-E6) is evaluated here and nothing
is selected or tuned from these numbers. -> final_validation/results/prelim_ext/PRELIM_EXT_TABLES.md
"""
import os
import sys
import numpy as np
import pandas as pd

D = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results', 'prelim_ext')
M = pd.read_csv(os.path.join(D, 'fv_metrics_ext_prelim.csv'))
C = pd.read_csv(os.path.join(D, 'fv_compare_ext_prelim.csv'))
PT = os.path.join(D, 'fv_point_ext.csv')
PRIMARY = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'AV-P0', 'AV-P6']
SECOND = ['F07m', 'AV-P3', 'AV-P2', 'AV-P7']
TRACK2 = ['C2N', 'TFN']
ALL = PRIMARY + SECOND + TRACK2
LEVELS = [0.9, 0.8]
NCELL = 5
out = []


def pp(x):
    return f'{100 * x:.2f}'


def cstat(n):
    return 'complete' if n == NCELL else f'INCOMPLETE ({n}/{NCELL})'


def md(df):
    cols = list(df.columns)
    s = '| ' + ' | '.join(cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n'
    for _, r in df.iterrows():
        s += '| ' + ' | '.join(str(r[c]) for c in cols) + ' |\n'
    return s


def get(bb, lev, meth):
    r = M[(M.bb == bb) & (M.level == lev) & (M.method == meth)]
    return None if r.empty else r.iloc[0]


def ci(r, met, scale=100, ratio=False):
    est, lo, hi = r[f'{met}_est'], r[f'{met}_lo'], r[f'{met}_hi']
    flag = '' if lo <= est <= hi else ' †'
    if ratio:
        return f'{est:.3f} [{lo:.3f}, {hi:.3f}]{flag}'
    return f'{scale * est:+.2f} [{scale * lo:+.2f}, {scale * hi:+.2f}]{flag}'


def cmp(bb, lev, a, b):
    r = C[(C.bb == bb) & (C.level == lev) & (C.A == a) & (C.B_ == b)]
    return None if r.empty else r.iloc[0]


# ---------------------------------------------------------------- T0 completeness
rows = []
for bb in ALL:
    for lev in LEVELS:
        g = M[(M.bb == bb) & (M.level == lev)]
        core = g[g.method == 'M12']
        n = int(core.n_cells.iloc[0]) if len(core) else 0
        ab = g[g.method == 'L-yud+B']
        rows.append({'backbone': bb, 'set': 'primary' if bb in PRIMARY else 'Track II' if bb in TRACK2 else 'secondary',
                     'level': lev, 'cells (core methods)': f'{n}/{NCELL}',
                     'missing cells': ' '.join(sorted({f'ssen_w{w}' for w in (0, 1, 3, 4, 5)} - set(core.cells.iloc[0].split()))) if n else 'all',
                     'disagreement ablation': f'{int(ab.n_cells.iloc[0])}/{NCELL}' if len(ab) else 'not in design',
                     'status': cstat(n)})
T0 = pd.DataFrame(rows)
out.append('## T0. Completeness of the preliminary aggregation\n\nCore methods = every non-ablation method '
           '(M00-M14, ACI, AgACI, PID, CQR, CC). The disagreement ablation is run only at the 90 % level for the '
           'backbones listed in the frozen design. A group marked INCOMPLETE is averaged over fewer cells and is not '
           'comparable with the final 5-cell figure.\n\n' + md(T0))

# ---------------------------------------------------------------- T1 four-arm ablation, absolute metrics
rows = []
for lev in LEVELS:
    for bb in PRIMARY + SECOND + TRACK2:
        for meth, lab in (('M01', 'M01 global'), ('M09', 'M09 = A'), ('M03', 'M03 = B'), ('M12', 'M12 = A+B')):
            r = get(bb, lev, meth)
            if r is None:
                continue
            rows.append({'level': lev, 'backbone': bb, 'method': lab, 'cells': int(r.n_cells), 'coverage %': pp(r['cov']),
                         'RMSCE pp': pp(r.rmsce), 'SCE_max pp': pp(r.sce), 'IS': f'{r.IS:.3f}', 'width': f'{r.width:.3f}'})
T1 = pd.DataFrame(rows)
out.append('## T1. Four-arm ablation (M01 / M09 / M03 / M12): absolute metrics\n\nCoverage, household RMSCE '
           '(root mean squared household coverage error) and SCE_max (largest absolute coverage error over forecast-'
           'time disagreement deciles) in percentage points; interval score (IS) and mean width in standardised '
           'load units (per-meter z-scale). Pooled over the available SSEN cells.\n\n' + md(T1))

# ---------------------------------------------------------------- T2 four-arm ablation, paired effects
pairs = [('M09', 'M01', 'A alone'), ('M03', 'M01', 'B alone'), ('M12', 'M09', 'B on top of A'),
         ('M12', 'M03', 'A on top of B'), ('M12', 'M01', 'A+B vs global')]
rows = []
for lev in LEVELS:
    for bb in ALL:
        for a, b, lab in pairs:
            r = cmp(bb, lev, a, b)
            if r is None:
                continue
            rows.append({'level': lev, 'backbone': bb, 'contrast': f'{a} vs {b} ({lab})', 'cells': int(r.n_cells),
                         'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True),
                         'width ratio': ci(r, 'width', ratio=True)})
T2 = pd.DataFrame(rows)
out.append('## T2. Four-arm ablation: paired effects (A minus B; ratios A/B)\n\nEstimate [95 % basic block-'
           'bootstrap CI, B = 1000, day blocks L = 7]. † = the basic CI does not contain the point estimate '
           '(resampling bias; see the inference audit). Negative dRMSCE / dSCE and ratios < 1 favour the first method.'
           '\n\n' + md(T2))

# ---------------------------------------------------------------- T3 M12 vs online / adaptive / CQR baselines
base = [('M05', 'ACI'), ('AgACI', 'AgACI'), ('M06', 'Conformal PID (P+I)'), ('PID-SC', 'Conformal PID + scorecaster'),
        ('M07', 'CQR'), ('CC+B', 'cond. conformal + B'), ('CC', 'cond. conformal')]
rows = []
for lev in LEVELS:
    for bb in ALL:
        for b, lab in base:
            r = cmp(bb, lev, 'M12', b)
            if r is None:
                continue
            rows.append({'level': lev, 'backbone': bb, 'baseline': f'{b} ({lab})', 'cells': int(r.n_cells),
                         'cov base %': pp(r.cov_B), 'cov M12 %': pp(r.cov_A),
                         'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True),
                         'width ratio': ci(r, 'width', ratio=True)})
T3 = pd.DataFrame(rows)
out.append('## T3. M12 versus ACI, AgACI, Conformal PID and CQR (and conditional conformal)\n\nM12 minus baseline; '
           'IS / width ratio M12 / baseline. Same bootstrap as T2.\n\n' + md(T3))

# ---------------------------------------------------------------- T3s summary across primary set
rows = []
for lev in LEVELS:
    for b, lab in [('M03', 'M03 (global + B)'), ('M01', 'M01 (global)')] + base + [('M09', 'M09 (A only)')]:
        g = C[(C.level == lev) & (C.A == 'M12') & (C.B_ == b) & C.bb.isin(PRIMARY)]
        if g.empty:
            continue
        rows.append({'level': lev, 'M12 vs': lab, 'backbones': len(g),
                     'complete (5/5)': int((g.n_cells == NCELL).sum()),
                     'median IS ratio': f'{g.IS_est.median():.3f}', 'range IS ratio': f'{g.IS_est.min():.3f}-{g.IS_est.max():.3f}',
                     'median dRMSCE pp': f'{100 * g.rmsce_est.median():+.2f}', 'median dSCE_max pp': f'{100 * g.sce_est.median():+.2f}',
                     'IS CI upper < 1': int((g.IS_hi < 1).sum()), 'IS CI lower > 1': int((g.IS_lo > 1).sum()),
                     'RMSCE CI lower > 0': int((g.rmsce_lo > 0).sum())})
T3s = pd.DataFrame(rows)
out.append('## T3s. Summary across the 8 primary Track I backbones (descriptive counts, no Holm, no decision rule)'
           '\n\n' + md(T3s))

# ---------------------------------------------------------------- T4 native FM intervals vs calibrated
rows = []
for bb in TRACK2:
    for lev in LEVELS:
        for meth, lab in (('M00', 'native FM quantiles'), ('M04', 'native + B'), ('M01', 'global conformal'),
                          ('M03', 'global + B'), ('M09', 'A'), ('M12', 'A + B'), ('M14', 'full (M14)')):
            r = get(bb, lev, meth)
            if r is None:
                continue
            note = ''
            if meth in ('M00', 'M04'):
                note = {('C2N', 0.9): 'native 0.05-0.95', ('C2N', 0.8): 'native 0.1-0.9',
                        ('TFN', 0.8): 'native 0.1-0.9 (TimesFM native 80 %)',
                        ('TFN', 0.9): 'NOT a 90 % interval: TimesFM has no 0.05/0.95 head, this is the 0.1-0.9 pair'}[(bb, lev)]
            rows.append({'backbone': bb, 'nominal': lev, 'method': f'{meth} ({lab})', 'cells': int(r.n_cells),
                         'coverage %': pp(r['cov']), 'miss lo %': pp(r.miss_lo), 'miss hi %': pp(r.miss_hi),
                         'RMSCE pp': pp(r.rmsce), 'SCE_max pp': pp(r.sce), 'IS': f'{r.IS:.3f}', 'width': f'{r.width:.3f}',
                         'note': note})
T4 = pd.DataFrame(rows)
rows = []
for bb in TRACK2:
    for lev in LEVELS:
        for a, b in (('M04', 'M00'), ('M12', 'M00'), ('M12', 'M04'), ('M03', 'M04'), ('M12', 'M03')):
            r = cmp(bb, lev, a, b)
            if r is None and b == 'M00':
                continue
            if r is None:
                continue
            rows.append({'backbone': bb, 'nominal': lev, 'contrast': f'{a} vs {b}', 'cells': int(r.n_cells),
                         'dcov pp': ci(r, 'cov'), 'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'),
                         'IS ratio': ci(r, 'IS', ratio=True), 'width ratio': ci(r, 'width', ratio=True)})
T4b = pd.DataFrame(rows)
out.append('## T4. Native foundation-model intervals versus calibrated intervals (Track II, matched nominal level)'
           '\n\n' + md(T4) + '\n### T4b. Paired contrasts (where computed by the aggregator)\n\n' +
           (md(T4b) if len(T4b) else '_The aggregator computes M04 vs M00, M12 vs M04 and M03 vs M04; M12 vs M00 is '
                                     'read from T4._\n'))

# ---------------------------------------------------------------- T5 disagreement ablation
abl = [('L-u+B', 'A1+B', 'u (scale) vs level only'), ('L-d+B', 'L-u+B', 'd vs u'),
       ('L-yd+B', 'A1+B', 'add d to level'), ('L-yud+B', 'L-yu+B', 'add d to (level, u)'),
       ('L-nud+B', 'L-nu+B', 'add d to nu'), ('L-yunud+B', 'L-yunu+B', 'add d to (level, u, nu)'),
       ('M12', 'L-yu+B', 'M12 vs no-d localisation'), ('S-fitd+B', 'M03', 'fitted-scale d vs global+B'),
       ('L-yud', 'L-yu', 'add d, no Layer B')]
rows = []
for bb in ALL:
    for a, b, lab in abl:
        r = cmp(bb, 0.9, a, b)
        if r is None:
            continue
        rows.append({'backbone': bb, 'contrast': f'{a} vs {b}', 'meaning': lab, 'cells': int(r.n_cells),
                     'dRMSCE pp': ci(r, 'rmsce'), 'dSCE_max pp': ci(r, 'sce'), 'IS ratio': ci(r, 'IS', ratio=True)})
T5 = pd.DataFrame(rows)
rows = []
for a, b, lab in abl:
    g = C[(C.level == 0.9) & (C.A == a) & (C.B_ == b)]
    if g.empty:
        continue
    rows.append({'contrast': f'{a} vs {b}', 'meaning': lab, 'backbones': len(g), 'complete': int((g.n_cells == NCELL).sum()),
                 'median dRMSCE pp': f'{100 * g.rmsce_est.median():+.2f}', 'median dSCE_max pp': f'{100 * g.sce_est.median():+.2f}',
                 'median IS ratio': f'{g.IS_est.median():.4f}', 'IS CI upper < 1': int((g.IS_hi < 1).sum()),
                 'IS CI lower > 1': int((g.IS_lo > 1).sum()), 'SCE CI upper < 0': int((g.sce_hi < 0).sum())})
T5s = pd.DataFrame(rows)
out.append('## T5. Disagreement (d) ablation, 90 % level\n\nL-* = Layer A localised on the listed state only '
           '(y = point-forecast level, u = scale, d = FM disagreement, nu = native FM spread); +B = with Layer B. '
           'A1 = level-only localisation.\n\n### T5s. Summary across backbones\n\n' + md(T5s) + '\n### T5 detail\n\n' + md(T5))

# ---------------------------------------------------------------- T6 point accuracy
if os.path.exists(PT):
    P = pd.read_csv(PT)
    g = P.groupby('bb').agg(cells=('window', 'nunique'), nMSE=('nmse', 'mean'), MSE=('mse', 'mean'), MAE=('mae', 'mean')).reset_index()
    g = g[g.bb.isin(ALL + ['F02', 'F04'])].sort_values('nMSE')
    for k in ('nMSE', 'MSE', 'MAE'):
        g[k] = g[k].map(lambda v: f'{v:.4f}')
    out.append('## T6. Point-forecast accuracy on SSEN test days (standardised per-meter load; mean over cells)\n\n'
               'nMSE = per-feeder MSE / per-feeder test variance, averaged. Point forecasts do not depend on the '
               'calibration method, so this table is complete for every backbone.\n\n' + md(g))
else:
    out.append('## T6. Point-forecast accuracy\n\n_Not yet computed._\n')

hdr = ('# PRELIMINARY descriptive SSEN external-validation tables\n\n'
       'Status: preliminary, descriptive. Built from the completed SSEN tasks; some 90 % groups are incomplete '
       '(T0). The frozen protocol (EXTERNAL_VALIDATION_PROTOCOL.md, incl. amendment A1) is unchanged: no decision '
       'rule E1-E6 is evaluated here, B = 1000 (protocol: 2000), no Holm adjustment is reported, and no '
       'hyperparameter, threshold or design choice was made from these numbers. The final 5-cell, B = 2000 '
       'aggregation supersedes every number below.\n\n')
with open(os.path.join(D, 'PRELIM_EXT_TABLES.md'), 'w') as f:
    f.write(hdr + '\n'.join(out))
for nm, df in (('T0', T0), ('T1', T1), ('T2', T2), ('T3', T3), ('T3s', T3s), ('T4', T4), ('T4b', T4b), ('T5', T5), ('T5s', T5s)):
    df.to_csv(os.path.join(D, f'prelim_ext_{nm}.csv'), index=False)
print('wrote', D)
