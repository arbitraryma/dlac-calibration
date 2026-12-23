"""Recompute the numbers added or changed in the V13 main text from stored results. Usage: python v13_verify_claims.py <analysis dir>"""
import sys, pandas as pd, numpy as np
from pathlib import Path
A = Path(sys.argv[1]); R = Path(__file__).resolve().parents[1] / 'results'
rd = lambda n: pd.concat([pd.read_csv(A / f'{n}_{r}.csv') for r in ('base', 'ptst')])
a, c = rd('arms'), rd('contrasts'); I = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']; D = ['london', 'ausgrid', 'ssen']
bad = 0
def ck(name, got, want, tol):
    global bad
    got, want = np.atleast_1d(got).astype(float), np.atleast_1d(want).astype(float); ok = got.shape == want.shape and (np.abs(got - want) <= tol + 1e-9).all(); bad += not ok
    print('ok ' if ok else 'BAD', name, got.round(3), want)
q = lambda bb, arm, m: np.array([a[(a.lev == .9) & (a.bb == bb) & (a.ds == d) & (a.arm == arm)][m].iloc[0] for d in D])
mm = lambda x: [np.min(x), np.max(x)]
ck('5.3 SCE Global-CP', mm(q('F03', 'M01', 'sce')), [4.7, 8.7], .05); ck('5.3 SCE scale only', mm(q('F03', 'S-fitd', 'sce')), [2.0, 3.4], .05)
g = lambda bb, x, y: -100 * (q(bb, x, 'IS') / q(bb, y, 'IS') - 1)
ck('localisation', mm(g('F03', 'M09', 'S-fitd')), [1.6, 3.2], .05); ck('online step', mm(g('F03', 'M12', 'M09')), [.7, 1.3], .05)
ck('localisation with L2', mm(g('F03', 'M12', 'S-fitd+B')), [1.8, 3.5], .05); ck('width scale', g('F07a', 'S-fitnu', 'M01'), [10.1, 10.1, 3.4], .05)
ck('full L1 Chronos-2', g('F07a', 'M09', 'M01'), [10.7, 12.3, 4.1], .05); ck('S8 second step Chronos-2', mm(g('F07a', 'M09', 'S-fitd')), [3.6, 9.8], .05)
ck('S8 localisation LGBM+P6', mm(np.r_[g('F03', 'M09', 'S-fitd'), g('AV-P6', 'M09', 'S-fitd')]), [1.0, 3.2], .05)
f = pd.read_csv(R / 'fr_compare_base_L7.csv'); f = f[(f.level == .9) & f.group.isin(D)]
z = lambda A_, b: f[(f.A == A_) & (f.B_ == 'M12') & f.bb.isin(b)]
ck('no d, regression IS', mm(100 * (z('D0+B', I[:3]).IS_est - 1)), [1.7, 3.5], .05); ck('no d, regression SCE', mm(100 * z('D0+B', I[:3]).sce_est), [.9, 5.9], .05)
ck('no d, deep IS', mm(100 * (z('D0+B', ['F06', 'F09']).IS_est - 1)), [.4, 3.4], .05)
ck('no d, max TimesFM, Chronos-2, native', [100 * (z('D0+B', [b]).IS_est.max() - 1) for b in ('F08', 'F07a', 'C2N')], [1.8, 1.0, .6], .05)
d0, d2, d4 = (z(k, I + ['C2N', 'TFN']).set_index(['bb', 'group']).IS_est - 1 for k in ('D0+B', 'D2+B', 'D4+B'))
ck('four models within 1%', [(d4.abs() <= .01).sum(), len(d4)], [23, 27], 0); ck('exceptions', mm(100 * d4[d4.abs() > .01]), [1.2, 1.7], .05)
p = [i for i in d0.index if i[0] in I]; ck('share recovered 2, 4', [100 * (1 - d2[p] / d0[p]).median(), 100 * (1 - d4[p] / d0[p]).median()], [40, 67], .5)
dl = f[(f.A == 'D0+B') & (f.B_ == 'M03') & f.bb.isin(I[:3])]; ck('no-d DLAC below GCP+L2, regression', (dl.IS_hi < 1).sum(), 9, 0)
h = pd.read_csv(R / 'figure_05_heterogeneity_v13_data.csv'); h = h[h.panel == 'b'].groupby(['arm', 'ds']).value.median()
for arm, w in (('M01', [10, 24]), ('M09', [15, 33]), ('M03', [5, 7]), ('M12', [3, 3])): ck('share >3pp ' + arm, mm(h[arm]), w, .55)
v = pd.read_csv(R / 'v11_boot_check.csv'); w = v.mbb_hi - v.mbb_lo; x = v[(v.group == 'ausgrid') & (v.bb == 'F03')].iloc[0]; y = v[(v.group == 'ausgrid') & (v.bb == 'F05')].iloc[0]
ck('Ausgrid LGBM CIs', x[['est', 'mbb_lo', 'mbb_hi', 'twoway_lo', 'twoway_hi', 't_lo', 't_hi']], [.916, .909, .922, .908, .924, .900, .936], .0006)
ck('Ausgrid Local range', y[['win_min', 'win_max']], [.890, 1.005], .0006); ck('widths', [((v.twoway_hi - v.twoway_lo) / w).max(), ((v.t_hi - v.t_lo) / w).max(), ((v.t_hi - v.t_lo) / w).median()], [2.7, 9.3, 3.1], .05)
ck('all below one', [(v.t_hi < 1).sum(), (v.twoway_hi < 1).sum(), (v.circular_hi < 1).sum(), len(v)], [18] * 4, 0)
r = pd.read_csv(R / 'v13_rmsce_comparators.csv').pivot_table(index=['lev', 'ds', 'bb'], columns='arm', values='rmsce').loc[.9]
med = lambda m: [(r.loc[d].M12 - r.loc[d][m]).median() for d in D]
o = -np.array([med(m) for m in ('M05', 'AgACI', 'M06', 'PID-SC')]); ck('online RMSCE', mm(o), [.01, .89], .005); ck('CC+L2 RMSCE', max(np.abs(med('CC+B'))), .14, .005)
s = c[(c.lev == .9) & c.bb.isin(I) & (c.arm == 'M12') & c.ref.isin(['M05', 'AgACI', 'M06', 'PID-SC'])].groupby(['ref', 'ds']); ck('online SCE', mm(-s.sce.median()), [.9, 5.6], .05); ck('online IS', mm(100 * (1 - s.IS.median())), [4, 22], .55)
n = lambda x, y: c[(c.lev == .9) & c.bb.isin(I) & c.ds.isin(D) & (c.arm == x) & (c.ref == y)]
k, l = n('M12', 'M03'), n('M09', 'M01'); ck('S5 counts', [(k.rmsce < 0).sum(), (k.rmsce_phi < 0).sum(), (k.rmsce_hi < 0).sum(), (l.rmsce > 0).sum(), (l.rmsce_lo > 0).sum(), (l.rmsce_plo > 0).sum()], [21, 21, 11, 17, 18, 10], 0)
cv = a[(a.lev == .9) & a.bb.isin(I) & a.ds.isin(D) & a.arm.isin(['M01', 'M03', 'M09', 'M05', 'AgACI', 'M06', 'PID-SC', 'M07', 'CC', 'CC+B', 'M12'])]['cov']; print('max population deviation', (cv - 90).abs().max())
t = pd.read_csv(R / 'v13_sim_occupancy.csv').groupby('method').mean(); ck('sim fifths', t.loc['Global-CP + L1', [f'cov_fifth{i}' for i in range(1, 6)]], [85.9, 87.3, 89.5, 92.1, 95.2], .055)
print('FAILURES', bad); sys.exit(bad > 0)
