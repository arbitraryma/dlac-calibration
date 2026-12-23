"""v12: recompute the headline statements of the paper from the stored results, naming the comparator of each.
Reads stored CSVs only; nothing is re-run. Run: python final_revision/scripts/v12_verify_claims.py"""
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]
A = ROOT / 'applied_energy_revision' / 'results' / 'analysis'
R = ROOT / 'final_revision' / 'results'
BB = ['F01', 'F03', 'F05', 'F06', 'F09', 'F07a', 'F08']
rd = lambda n: pd.concat([pd.read_csv(A / f'{n}_{r}.csv') for r in ('base', 'ptst')], ignore_index=True)
arms, con = rd('arms'), rd('contrasts')
rng = lambda x, n=2: f'{x.min():.{n}f} to {x.max():.{n}f} (n={len(x)})'
IDX = ['ds', 'bb']
for lev in (0.9, 0.8):
    a = arms[(arms.lev == lev) & arms.bb.isin(BB)]
    c = con[(con.lev == lev) & con.bb.isin(BB)]
    m = {k: a[a.arm == k].set_index(IDX).sort_index() for k in ('M01', 'M03', 'M09', 'M12')}
    P = lambda arm, ref: c[(c.arm == arm) & (c.ref == ref)].set_index(IDX).sort_index()
    print(f'\n=== {lev:.0%}, point-forecast backbones x data sets ===')
    for ref, nm in (('M01', 'Global-CP'), ('M03', 'Global-CP + L2')):
        d = P('M12', ref); ch = 100 * (1 - d.IS)
        print(f'DLAC vs {nm}: IS reduction % {rng(ch)}; upper CI limit < 1 in {(d.IS_hi < 1).sum()}/{len(d)}; '
              f'RMSCE lower {(d.rmsce < 0).sum()}, SCE lower {(d.sce < 0).sum()}')
        print('   by data set', {k: f'{g.min():.1f}-{g.max():.1f}, median {g.median():.1f}' for k, g in ch.groupby('ds')})
    for arm, nm in (('M01', 'Global-CP'), ('M09', 'L1'), ('M03', 'L2'), ('M12', 'DLAC')):
        print(f'{nm}: cov {rng(m[arm]["cov"], 1)} RMSCE {rng(m[arm].rmsce)} SCE {rng(m[arm].sce)}')
    d = P('M09', 'M01')
    print('L1 vs Global-CP: IS %', rng(100 * (1 - d.IS)), '| dRMSCE', rng(d.rmsce), 'raised', (d.rmsce > 0).sum(),
          '| significantly raised', (d.rmsce_plo > 0).sum(), '| dSCE', rng(d.sce))
    print('   dRMSCE > 0:', d[d.rmsce > 0].groupby('ds').size().to_dict())
    d = P('M03', 'M01'); print('L2 vs Global-CP: IS %', rng(100 * (1 - d.IS)), '| dRMSCE', rng(d.rmsce), '| dSCE', rng(d.sce))
    d = P('M12', 'M09'); print('DLAC vs L1: IS %', rng(100 * (1 - d.IS)), '| dRMSCE', rng(d.rmsce), '| dSCE', rng(d.sce),
                               '| SCE higher in', (d.sce > 0).sum())
    fm = [('london', b) for b in ('F07a', 'F08')] + [('ausgrid', b) for b in ('F07a', 'F08')] + [('ssen', b) for b in ('F07a', 'F08')]
    print('FM point: SCE Global-CP', rng(m['M01'].loc[fm].sce), '| Global-CP+L2', rng(m['M03'].loc[fm].sce), '| DLAC', rng(m['M12'].loc[fm].sce))
n = arms[(arms.bb == 'C2N') & (arms.lev == 0.9)].pivot(index='ds', columns='arm', values=['IS', 'rmsce', 'sce'])
print('\nnative Chronos-2, 90%\n', n.loc[:, (slice(None), ['M00', 'M01', 'M03', 'M12'])].round(3).to_string())
a9 = arms[arms.lev == 0.9]
best = a9[(a9.bb == 'F07a') & (a9.arm == 'M12')].set_index('ds').IS
nat = a9[(a9.bb == 'C2N') & (a9.arm == 'M01')].set_index('ds').IS
print('Chronos-2 point + DLAC vs native + Global-CP, IS %:', (100 * (best / nat - 1)).round(2).to_dict())
f = pd.read_csv(A / 'contrasts_full.csv'); f = f[(f.arm == 'M12') & f.bb.isin(BB) & (f.lev == 0.9)]
print('\nfull London, DLAC\n', f[f.ref.isin(['M01', 'M03'])][['bb', 'ref', 'n_units', 'IS', 'IS_lo', 'IS_hi', 'rmsce', 'sce']].round(3).to_string())
s = pd.read_csv(R / 'sim_results.csv')
print('\nsimulation\n', s[['scenario', 'method', 'rmsce_mean', 'rmsce_std', 'sce_mean', 'IS_mean']].round(3).to_string())
r = pd.read_csv(R / 'sim_replications.csv'); r = r[r.scenario.str.startswith('S4')].pivot(index='rep', columns='method', values=['rmsce', 'IS'])
print('S4 replications in which DLAC has the lowest RMSCE / IS:', *[(r[k].idxmin(axis=1) == 'DLAC').sum() for k in ('rmsce', 'IS')], 'of', len(r))
