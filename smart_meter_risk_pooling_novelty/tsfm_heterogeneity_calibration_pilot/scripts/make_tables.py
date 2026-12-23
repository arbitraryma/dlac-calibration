"""Tables 1-12 (report/tables/*.md and results/tables/table*.csv) from the aggregated results."""
import glob, os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(HERE, 'results')
OD = os.path.join(HERE, 'report/tables'); os.makedirs(OD, exist_ok=True)
ALIAS = {'M04': 'M00+B', 'M03': 'M01+B', 'M12': 'M09+B', 'M14': 'M11+B', 'M13': 'M10+B'}
DS = ['london', 'ausgrid']


def md(df, name, note=''):
    df.to_csv(os.path.join(R, 'tables', f'{name}.csv'), index=False)
    s = df.to_markdown(index=False, floatfmt='.3f') if hasattr(df, 'to_markdown') else df.to_string(index=False)
    open(os.path.join(OD, f'{name}.md'), 'w').write(s + ('\n\n' + note if note else '') + '\n')


def pooled(role):
    M = pd.read_csv(os.path.join(R, f'tables/{role}_methods.csv'))
    hh = pd.read_csv(os.path.join(R, f'figdata/{role}_hh.csv.gz'))
    g = hh.assign(dev=(hh.cover - hh.level).abs()).groupby(['dataset', 'bb', 'level', 'method'])
    extra = pd.DataFrame(dict(miss_lo=g.miss_lo.mean(), miss_hi=g.miss_hi.mean(), width=g.width.mean(),
                              within5=g.dev.apply(lambda x: (x <= 0.05 + 1e-12).mean()),
                              within2=g.dev.apply(lambda x: (x <= 0.02 + 1e-12).mean()))).reset_index()
    return M.merge(extra, on=['dataset', 'bb', 'level', 'method'], how='left')


def view(P, bbs, meths, lev=0.9, cols=('cover', 'miss_lo', 'miss_hi', 'rmsce', 'within5', 'sce', 'wink', 'width')):
    rows = []
    for ds in DS:
        for bb in bbs:
            for m in meths:
                r = P[(P.dataset == ds) & (P.bb == bb) & (P.level == lev) & (P.method == ALIAS.get(m, m))]
                if r.empty:
                    continue
                r = r.iloc[0]
                d = dict(dataset=ds, backbone=bb, method=m)
                for c in cols:
                    v = r.get(c, np.nan)
                    d[c] = round(v * 100, 2) if c in ('cover', 'miss_lo', 'miss_hi', 'rmsce', 'within5', 'within2', 'sce') \
                        and pd.notna(v) else (round(v, 3) if pd.notna(v) else np.nan)
                rows.append(d)
    return pd.DataFrame(rows)


NOTE = ('Pooled over the 12 held-out cells (6 per dataset). cover / miss / RMSCE / within5 / SCE in %; RMSCE = root mean '
        'squared household coverage error; within5 = share of households within ±5 pp; SCE = max |coverage − nominal| '
        'over disagreement deciles; wink = mean interval (Winkler) score; width = mean width (standardised units).')


def main():
    P = pooled('confirmatory')
    Pd = pooled('dev')
    # 1-2 static
    md(pd.DataFrame([
        ('F01', 'Ridge Global (lin:Global)', 'stage-1 cache; London uses realised temperature', 'all'),
        ('F02', 'Ridge Local', 'stage-1 cache', 'pool only'), ('F03', 'LightGBM Global', 'stage-1 cache', 'all'),
        ('F04', 'LightGBM K4 (cluster)', 'stage-1 cache', 'pool only'), ('F05', 'LightGBM Local', 'stage-1 cache', 'all'),
        ('F06', 'N-HiTS Global, seed 0', 'N-HiTS cache', 'dev only'),
        ('F07a / F07m', 'Chronos-2 quantile-average / median point', 'zero-shot, 84-day context', 'all'),
        ('F08', 'TimesFM-2.5 mean head', 'zero-shot, 84-day context', 'all'),
        ('C2N', 'Chronos-2 native quantiles (21 levels), Track II', '90 %: 0.05/0.95; 80 %: 0.1/0.9', 'all'),
        ('TFN', 'TimesFM-2.5 native deciles, Track II', '80 %: 0.1/0.9 (also used as non-native 90 % base)', 'all'),
        ('AV-P0', 'AdaptV on P0 = {Ridge G, Ridge L, LGBM G, LGBM K4, LGBM L}', 'rpool two-way, V ∈ {3,7,14,28}', 'all'),
        ('AV-P3', 'AdaptV on P3 = {Chronos-2 median, TimesFM-2.5}', '', 'all'),
        ('AV-P6', 'AdaptV on P6 = P0 + both FMs', '', 'all'),
        ('AV-P2 / AV-P7', 'AdaptV on P0 + N-HiTS (G, L-ft) / + both FMs', '', 'dev only')],
        columns=['ID', 'backbone', 'notes', 'cells']), 'table01_backbones')
    al = pd.read_csv(os.path.join(R, 'tables/alignment_checks.csv'))
    md(al[['dataset', 'window', 'role', 'N', 'N_full', 'fm_Z_vs_data_maxabs', 'chronos_val_mse', 'timesfm_val_mse',
           'lgbmG_val_mse', 'chronos_crossing']], 'table02_cells',
       'N = evaluation households (London: the FM pilot\'s 200 stratified households; Ausgrid: all live); N_full = '
       'live households in the stage-1 panel. Validation MSE on the standardised scale.')
    main_m = ['M00', 'M04', 'M01', 'M03', 'M02', 'M05', 'M06', 'M16', 'M07', 'M09', 'M12', 'M10', 'M11', 'M14', 'M15', 'EBq']
    md(view(P, ['C2N', 'TFN'], main_m), 'table03_fm_main', NOTE + ' TimesFM M00/M04 at 90 % use its 80 % pair (no native 90 % pair).')
    md(view(P, ['C2N', 'TFN'], main_m, lev=0.8), 'table03b_fm_main_80', NOTE.replace('held-out cells', 'held-out cells, 80 %'))
    tm = ['M01', 'M03', 'M02', 'M05', 'M06', 'M07', 'M09', 'M12', 'M10', 'M14', 'M15']
    md(view(P, ['F01', 'F03', 'F05', 'F07a', 'F07m', 'F08'], tm), 'table04_point_backbones', NOTE)
    md(view(Pd, ['F06', 'F01', 'F03', 'F05'], tm), 'table04b_dev_nhits', NOTE.replace('the 12 held-out cells (6 per dataset)',
                                                                                    'the 4 development cells (EXPLORATORY)'))
    md(view(P, ['AV-P0', 'AV-P3', 'AV-P6'], tm), 'table05_adaptv', NOTE)
    md(view(Pd, ['AV-P0', 'AV-P2', 'AV-P6', 'AV-P7'], tm), 'table05b_dev_adaptv',
       NOTE.replace('the 12 held-out cells (6 per dataset)', 'the 4 development cells (EXPLORATORY)'))
    ab = ['M01', 'A1', 'A2', 'A3', 'A4', 'A6', 'A7', 'A8', 'Q-d', 'Q-nu', 'Q-nud', 'S-nat', 'S-iqr', 'S-fit', 'M07']
    abB = [x for a in ab for x in (a, a + '+B')]
    md(view(P, ['C2N', 'TFN', 'AV-P6'], abB, cols=('cover', 'rmsce', 'sce', 'wink')), 'table06_layerA_ablation',
       'A0 = M01 (hist scale, unlocalised, global LOO). A1 loc ŷ; A2 fit(hist, d); A3 loc (d, ŷ); A4 fit + loc (d, ŷ); '
       'A6 loc (ν, ŷ); A7 loc (ν, d, ŷ); A8 fit(hist, ν, d) + loc (ν, d, ŷ) = M09 for FM backbones; Q-* = feature CQR; '
       'S-* = Track II scale ablation; "+B" = with Layer B. ' + NOTE)
    pm = ['M01', 'M02', 'PPfix0.25', 'PPfix0.5', 'PPfix0.75', 'PPval', 'M10', 'M15u', 'M09', 'M11', 'M15', 'M15i', 'EBq']
    pmB = [x for a in pm for x in (a, a + '+B')]
    md(view(P, ['C2N', 'TFN', 'AV-P6', 'F03'], pmB, cols=('cover', 'rmsce', 'sce', 'wink')), 'table07_pooling_ablation',
       'Unlocalised: M01 (ρ = 1), M02 (ρ = 0), PPfix, PPval, M10 (PP-n), M15u (HA). With Layer A (M09 states/scale): '
       'M09 (ρ = 1), M11 (PP-n), M15 (HA), M15i (HA-i), EBq (direct quantile shrinkage). ' + NOTE)
    rows = []
    for ds in DS:
        for bb in ['C2N', 'TFN', 'F03', 'F07a', 'AV-P6']:
            for m in ['M00', 'M01', 'M02', 'M05', 'M06', 'M07', 'M09', 'M10', 'M11', 'M15', 'EBq']:
                a = P[(P.dataset == ds) & (P.bb == bb) & (P.level == 0.9) & (P.method == m)]
                b = P[(P.dataset == ds) & (P.bb == bb) & (P.level == 0.9) & (P.method == m + '+B')]
                if a.empty or b.empty:
                    continue
                a, b = a.iloc[0], b.iloc[0]
                rows.append(dict(dataset=ds, backbone=bb, base=m, cover=round(a.cover * 100, 2), cover_B=round(b.cover * 100, 2),
                                 rmsce=round(a.rmsce * 100, 2), rmsce_B=round(b.rmsce * 100, 2), sce=round(a.sce * 100, 2),
                                 sce_B=round(b.sce * 100, 2), IS_ratio_B=round(b.wink / a.wink, 4)))
    md(pd.DataFrame(rows), 'table08_layerB', 'Each base without and with Layer B (η selected on validation; η = 0 allowed). ' + NOTE)
    rows = []
    for ds in DS:
        for nat, pts in (('C2N', ['F07a', 'F07m']), ('TFN', ['F08'])):
            for bb in [nat] + pts:
                for m in ['M00', 'M04', 'M01', 'M03', 'M12', 'M14']:
                    r = P[(P.dataset == ds) & (P.bb == bb) & (P.level == 0.9) & (P.method == ALIAS.get(m, m))]
                    if r.empty:
                        continue
                    r = r.iloc[0]
                    rows.append(dict(dataset=ds, backbone=bb, track='II native' if bb == nat else 'I residual', method=m,
                                     cover=round(r.cover * 100, 2), rmsce=round(r.rmsce * 100, 2), sce=round(r.sce * 100, 2),
                                     wink=round(r.wink, 3), width=round(r.width, 3) if pd.notna(r.width) else np.nan))
    md(pd.DataFrame(rows), 'table09_native_vs_residual', NOTE)
    cf = glob.glob(os.path.join(R, 'cold', '*.csv'))
    if cf:
        C = pd.concat([pd.read_csv(f) for f in cf]); C['dataset'] = C.cell.str.split('_').str[0]
        t = C[C.horizon.isin([7, 28])].groupby(['dataset', 'bb', 'horizon', 'method', 'D'])[['rmsce', 'cover', 'wink']].mean()
        t = t.reset_index()
        t['rmsce'] = (t.rmsce * 100).round(2); t['cover'] = (t.cover * 100).round(2); t['wink'] = t.wink.round(3)
        piv = t.pivot_table(index=['dataset', 'bb', 'horizon', 'method'], columns='D', values='rmsce').reset_index()
        piv.columns = [str(c) if not isinstance(c, str) else c for c in piv.columns]
        md(piv, 'table10_cold_start', f'Target-household RMSCE (%) by own-feedback days D, over the first 7 / all 28 test days; '
           f'{C.cell.nunique()} held-out cells, mean over cells; 30 % targets per cell.')
    S = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(R, 'sim', 'sim_S*.csv'))])
    t = S[(S.level == 0.9)].groupby(['setting', 'N', 'method'])[['rmsce', 'cover', 'wink']].mean().reset_index()
    piv = t[t.N == 200].pivot_table(index='method', columns='setting', values='rmsce') * 100
    piv = piv[['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']].round(2).reset_index()
    md(piv, 'table11_simulation_rmsce', 'Simulation, N = 200, 100 replications, 90 %: RMSCE (%). S1 homogeneous; S2/S3 '
       'moderate/strong scale heterogeneity; S4 clusters; S5 state-dependent variance; S6 skewed; S7 common jump; '
       'S8 individual jumps (20 %); S9 AR(1) + common day shocks; S10 = S3 with 30 % short histories.')
    piv = t[t.N == 200].pivot_table(index='method', columns='setting', values='wink')
    md(piv[['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']].round(3).reset_index(), 'table11b_simulation_is',
       'Simulation, N = 200: mean interval score.')
    piv = t[t.N == 50].pivot_table(index='method', columns='setting', values='rmsce') * 100
    md(piv[['S1', 'S2', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S9', 'S10']].round(2).reset_index(), 'table11c_simulation_rmsce_N50',
       'Simulation, N = 50: RMSCE (%).')
    H = pd.read_csv(os.path.join(R, 'tables/confirmatory_hypotheses.csv'))
    T = pd.read_csv(os.path.join(R, 'tables/confirmatory_tests.csv'))
    md(H.fillna(''), 'table12_hypotheses', 'Basic block-bootstrap CIs (block 7, B = 1,000), Holm within dataset × backbone. '
       'Identical classifications with percentile CIs and with block lengths 3 and 14.')
    pt = T[T.primary].copy()
    for c in ['effect', 'ci_lo_basic', 'ci_hi_basic']:
        pt[c] = np.where(pt.metric == 'wink', (pt[c] - 1) * 100, pt[c] * 100)
    md(pt[['level', 'hyp', 'dataset', 'bb', 'A', 'B', 'metric', 'effect', 'ci_lo_basic', 'ci_hi_basic', 'holm_p_basic', 'met',
           'harm']].round(3), 'table12b_primary_tests',
       'effect: RMSCE / SCE differences A − B in pp; wink = IS ratio − 1 in %. Negative = A better.')
    if os.path.exists(os.path.join(R, 'tables/point_accuracy.csv')):
        pa = pd.read_csv(os.path.join(R, 'tables/point_accuracy.csv'))
        t = pa.groupby(['role', 'dataset', 'bb'])[['nmse', 'mae']].mean().round(4).reset_index()
        md(t, 'table13_point_accuracy', 'Test-day point accuracy, mean over cells (nMSE = MSE / household test variance).')
    print('tables written')


if __name__ == '__main__':
    main()
