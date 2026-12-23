"""Population and representativeness (protocol §2, §10; tables T01, T20; RQ7).

Per confirmatory window:
  * T01: households in the data file, eligible (live_mask), excluded, original subset size;
  * household descriptors (training period unless stated): mean and SD of load (kWh), peak share (17:00-20:00
    energy share), daily-profile and weekly-profile correlation with the population mean profile, share of zero
    readings, K4 cluster label; forecast-time quantities on validation days 0-27: residual scale mean|e| and mean
    disagreement d (config B singles); test nMSE per backbone (config A and B singles);
  * 200 subset vs full population: means, medians, standardised mean difference (SMD), KS statistic, and the
    percentile of the subset mean within 1,000 random 200-household subsets (seed 20261210) = is the original
    subset unusual?
  * FM reproducibility: Chronos-2 / TimesFM errors for the 200 households from the 200-household inference vs the
    full-panel inference (GPU batch composition differs).
  python full_london_validation/scripts/flv_population.py -> results/tables/{population.csv, hh_descriptors.csv.gz,
         representativeness.csv, fm_repro_200_vs_full.csv}
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

FLV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(FLV)
NOV = os.path.dirname(HERE)
OLD = os.path.join(NOV, 'foundation_model_adaptive_combination_pilot')
IBEX_RUN = os.path.join(os.path.dirname(NOV), 'ibex_run')
sys.path.insert(0, os.path.join(OLD, 'scripts')); sys.path.insert(0, IBEX_RUN)
import fm_infer as F  # noqa: E402
from common import load_config, load, test_days, live_mask  # noqa: E402
CONF = [0, 1, 3, 4, 5, 7]
DAY = 48
BBS = {'F01': 'lin:Global', 'F03': 'lgbm:Global', 'F05': 'lgbm:Local', 'F07a': 'fm:Chronos-2 (quantile-average proxy)',
       'F07m': 'fm:Chronos-2', 'F08': 'fm:TimesFM-2.5'}
P6 = ['lin:Global', 'lin:Local', 'lgbm:Global', 'lgbm:K4', 'lgbm:Local', 'fm:Chronos-2', 'fm:TimesFM-2.5']


def main():
    od = os.path.join(FLV, 'results', 'tables'); os.makedirs(od, exist_ok=True)
    cfg = load_config(os.path.join(IBEX_RUN, 'config.yaml'))
    dc = cfg['datasets']['london']
    cwd = os.getcwd(); os.chdir(IBEX_RUN)
    Yall, ids_all, *_ = load(dc['npz'], dc['temp'], dc['hol'])
    os.chdir(cwd)
    pop, desc, rep, fmr = [], [], [], []
    rng = np.random.default_rng(20261210)
    for w in CONF:
        d = F.window_data('london', w, 'all')
        ids = np.array([str(x) for x in d['ids']])
        Y, v0, tr0 = d['Y'], d['v0'], d['tr0']
        sub = pd.read_csv(os.path.join(HERE, f'results/households/london_w{w}.csv')).id.astype(str).values
        ins = np.isin(ids, sub)
        W = cfg['windows']; ts = d['td'] * DAY; c1 = ts + W['test_days'] * DAY
        raw_window = Yall[:, tr0:c1]
        pop.append(dict(window=w, td=int(d['td']), households_in_file=len(ids_all),
                        households_with_any_data=int((np.nanstd(raw_window, 1) > 0).sum()),
                        eligible=len(ids), excluded_by_live_mask=len(ids_all) - len(ids),
                        original_subset=int(ins.sum()),
                        first_test_date=str((pd.Timestamp(str(d['t0'])[:10]) + pd.Timedelta(days=int(d['td']))).date())))
        tr = Y[:, tr0:v0]
        nd = tr.shape[1] // DAY
        prof = tr[:, :nd * DAY].reshape(len(Y), nd, DAY).mean(1)
        pm = prof.mean(0)
        dayk = tr[:, :nd * DAY].reshape(len(Y), nd, DAY).sum(2)
        wk = np.stack([dayk[:, j::7].mean(1) for j in range(7)], 1)
        wm = wk.mean(0)
        cor = lambda A, m: np.array([np.corrcoef(a, m)[0, 1] if a.std() > 0 else np.nan for a in A])
        f = dict(mean_kwh=tr.mean(1), sd_kwh=tr.std(1), peak_share=prof[:, 34:40].sum(1) / prof.sum(1),
                 daily_profile_corr=cor(prof, pm), weekly_profile_corr=cor(wk, wm), zero_share=(tr == 0).mean(1))
        for mode in ('B', 'A'):
            sg = np.load(os.path.join(FLV, 'results', f'cfg{mode}', 'cache_pools', f'singles_london_w{w}.npz'),
                         allow_pickle=True)
            assert (np.array([str(x) for x in sg['ids']]) == ids).all()
            names = [str(x) for x in sg['names']]
            E = sg['E']
            tv = sg['tvar'].astype(float)
            for b, nm in BBS.items():
                if mode == 'A' and nm.startswith('fm:'):
                    continue
                e = E[:, :, names.index(nm)].astype(float)
                f[f'nmse_{b}' + ('' if nm.startswith('fm:') else f'_{mode}')] = (e[:, 28 * DAY:] ** 2).mean(1) / tv
            if mode == 'B':
                f['resid_scale_F03_val'] = np.abs(E[:, :28 * DAY, names.index('lgbm:Global')]).mean(1)
                f['disagreement_val'] = np.stack([E[:, :28 * DAY, names.index(n)] for n in P6], -1).std(-1).mean(1)
                lab4 = sg['lab4'].astype(int)
        df = pd.DataFrame(f); df.insert(0, 'id', ids); df.insert(0, 'window', w); df['in_subset'] = ins
        df['cluster_k4'] = lab4
        desc.append(df)
        for col in [c for c in df.columns if c not in ('id', 'window', 'in_subset', 'cluster_k4')]:
            x = df[col].values.astype(float)
            a, b = x[ins], x
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            null = np.array([np.nanmean(x[rng.choice(len(x), 200, replace=False)]) for _ in range(1000)])
            rep.append(dict(window=w, variable=col, mean_subset=a.mean(), mean_full=b.mean(),
                            median_subset=np.median(a), median_full=np.median(b),
                            smd=(a.mean() - b.mean()) / b.std(), ks=ks_2samp(a, b).statistic,
                            ks_p=ks_2samp(a, b).pvalue, pct_among_random_200=float((null < a.mean()).mean())))
        for k in range(4):
            rep.append(dict(window=w, variable=f'cluster_k4_share_{k}', mean_subset=(lab4[ins] == k).mean(),
                            mean_full=(lab4 == k).mean()))
        # profile of the subset mean vs the population mean
        rep.append(dict(window=w, variable='mean_daily_profile_corr_subset_vs_full',
                        mean_subset=float(np.corrcoef(prof[ins].mean(0), pm)[0, 1]), mean_full=1.0))
        for m in ('chronos2', 'timesfm25'):
            a = np.load(os.path.join(HERE, 'results/fm_raw', f'{m}_london_w{w}_pilot.npz'), allow_pickle=True)
            b = np.load(os.path.join(FLV, 'results/fm_raw', f'{m}_london_w{w}_all.npz'), allow_pickle=True)
            pid = np.array([str(x) for x in a['ids']])
            pos = {k: i for i, k in enumerate(ids)}
            r = np.array([pos[k] for k in pid])
            for key in ('E', 'Zq'):
                x, y = a[key].astype(float), b[key][r].astype(float)
                fmr.append(dict(window=w, model=m, key=key, n=len(pid), max_abs=float(np.abs(x - y).max()),
                                mean_abs=float(np.abs(x - y).mean()), rms_value=float(np.sqrt((y ** 2).mean())),
                                identical=bool((x == y).all())))
            fmr.append(dict(window=w, model=m, key='test_mse_200_cache', n=len(pid),
                            max_abs=float((a['E'][:, 28 * DAY:].astype(float) ** 2).mean()),
                            mean_abs=float((b['E'][r][:, 28 * DAY:].astype(float) ** 2).mean())))
        print('window', w, 'done', flush=True)
    pd.DataFrame(pop).to_csv(os.path.join(od, 'population.csv'), index=False)
    pd.concat(desc).to_csv(os.path.join(od, 'hh_descriptors.csv.gz'), index=False)
    pd.DataFrame(rep).to_csv(os.path.join(od, 'representativeness.csv'), index=False)
    pd.DataFrame(fmr).to_csv(os.path.join(od, 'fm_repro_200_vs_full.csv'), index=False)
    print(pd.DataFrame(pop).to_string()); print(pd.DataFrame(fmr).to_string())


if __name__ == '__main__':
    main()
