"""Aggregate risk-level simulation results -> results/tables/sim_*.csv.
  python scripts/summarize_sim.py [--sim results/sim]"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument('--sim', default='results/sim')
ap.add_argument('--out', default='results/tables')
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
rows, rec = [], []
for fp in sorted(glob.glob(os.path.join(a.sim, '*.json'))):
    cfg = os.path.basename(fp)[:-5]
    d = json.load(open(fp))
    reps = [k for k in d if not k.startswith('_')]
    for rep in reps:
        ref = d[rep].get('slot_sap:fixed')
        for m, x in d[rep].items():
            r = dict(config=cfg, rep=int(rep), method=m, **{k: v for k, v in x.items() if k != 'excess_by_day'})
            r['excess_vs_slotsap'] = x['excess'] / ref['excess'] if ref else np.nan
            rows.append(r)
            if 'dgp5' in cfg:
                ex = np.array(x['excess_by_day'])               # evaluation days 0..27, change on day 7
                pre = ex[:7].mean()
                post = ex[7:]
                thr = pre + 0.1 * (post.max() - pre)
                rt = int(np.argmax(post <= thr)) if (post <= thr).any() else len(post)
                rec.append(dict(config=cfg, rep=int(rep), method=m, pre=pre, post_0_6=post[:7].mean(),
                                post_7_20=post[7:].mean(), recovery_days=rt))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(a.out, 'sim_per_rep.csv'), index=False)
num = ['risk', 'oracle', 'excess', 'rel_excess', 'werr', 'wchg', 'frob_err', 'dec_err', 'excess_vs_slotsap']
agg = df.groupby(['config', 'method'])[[c for c in num if c in df]].agg(['mean', 'std', 'count'])
agg.columns = ['_'.join(c) for c in agg.columns]
agg = agg.reset_index()
# paired comparison of excess risk vs Slot-SAP and vs global two-way: share of replications better, mean ratio, 95% t-CI
pairs = []
for cfg, g in df.groupby('config'):
    p = g.pivot(index='rep', columns='method', values='excess')
    for base in ('slot_sap:fixed', 'tw|global|cur:glob'):
        if base not in p:
            continue
        for m in p.columns:
            lr = np.log(p[m] / p[base]).dropna()
            if len(lr) < 2:
                continue
            se = lr.std(ddof=1) / np.sqrt(len(lr))
            pairs.append(dict(config=cfg, method=m, base=base, ratio=np.exp(lr.mean()),
                              lo=np.exp(lr.mean() - 2.093 * se), hi=np.exp(lr.mean() + 2.093 * se),
                              share_better=(lr < 0).mean(), n=len(lr)))
pd.DataFrame(pairs).to_csv(os.path.join(a.out, 'sim_paired.csv'), index=False)
agg.to_csv(os.path.join(a.out, 'sim_summary.csv'), index=False)
if rec:
    r = pd.DataFrame(rec).groupby(['config', 'method']).mean(numeric_only=True).drop(columns='rep').reset_index()
    r.to_csv(os.path.join(a.out, 'sim_recovery.csv'), index=False)
# estimation error vs decision quality: correlation across methods (per config) of frob_err / dec_err with excess
cor = []
for cfg, g in agg.groupby('config'):
    h = g.dropna(subset=['frob_err_mean'])
    if len(h) > 3:
        cor.append(dict(config=cfg, n_methods=len(h),
                        spearman_frob_excess=h[['frob_err_mean', 'excess_mean']].corr('spearman').iloc[0, 1],
                        spearman_dec_excess=h[['dec_err_mean', 'excess_mean']].corr('spearman').iloc[0, 1]))
pd.DataFrame(cor).to_csv(os.path.join(a.out, 'sim_esterr_vs_decision.csv'), index=False)
print('sim configs:', df.config.nunique(), 'reps:', len(df) // max(df.method.nunique(), 1))
