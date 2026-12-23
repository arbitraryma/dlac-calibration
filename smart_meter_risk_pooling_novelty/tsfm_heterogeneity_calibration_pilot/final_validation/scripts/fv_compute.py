"""Measured compute cost per component (fv_cell.py timers; one CPU core per task, 4 allocated; IBEX CPU nodes).
M12 = M01 calibration + M09 states + M09 calibration (one (tau, lam)) + Layer B; the (tau, lam) grid search costs
~6 x the one-configuration localisation (A1/L-* timers measure the 6-point grid). Writes results/tables/fv_compute.csv
(per task) and fv_compute_summary.csv (median / IQR per component, dataset and track)."""
import glob
import json
import os
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows = []
for f in glob.glob(os.path.join(HERE, 'results/fv/*/*.json')):
    cell = os.path.basename(os.path.dirname(f))
    bb, lev = os.path.basename(f)[:-5].rsplit('_', 1)
    m = json.load(open(f))
    t = m.get('time', {})
    r = dict(cell=cell, dataset=cell.split('_')[0], bb=bb, level=float(lev), N=m.get('N'),
             total_s=m.get('seconds_total'), peak_rss_gb=m.get('peak_rss_gb'))
    r.update({f't_{k}': v for k, v in t.items()})
    rows.append(r)
df = pd.DataFrame(rows)
df['track'] = df.bb.isin(['C2N', 'TFN']).map({True: 'II', False: 'I'})
lb = [c for c in df if c.startswith('t_layerB_')]
df['t_M01'] = df.get('t_M01_calibrate')
df['t_M12_fixed'] = df[['t_M01_calibrate', 't_M09_states', 't_M09_calibrate']].sum(1)
df['t_M12_tuned_est'] = df['t_M01_calibrate'] + df['t_M09_states'] + df.get('t_A1_localise_grid6', 6 * df['t_M09_calibrate'])
df['t_M14_extra'] = df['t_M11_calibrate_all_kappas']
df['t_ACI_all'] = df.get('t_ACI_experts')
df['t_AgACI'] = df.get('t_ACI_experts') + df.get('t_AgACI_aggregate')
df['t_PIDSC'] = df.get('t_PIDSC_tune')
df['t_CC'] = df.get('t_CC_fit')
df.to_csv(os.path.join(HERE, 'results/tables/fv_compute.csv'), index=False)
cols = ['t_M01', 't_M12_fixed', 't_M12_tuned_est', 't_M14_extra', 't_AgACI', 't_PIDSC', 't_CC', 'peak_rss_gb', 'N']
s = df.groupby(['dataset', 'track'])[cols].describe(percentiles=[.25, .5, .75])
s.to_csv(os.path.join(HERE, 'results/tables/fv_compute_summary.csv'))
print(df.groupby(['dataset', 'track'])[cols].median().round(1).to_string())
