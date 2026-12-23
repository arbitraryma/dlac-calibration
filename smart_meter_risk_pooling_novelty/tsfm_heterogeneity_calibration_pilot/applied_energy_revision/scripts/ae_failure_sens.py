"""Full-London failure: sensitivity of pooled IS ratios to excluding the diagnosed unit-window(s). No retuning:
stored per-unit test sums of the original runs are re-pooled with units removed. Sensitivity only.

S0 all units (primary result); S1 exclude london_w0 / MAC002612 only; S2 exclude unit-windows whose training-period
load SD (sd_load, standardisation constant) is < 0.01 kWh, a near-zero-meter rule stated after the diagnosis.
"""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pyarrow as pa
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
EX, OUT = ROOT / 'results' / 'extract', ROOT / 'results' / 'failure'
PAIRS = [('M12', 'M03'), ('M09', 'M01'), ('M03', 'M01'), ('M12', 'M01')]


def main():
    pf = pq.ParquetFile(EX / 'unit_full.parquet')
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=['wk', 'dl', 'mlo', 'mhi', 'unit', 'sd_load', 'ndays', 'cell', 'bb', 'lev',
                                          'method'])
        t = t.filter(pc.is_in(t['lev'], value_set=pa.array([0.8, 0.9])))
        parts.append(t.to_pandas())
    d = pd.concat(parts, ignore_index=True)
    d['hh'] = 48 * d['ndays']
    scen = {'S0_all': pd.Series(True, index=d.index),
            'S1_excl_MAC002612_w0': ~((d.cell == 'london_w0') & (d.unit == 'MAC002612')),
            'S2_excl_sd_lt_0.01kWh': d.sd_load >= 0.01}
    rows = []
    for name, keep in scen.items():
        g = d[keep].groupby(['bb', 'lev', 'method'])[['wk', 'dl', 'hh']].sum()
        n_excl = d[~keep][['cell', 'unit']].drop_duplicates().shape[0]
        for bb, lev in g.index.droplevel(2).unique():
            for a, b in PAIRS:
                if (bb, lev, a) in g.index and (bb, lev, b) in g.index:
                    ga, gb = g.loc[(bb, lev, a)], g.loc[(bb, lev, b)]
                    rows.append(dict(scenario=name, bb=bb, lev=lev, arm=a, ref=b, n_unit_windows_excluded=n_excl,
                                     IS_ratio=(ga.wk / ga.hh) / (gb.wk / gb.hh),
                                     cost_ratio=(ga.dl / ga.hh) / (gb.dl / gb.hh)))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / 'full_london_exclusion_sensitivity.csv', index=False)
    print(r[(r.lev == 0.9)].pivot_table(index=['bb', 'arm', 'ref'], columns='scenario', values='IS_ratio').round(4))


if __name__ == '__main__':
    main()
