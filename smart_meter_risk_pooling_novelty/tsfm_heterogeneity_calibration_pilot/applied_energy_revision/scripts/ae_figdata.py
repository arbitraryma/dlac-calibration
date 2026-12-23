"""Small figure-data tables from the unified extract (run on IBEX; outputs are small CSVs).

results/figdata/strata_<root>.csv : coverage and interval score by stratum (family d = disagreement decile, level,
                                    slot, ...) per dataset x backbone x level x method, pooled over windows/test days.
results/figdata/units_<root>.csv  : per unit-window coverage, IS (standardised), decision loss for the core arms and
                                    main backbones at 0.9 and 0.8 (raw per-unit records; plotted as distributions).
"""
import sys
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = Path(__file__).resolve().parents[1]
EX, OUT = ROOT / 'results' / 'extract', ROOT / 'results' / 'figdata'
CORE = ['M00', 'M01', 'M03', 'M04', 'M09', 'M12', 'S-fitd', 'S-fitd+B', 'CC+B', 'AgACI', 'PID-SC']
MAIN_BB = ['F01', 'F03', 'F05', 'F06', 'F07a', 'F08', 'F09', 'C2N', 'TFN', 'AV-P6']


def strata(root):
    t = pq.read_table(EX / f'strata_{root}.parquet', columns=['ds', 'bb', 'lev', 'method', 'family', 'bin', 'cov',
                                                                 'wk', 'n'])
    d = t.to_pandas()
    g = d.groupby(['ds', 'bb', 'lev', 'method', 'family', 'bin'], as_index=False)[['cov', 'wk', 'n']].sum()
    g['coverage'] = 100 * g['cov'] / g['n']
    g['IS'] = g['wk'] / g['n']
    g.drop(columns=['cov', 'wk']).to_csv(OUT / f'strata_{root}.csv', index=False)


def units(root):
    pf = pq.ParquetFile(EX / f'unit_{root}.parquet')
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i)
        m = pc.and_(pc.is_in(t['method'], value_set=__import__('pyarrow').array(CORE)),
                    pc.is_in(t['bb'], value_set=__import__('pyarrow').array(MAIN_BB)))
        m = pc.and_(m, pc.is_in(t['lev'], value_set=__import__('pyarrow').array([0.8, 0.9])))
        t = t.filter(m)
        if t.num_rows:
            parts.append(t.to_pandas())
    d = pd.concat(parts, ignore_index=True)
    hh = 48 * d['ndays']
    d['coverage'] = 100 * (1 - (d['mlo'] + d['mhi']) / hh)
    d['IS'] = d['wk'] / hh
    d['cost'] = d['dl'] / hh
    d[['ds', 'cell', 'w', 'bb', 'lev', 'method', 'unit', 'mean_load', 'sd_load', 'coverage', 'IS',
       'cost']].to_csv(OUT / f'units_{root}.csv.gz', index=False)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    for r in sys.argv[1:]:
        strata(r)
        units(r)
        print('done', r, flush=True)
