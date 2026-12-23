"""Compare every number in the body of each published table (paper_outputs/tables) with the tables rebuilt by
reproduce.sh, or with the stored CSV for the rows and tables that no table script writes. Exit code 1 on a mismatch."""
import re, sys
from collections import Counter
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
PILOT = next(ROOT.glob('smart_meter_risk_pooling_novelty/tsfm_*'))
PAPER, NEW = ROOT / 'paper_outputs/tables', PILOT / 'applied_energy_revision/manuscript/overleaf/tables'
TEXT_ONLY = {'table_backbones', 'table_data', 'table_tiers', 'supp_naming'}       # descriptive tables


def numbers(tex):
    body = tex[tex.index(r'\midrule'):tex.rindex(r'\bottomrule')] if r'\begin{longtable}' not in tex else tex[tex.rindex(r'\endlastfoot'):]
    body = re.sub(r'\\(cmidrule|addlinespace|cellcolor|label|ref|Sx|Mx)(\([a-z]*\))?(\[[^]]*\])?(\{[^{}]*\})*', '', body)
    body = re.sub(r'(Chronos-2|TimesFM-2\.5|\(7 days\))', '', body)                 # digits in names
    body = body.replace('{,}', '').replace('$-$', '-').replace('$', '').replace('--', ' ')
    return Counter(re.findall(r'(?<![\w.])-?\d+(?:\.\d+)?', body))


def stored(paths):
    """All values of the CSVs, as written with 0-4 decimals (plain and times 100)."""
    out = set()
    for p in paths:
        for v in pd.read_csv(p).select_dtypes('number').values.ravel():
            if v == v:
                out |= {f'{k * v:.{d}f}' for d in range(5) for k in (1, 100)}
    return out


FR = PILOT / 'final_revision/results'


def ramp_row():
    """TimesFM-2.5 point + Global-CP + L2: state errors from the stored strata."""
    s = pd.concat([pd.read_csv(PILOT / f'final_validation/results/{r}/fv_strata_{r}.csv') for r in ('main', 'ext')])
    s = s[(s.bb == 'F08') & (s.method == 'M03') & (s.level == 0.9)]
    out = []
    for ds in ('london', 'ausgrid', 'ssen'):
        r, h = (s[(s.group == ds) & (s.stratum == k)] for k in ('ramp', 'level'))
        out += [f"{100 * (r['cov'] - 0.9).abs().max():.1f}", f"{100 * h[h.bin == h.bin.max()].miss_hi.iloc[0]:.1f}"]
    return Counter(out)


def policy_cqr():
    """Native Chronos-2 + CQR under the cost-sensitive policy, five penalties."""
    f = pd.read_csv(FR / 'flex_all_cost_full.csv')
    f = f[(f.policy == 'B_cost_sensitive') & (f.bb == 'C2N') & (f.method == 'M07') & (f.q == 95)]
    return Counter(f'{v:.0f}' for v in f.cost)


def selected():
    """Hyperparameter table: counts and quartiles from the per-run selections (base runs; the N-HiTS seed repeats, the PatchTST
    runs and the full-London runs are not part of the table)."""
    d = pd.read_csv(ROOT / 'selections/selections_all.csv', low_memory=False)
    d = d[(d.root == 'base') & ~d.bb.isin(['F06s1', 'F06s2'])]
    out = Counter()
    for (ds, lev), g in d.groupby([d.cell.str.split('_').str[0], 'level']):
        r = [f'{100 * lev:g}', str(len(g))]
        for c in ('W', 'M09_tau', 'M09_lam'):
            r += [f'{x:g}' for kv in g[c].value_counts().items() for x in kv]
        for c in ('eta_M09', 'eta_M01'):                                     # Layer 2 on Global-CP + L1 (DLAC) and on Global-CP
            r += [f'{x:g}' for x in g[c].quantile([0.5, 0.25, 0.75])]
        out.update(r)
    return out


EXTRA = {'supp_fr_indep': ramp_row, 'supp_fr_policy': policy_cqr}
CSV = {'table_sim': [FR / 'sim_results.csv'], 'supp_boot': [FR / 'v11_boot_check.csv'],
       'table_point': [PILOT / 'applied_energy_revision/revision_notes/partC/C2_seasonal_naive.csv']}
bad = 0
for p in sorted(PAPER.glob('*.tex')):
    if p.stem in TEXT_ONLY:
        print(f'{p.stem:24s} descriptive table, not compared'); continue
    a, q = numbers(p.read_text()), NEW / p.name
    miss = a - numbers(q.read_text()) if q.exists() else a
    if p.stem in EXTRA:
        miss -= EXTRA[p.stem]()
    if p.stem == 'supp_selected':                    # recomputed in full: the old table script also counts a timing test
        miss = a - selected()
    if p.stem in CSV:
        ok = stored(CSV[p.stem]); miss = Counter({k: v for k, v in miss.items() if k not in ok})
    n = sum(miss.values()); bad += n
    print(f'{p.stem:24s} {sum(a.values()):4d} numbers, {n} not found', dict(miss) if n else '')
sys.exit(bad > 0)
