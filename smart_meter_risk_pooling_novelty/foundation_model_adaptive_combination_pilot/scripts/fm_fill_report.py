"""report/PILOT_REPORT.template.md + results/tables/*.md + report/sections/*.md -> PILOT_REPORT.md
<<Tk>> markers take results/tables/table{k}_*.md (compact versions for the PDF); <<NAME>> markers take report/sections/NAME.md.
  python scripts/fm_fill_report.py"""
import glob, os, re
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(HERE, 'results', 'tables')
s = open(os.path.join(HERE, 'report', 'PILOT_REPORT.template.md')).read()


def compact(k):
    f = sorted(glob.glob(os.path.join(TAB, f'table{k}_*.csv')))
    if not f:
        return f'*Table {k} not available.*'
    d = pd.read_csv(f[0])
    cap = open(f[0][:-4] + '.md').read().split('\n\n')[0]
    if k == 1:
        d = d.drop(columns=[c for c in d.columns if 'per window' in c])
    if k == 3:
        d = d[d.pool.isin(['P6', 'P8'])]
    if k == 6:
        d = d[d.method.isin(['raw', 'raw+B', 'CQR', 'CQR+B', 'C2', 'B1', 'M4-sd', 'M4-sd+B'])
              & ~((d.kind == 'combined') & (d.source == 'P8') & (d.method != 'M4-sd+B'))].drop(columns=['kind'])
    if k == 5:
        d = d[d.comparison == 'AdaptV(P6) vs AdaptV(P0)'].drop(columns=['comparison'])
    return cap + '\n\n' + d.to_markdown(index=False, floatfmt='.3f').replace(' nan ', '     ')


for _ in range(3):                                  # sections may contain markers themselves
    for k in range(1, 8):
        s = s.replace(f'<<T{k}>>', compact(k))
    for m in sorted(set(re.findall(r'<<([A-Z0-9]+)>>', s))):
        p = os.path.join(HERE, 'report', 'sections', f'{m}.md')
        s = s.replace(f'<<{m}>>', open(p).read().strip() if os.path.exists(p) else f'*[{m}: pending]*')
open(os.path.join(HERE, 'PILOT_REPORT.md'), 'w').write(s)
print('PILOT_REPORT.md', len(s), 'pending:', re.findall(r'\*\[([A-Z0-9]+): pending\]\*', s))
