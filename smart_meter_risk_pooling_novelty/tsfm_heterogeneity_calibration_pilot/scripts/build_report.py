"""report/REPORT.template.md + report/tables/*.md + report/sections/*.md -> REPORT.md, then REPORT.pdf (headless Chrome).
Placeholders: {{TABLExx}} -> report/tables/tableXX_*.md (first + b-variants); {{NAME}} -> report/sections/NAME.md."""
import base64, glob, os, re, subprocess
import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TPL = os.path.join(ROOT, 'report/REPORT.template.md')
OUT_MD, OUT_PDF = os.path.join(ROOT, 'REPORT.md'), os.path.join(ROOT, 'REPORT.pdf')
HTML = os.path.join(ROOT, 'results/REPORT.html')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CAP = {'01': 'Table 1. Backbones and pools', '02': 'Table 2. Cells, cache availability and alignment',
       '03': 'Table 3. Foundation models, native intervals (Track II)', '04': 'Table 4. Statistical / ML / DL / FM-point backbones (Track I)',
       '05': 'Table 5. AdaptV pools', '06': 'Table 6. Layer A ablation', '07': 'Table 7. Partial-pooling ablation',
       '08': 'Table 8. Incremental effect of Layer B', '09': 'Table 9. Native vs residual intervals', '10': 'Table 10. Cold start',
       '11': 'Table 11. Simulation', '12': 'Table 12. Hypothesis evaluation', '13': 'Table 13. Point accuracy (supplementary)'}
CSS = open(os.path.join(ROOT, '..', 'foundation_model_adaptive_combination_pilot/scripts/build_pdf.py')).read().split('CSS = """')[1].split('"""')[0]


def table_block(num):
    fs = sorted(glob.glob(os.path.join(ROOT, f'report/tables/table{num}*.md')))
    if not fs:
        return f'*{CAP[num]}: not available.*'
    out = []
    for f in fs:
        sub = os.path.basename(f)[len(f'table{num}'):].split('_')[0]
        out.append(f'**{CAP[num]}{" (" + sub + ")" if sub else ""}.** `{os.path.basename(f)[:-3]}`\n\n' + open(f).read().strip())
    return '\n\n'.join(out)


def fill(t):
    t = re.sub(r'\{\{TABLE(\d\d)\}\}', lambda m: table_block(m.group(1)), t)
    def sec(m):
        p = os.path.join(ROOT, 'report/sections', m.group(1) + '.md')
        return open(p).read().strip() if os.path.exists(p) else f'*[{m.group(1)} pending]*'
    return re.sub(r'\{\{([A-Z]+)\}\}', sec, t)


def inline(html):
    def rep(m):
        p = os.path.normpath(os.path.join(ROOT, 'report', m.group(1)))
        if not os.path.exists(p):
            return m.group(0)
        return 'src="data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode() + '"'
    return re.sub(r'src="([^"]+\.png)"', rep, html)


def main():
    md = fill(open(TPL).read())
    open(OUT_MD, 'w').write(md.replace('](../results/', '](results/'))
    body = markdown.markdown(md, extensions=['tables', 'fenced_code'])
    html = f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{inline(body)}</body></html>'
    open(HTML, 'w').write(html)
    subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={OUT_PDF}', HTML],
                   check=True, capture_output=True)
    print('wrote', OUT_MD, OUT_PDF)


if __name__ == '__main__':
    main()
