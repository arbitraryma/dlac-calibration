"""PILOT_REPORT.md (+ results/figures/*.png, inlined) -> PILOT_REPORT.pdf via headless Chrome (local machine).
  python scripts/build_pdf.py        (same approach as ../scripts/build_report.py)"""
import base64, os, re, subprocess
import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, PDF = os.path.join(ROOT, 'PILOT_REPORT.md'), os.path.join(ROOT, 'PILOT_REPORT.pdf')
HTML = os.path.join(ROOT, 'results', 'PILOT_REPORT.html')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CSS = """
@page { size: A4; margin: 15mm 14mm 15mm 14mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 9.4pt; line-height: 1.4; color: #191919; }
h1 { font-size: 18pt; color: #17324D; margin: 0 0 4pt 0; }
h2 { font-size: 12.5pt; color: #17324D; border-bottom: 1px solid #d4dee5; padding-bottom: 2pt; margin-top: 15pt; page-break-after: avoid; }
h3 { font-size: 10.3pt; color: #168C8C; margin-top: 10pt; page-break-after: avoid; }
table { border-collapse: collapse; margin: 5pt 0 8pt 0; font-size: 7.4pt; page-break-inside: avoid; }
th { background: #17324D; color: white; padding: 2.5pt 4pt; text-align: left; font-weight: 600; }
td { padding: 2pt 4pt; border-bottom: 1px solid #e3e9ee; font-variant-numeric: tabular-nums; }
tr:nth-child(even) td { background: #f5f8fa; }
code { font-size: 8pt; background: #f2f4f6; padding: 0 2pt; border-radius: 2pt; }
img { max-width: 100%; page-break-inside: avoid; display: block; margin: 5pt auto; }
blockquote { border-left: 3px solid #b8452e; margin: 6pt 0; padding: 2pt 9pt; color: #333; background: #fbf4f2; }
.pb { page-break-before: always; }
"""


def inline_images(html):
    def rep(m):
        p = os.path.normpath(os.path.join(ROOT, m.group(1)))
        if not os.path.exists(p):
            return m.group(0)
        return 'src="data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode() + '"'
    return re.sub(r'src="([^"]+\.png)"', rep, html)


def md_fix(t):
    # python-markdown: lists need a blank line before them and 4-space nesting
    out, prev = [], ''
    for line in t.split('\n'):
        m = re.match(r'^( *)([*-] |\d+\. |\(\w\) )', line)
        if m:
            n = len(m.group(1))
            line = ' ' * (2 * n) + line[n:]
            if prev.strip() and not re.match(r'^ *([*-] |\d+\. )', prev) and not prev.startswith(' '):
                out.append('')
        elif re.match(r'^ {2,}\S', line) and re.match(r'^ *([*-] |\d+\. )|^ {2,}\S', prev or 'x'):
            n = len(line) - len(line.lstrip())
            line = ' ' * (2 * n) + line.lstrip()
        out.append(line); prev = line
    return '\n'.join(out)


body = markdown.markdown(md_fix(open(SRC).read()), extensions=['tables', 'fenced_code', 'sane_lists'])
html = (f'<!doctype html><html><head><meta charset="utf-8"><title>FM pilot report (exploratory)</title>'
        f'<style>{CSS}</style></head><body>{inline_images(body)}</body></html>')
os.makedirs(os.path.dirname(HTML), exist_ok=True)
open(HTML, 'w').write(html)
subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={PDF}',
                'file://' + HTML], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(PDF, os.path.getsize(PDF))
