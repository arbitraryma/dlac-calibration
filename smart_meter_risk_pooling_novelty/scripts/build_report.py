"""docs/PILOT_RESEARCH_REPORT.md (+ results/figures/*.png) -> PILOT_RESEARCH_REPORT.pdf via headless Chrome.
  python scripts/build_report.py"""
import base64, os, re, subprocess, sys
import markdown

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'docs', 'PILOT_RESEARCH_REPORT.md')
HTML = os.path.join(ROOT, 'results', 'PILOT_RESEARCH_REPORT.html')
PDF = os.path.join(ROOT, 'PILOT_RESEARCH_REPORT.pdf')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
body { font-family: -apple-system, 'Helvetica Neue', Arial, sans-serif; font-size: 9.6pt; line-height: 1.42; color: #191919; }
h1 { font-size: 19pt; color: #17324D; margin: 0 0 4pt 0; }
h2 { font-size: 13pt; color: #17324D; border-bottom: 1px solid #d4dee5; padding-bottom: 2pt; margin-top: 16pt; page-break-after: avoid; }
h3 { font-size: 10.5pt; color: #168C8C; margin-top: 11pt; page-break-after: avoid; }
table { border-collapse: collapse; margin: 6pt 0 9pt 0; font-size: 7.9pt; page-break-inside: avoid; }
th { background: #17324D; color: white; padding: 3pt 5pt; text-align: left; font-weight: 600; }
td { padding: 2.5pt 5pt; border-bottom: 1px solid #e3e9ee; font-variant-numeric: tabular-nums; }
tr:nth-child(even) td { background: #f5f8fa; }
code { font-size: 8.2pt; background: #f2f4f6; padding: 0 2pt; border-radius: 2pt; }
pre { font-size: 7.8pt; background: #f2f4f6; padding: 6pt; border-radius: 3pt; white-space: pre-wrap; }
img { max-width: 100%; page-break-inside: avoid; display: block; margin: 6pt auto; }
blockquote { border-left: 3px solid #168C8C; margin: 6pt 0; padding: 2pt 9pt; color: #333; background: #f3f9f9; }
.pb { page-break-before: always; }
"""


def inline_images(html):
    def rep(m):
        p = os.path.normpath(os.path.join(ROOT, 'docs', m.group(1)))
        if not os.path.exists(p):
            return m.group(0)
        b = base64.b64encode(open(p, 'rb').read()).decode()
        return f'src="data:image/png;base64,{b}"'
    return re.sub(r'src="([^"]+\.png)"', rep, html)


md = open(SRC).read()
body = markdown.markdown(md, extensions=['tables', 'fenced_code', 'sane_lists'])
html = f'<!doctype html><html><head><meta charset="utf-8"><title>Pilot research report</title><style>{CSS}</style></head><body>{inline_images(body)}</body></html>'
os.makedirs(os.path.dirname(HTML), exist_ok=True)
open(HTML, 'w').write(html)
subprocess.run([CHROME, '--headless=new', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={PDF}',
                'file://' + HTML], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
print(PDF, os.path.getsize(PDF))
