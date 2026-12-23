"""full_london_validation/FULL_LONDON_FINAL_REPORT.md -> .pdf (copy of final_validation/scripts/fv_build_pdf.py;
only the report name changed; FV resolves to full_london_validation). (headless Chrome), same CSS as the phase-1 report.
Figures are inlined as base64; 2-space nested list indents are widened to the 4 spaces Python-Markdown needs."""
import base64
import os
import re
import subprocess
import markdown

FV = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIL = os.path.dirname(FV)
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
CSS = open(os.path.join(PIL, '..', 'foundation_model_adaptive_combination_pilot/scripts/build_pdf.py')).read() \
    .split('CSS = """')[1].split('"""')[0]
CSS += '\nimg{max-width:100%;} p em{color:#555;}'


LIST = re.compile(r'^( *)([-*] |\d+\. )')


def widen(md):
    out, prev = [], ''
    for line in md.split('\n'):
        m = LIST.match(line)
        if m and prev.strip() and not LIST.match(prev) and not prev.startswith(' '):
            out.append('')  # Python-Markdown needs a blank line before a list
        out.append(' ' * (2 * len(m.group(1))) + line.lstrip(' ') if m and m.group(1) else line)
        prev = line
    return '\n'.join(out)


def inline(html):
    def rep(m):
        p = os.path.join(FV, m.group(1))
        if not os.path.exists(p):
            return m.group(0)
        return 'src="data:image/png;base64,' + base64.b64encode(open(p, 'rb').read()).decode() + '"'
    return re.sub(r'src="([^"]+\.png)"', rep, html)


def main(name='FULL_LONDON_FINAL_REPORT'):
    md = widen(open(os.path.join(FV, f'{name}.md')).read())
    body = markdown.markdown(md, extensions=['tables', 'fenced_code', 'sane_lists'])
    html = f'<html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{inline(body)}</body></html>'
    h = os.path.join('/private/tmp' if not os.access(FV, os.W_OK) else FV, f'.{name}.html')
    open(h, 'w').write(html)
    pdf = os.path.join(FV, f'{name}.pdf')
    subprocess.run([CHROME, '--headless', '--disable-gpu', '--no-pdf-header-footer', f'--print-to-pdf={pdf}', h],
                   check=True, capture_output=True)
    os.remove(h)
    print('wrote', pdf)


if __name__ == '__main__':
    main()
