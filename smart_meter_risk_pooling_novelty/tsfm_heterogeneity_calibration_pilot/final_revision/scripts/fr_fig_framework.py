"""v12: framework diagram (Figure 2). Each component states its statistical task. Vector PDF for the manuscript."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / 'proofread_v3' / 'src' / 'figures' / 'figure_01_framework.pdf'
plt.rcParams.update({'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'pdf.fonttype': 42})
INK, INK2 = '#191919', '#555555'
fig, ax = plt.subplots(figsize=(7.0, 2.6))
ax.set_xlim(0, 100); ax.set_ylim(0, 37); ax.axis('off')
Y, H = 11, 25


def box(x, w, title, task, how, fc, ec):
    ax.add_patch(FancyBboxPatch((x, Y), w, H, boxstyle='round,pad=0,rounding_size=1.2', fc=fc, ec=ec, lw=0.9))
    c = x + w / 2
    ax.text(c, Y + H - 1.6, title, ha='center', va='top', fontsize=9.3, color=INK2)
    ax.text(c, Y + H - 6.2, task, ha='center', va='top', fontsize=8.9, weight='bold', color=INK, linespacing=1.25)
    ax.text(c, Y + 1.5, how, ha='center', va='bottom', fontsize=8.6, color=INK, linespacing=1.25)


def arrow(x0, y0, x1, y1, **k):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.9, color=INK2, shrinkA=0,
                                                                shrinkB=0, **k))


box(0.3, 14.7, 'Backbone', 'Any\nforecasting\nmodel', 'point forecast\nor quantile pair', '#ffffff', INK2)
box(19, 19, 'Global pooling', 'Borrow\ninformation\nacross units', 'pooled quantile of\nstandardised errors', '#ececec', '#8c8c8c')
box(42, 19, 'Layer 1: state', 'Adapt uncertainty\nto forecast-time\nconditions', 'state-dependent\nscale and quantile',
    '#fde3d4', '#f47230')
box(65, 19, 'Layer 2: unit', 'Correct\npersistent\nindividual errors', 'online offset per\nunit and tail',
    '#d0f1e9', '#00b894')
ax.text(94.3, Y + H / 2, 'Calibrated\ninterval\n$[\\ell,\\,u]$', ha='center', va='center', fontsize=9.3, weight='bold',
        color=INK, linespacing=1.25)
for x0, x1 in ((15.3, 18.7), (38.3, 41.7), (61.3, 64.7), (84.3, 88.0)):
    arrow(x0, Y + H / 2, x1, Y + H / 2)
for x, s in ((51.5, 'forecast level, auxiliary-\nmodel disagreement'), (74.5, 'outcomes metered up\nto the previous day')):
    arrow(x, 6.6, x, Y - 0.3)
    ax.text(x, 6.0, s, ha='center', va='top', fontsize=8.6, color=INK2, linespacing=1.2)
fig.savefig(OUT, bbox_inches='tight', pad_inches=0.02)
