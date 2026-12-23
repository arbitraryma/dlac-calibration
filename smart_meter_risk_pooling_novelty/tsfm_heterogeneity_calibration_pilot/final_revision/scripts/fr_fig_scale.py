"""Re-draw manuscript figure_08_scale_external.pdf (Figure 7 of the main text) with the panel (c) legend moved off the
curves. Re-uses fig8() of applied_energy_revision/scripts/ae_figures.py unchanged except for the legend placement;
same input data. The figure data are written to final_revision/results/ (the original figure-data CSV is untouched)."""
import inspect, os, sys
from pathlib import Path
PILOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PILOT / 'applied_energy_revision' / 'scripts'))
import ae_figures as A  # noqa: E402

OUT = PILOT / 'final_revision' / 'results'


def save(fig, name, data=None):
    fig.savefig(A.FIG / f'{name}.pdf', bbox_inches='tight')
    fig.savefig(OUT / f'{name}.png', dpi=160, bbox_inches='tight')
    A.plt.close(fig)
    if data is not None:
        data.to_csv(OUT / f'{name}_data.csv', index=False)


src = inspect.getsource(A.fig8)
old = "ax[2].legend(frameon=False, fontsize=6, loc='upper left')"
new = ("ax[2].legend(frameon=False, fontsize=6, loc='upper left', bbox_to_anchor=(0.0, 1.0)); "
       "ax[2].set_ylim(top=ax[2].get_ylim()[1] * 12)")
assert src.count(old) == 1
ns = dict(vars(A)); ns['save'] = save
exec(src.replace(old, new), ns)
ns['fig8']()
print('ok')
