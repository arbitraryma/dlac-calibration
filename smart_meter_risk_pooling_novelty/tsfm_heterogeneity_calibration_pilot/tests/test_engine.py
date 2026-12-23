"""Unit tests: grid engine vs brute-force weighted conformal mixture quantiles; LOO; ESS; Layer-B identity; ACI."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from hcal.engine import Calibrator, make_grid, exact_quantile, S, H, ND, K0
from hcal import online

rng = np.random.default_rng(0)
N = 6
R = rng.standard_normal((ND, N, S, H)) * rng.uniform(0.5, 2, N)[None, :, None, None]
R[0] = np.nan
R[20, 2] = np.nan                                     # a missing household-day
Z = rng.standard_normal((ND, N, S, H, 2))


def nearest_knot(grid, x):
    return grid[np.searchsorted(grid, x - 1e-12)] if np.isfinite(x) else np.inf


def test_unlocalised_matches_bruteforce():
    grid = np.sort(np.unique(np.concatenate([make_grid(R), R[np.isfinite(R)]])))    # all scores are knots -> exact
    for W, lam in ((7, 1.0), (14, 0.95)):
        cal = Calibrator(R, grid, W, lam)
        out, _ = cal.quantiles(0.9, [0.0, 0.3, 1.0], days=[10, 30])
        for k in (10, 30):
            for rho in (0.0, 0.3, 1.0):
                for i in (0, 2):
                    ex = exact_quantile(R, k, 3, W, lam, 0.9, rho, i)
                    assert np.isclose(out[rho][k, i, 3, 0], ex), (W, lam, k, rho, i, out[rho][k, i, 3, 0], ex)


def test_localised_matches_bruteforce_at_centroid():
    grid = np.sort(np.unique(np.concatenate([make_grid(R), R[np.isfinite(R)]])))
    cents = [rng.standard_normal((5, 2)) for _ in range(S)]
    cidx = rng.integers(0, 5, (ND, N, S, H))
    cal = Calibrator(R, grid, 14, 0.95, tau=1.0, Z=Z, cents=cents, cidx=cidx)
    out, _ = cal.quantiles(0.8, [0.5], days=[25])
    for i in range(N):
        for h in (0, 5):
            zo = cents[4][cidx[25, i, 4, h]]
            ex = exact_quantile(R, 25, 4, 14, 0.95, 0.8, 0.5, i, tau=1.0, Z=Z, zo=zo)
            assert np.isclose(out[0.5][25, i, 4, h], ex)


def test_grid_rounds_up():
    grid = make_grid(R, G=300)
    cal = Calibrator(R, grid, 28, 1.0)
    out, _ = cal.quantiles(0.9, [1.0], days=[40])
    ex = exact_quantile(R, 40, 0, 28, 1.0, 0.9, 1.0, 1)
    q = out[1.0][40, 1, 0, 0]
    assert q >= ex - 1e-12 and q == nearest_knot(grid, ex)


def test_infinite_when_too_few():
    grid = make_grid(R)
    cal = Calibrator(R, grid, 1, 1.0)
    out, d = cal.quantiles(0.999, [0.0], days=[9])
    assert np.isinf(out[0.0][9]).all() and d['inf_share'][0.0] == 1.0


def test_ess_unlocalised_lam1():
    grid = make_grid(R)
    cal = Calibrator(R, grid, 7, 1.0)
    _, d = cal.quantiles(0.9, [1.0], days=[30])
    assert np.allclose(d['ess_i'][30, 0], 7 * H) and np.allclose(d['ess_g'][30, 0], (N - 1) * 7 * H)


def test_kappa_rule_limits():
    grid = make_grid(R)
    cal = Calibrator(R, grid, 14, 1.0)
    out, _ = cal.quantiles(0.9, [('kappa', 1e-9), ('kappa', 1e9), 0.0, 1.0], days=[30])
    assert np.allclose(out[('kappa', 1e-9)][30], out[0.0][30]) and np.allclose(out[('kappa', 1e9)][30], out[1.0][30])


def test_layer_b_identity_and_eta0():
    Y = rng.standard_normal((online.NDAYS, N, S, H))
    lo, hi = -np.ones_like(Y) * 1.2, np.ones_like(Y) * 1.2
    u = np.ones_like(Y)
    lo2, hi2, th = online.layer_b(lo, hi, Y, u, 0.9, 0.0)
    assert np.array_equal(lo2, lo) and np.array_equal(hi2, hi)
    lo2, hi2, th = online.layer_b(lo, hi, Y, u, 0.9, 0.7)
    assert online.identity_check(lo2, hi2, Y, th, 0.9, 0.7, slice(20, 48)) < 1e-12


def test_aci_gamma0_is_pooled():
    Rp, Rm = R.copy(), -R.copy()
    base = np.zeros((ND, N, S, H)); u = np.ones((ND, N, S, H))
    Y = R.copy()
    LO, HI, _ = online.aci(base, base, u, Rm, Rp, Y, 0.9, 14, 0.0)
    ps = online.PooledSorted(Rp, 14)
    assert np.allclose(HI[5, :, 2, 0], ps.q(K0 + 5, 2, np.full(N, 0.95)))


def test_ha_rho_limits():
    from hcal.shrink import ha_rho
    r = np.random.default_rng(1)
    Rh = r.standard_normal((ND, 40, S, H)) * np.exp(r.normal(0, .5, 40))[None, :, None, None]; Rh[0] = np.nan
    R0 = r.standard_normal((ND, 40, S, H)); R0[0] = np.nan
    a, _, _ = ha_rho(Rh, 14, 0.95, days=[30]); b, _, _ = ha_rho(R0, 14, 0.95, days=[30])
    assert np.median(a[30]) < 0.3 < 0.8 < np.median(b[30])


if __name__ == '__main__':
    for nm, f in list(globals().items()):
        if nm.startswith('test_'):
            f(); print('ok', nm)
