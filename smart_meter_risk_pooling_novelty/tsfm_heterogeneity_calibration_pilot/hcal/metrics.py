"""Evaluation on (NDAYS, N, S, H) interval-day arrays (design §8). Test days = interval days 20..47 (calendar 28..55),
tuning = interval days 6..19 (calendar 14..27)."""
import numpy as np

JTUNE = slice(6, 20)
JTEST = slice(20, 48)


def cap_infinite(lo, hi):
    """replace +-inf bounds by the slot-day's finite extreme extended by the finite range (reported separately)."""
    lo2, hi2 = lo.copy(), hi.copy()
    inf = ~(np.isfinite(lo) & np.isfinite(hi))
    if inf.any():
        for arr, sgn in ((lo2, -1), (hi2, 1)):
            f = np.where(np.isfinite(arr), arr, np.nan)
            mx, mn = np.nanmax(f, axis=(1, 3), keepdims=True), np.nanmin(f, axis=(1, 3), keepdims=True)
            ext = (mx if sgn > 0 else mn) + sgn * (mx - mn)
            arr[:] = np.where(np.isfinite(arr), arr, np.broadcast_to(np.nan_to_num(ext), arr.shape))
    return lo2, hi2, float((inf[JTEST] if len(inf) == 48 else inf).mean())


def winkler(lo, hi, Y, lev):
    al = 1 - lev
    return (hi - lo) + (2 / al) * ((lo - Y) * (Y < lo) + (Y - hi) * (Y > hi))


def tune_stats(lo, hi, Y, lev):
    lo, hi, _ = cap_infinite(lo[JTUNE], hi[JTUNE]) if not np.isfinite(lo[JTUNE]).all() or \
        not np.isfinite(hi[JTUNE]).all() else (lo[JTUNE], hi[JTUNE], 0)
    Yt = Y[JTUNE]
    return float(winkler(lo, hi, Yt, lev).mean()), float(((Yt >= lo) & (Yt <= hi)).mean())


def select(cands, Y, lev):
    """lowest tuning interval score among options with tuning coverage within 1 pp; else closest to nominal."""
    rows = [(cf, *tune_stats(lo, hi, Y, lev)) for cf, (lo, hi) in cands.items()]
    ok = [r for r in rows if abs(r[2] - lev) <= 0.01]
    best = min(ok, key=lambda r: r[1]) if ok else min(rows, key=lambda r: abs(r[2] - lev))
    return best[0], bool(ok), rows


def compact(lo, hi, Y, lev, binsets):
    """compact per-(test day, household) and per-(test day, bin) arrays for the bootstrap + summary stats."""
    lo_c, hi_c, inf_share = cap_infinite(lo, hi)
    L, U, Yt = lo_c[JTEST], hi_c[JTEST], Y[JTEST]
    below, above = Yt < L, Yt > U
    cov = ~(below | above)
    out = dict(mlo=below.sum((2, 3)).astype(np.int16), mhi=above.sum((2, 3)).astype(np.int16),
               wk=winkler(L, U, Yt, lev).sum((2, 3)).astype(np.float32), wd=(U - L).sum((2, 3)).astype(np.float32),
               cross=float((lo[JTEST] > hi[JTEST]).mean()), inf=inf_share,
               daycov=(~((Y < lo_c) | (Y > hi_c))).mean((1, 2, 3)).astype(np.float32))
    for nm, lab in binsets.items():
        lb = lab[JTEST]
        nb = int(lab.max()) + 1
        out[f'b_{nm}'] = np.stack([np.bincount(lb[d].ravel(), cov[d].ravel(), nb) for d in range(len(lb))]
                                  ).astype(np.int32)
    return out


def summarize(cp, lev, nbin):
    """cp: compact dict (possibly bootstrap-resampled along day axis); nbin: {name: (days, nb) counts}."""
    n_hh_day = 48
    nd = cp['mlo'].shape[0]
    cov_hh = 1 - (cp['mlo'] + cp['mhi']).sum(0) / (nd * n_hh_day)
    dev = cov_hh - lev
    r = dict(cover=float(cov_hh.mean()), miss_lo=float(cp['mlo'].sum() / cp['mlo'].size / n_hh_day),
             miss_hi=float(cp['mhi'].sum() / cp['mhi'].size / n_hh_day),
             rmsce=float(np.sqrt((dev ** 2).mean())), mace=float(np.abs(dev).mean()),
             medce=float(np.median(np.abs(dev))),
             worst10=float(np.sort(np.abs(dev))[-max(1, len(dev) // 10):].mean()),
             within2=float((np.abs(dev) <= 0.02 + 1e-12).mean()), within5=float((np.abs(dev) <= 0.05 + 1e-12).mean()),
             wink=float(cp['wk'].sum() / (cp['wk'].size * n_hh_day)), width=float(cp['wd'].sum() / (cp['wd'].size * n_hh_day)))
    for nm, cnt in nbin.items():
        c = cp[f'b_{nm}'].sum(0) / np.maximum(cnt.sum(0), 1)
        w = cnt.sum(0) / cnt.sum()
        r[f'sce_max_{nm}'] = float(np.abs(c - lev)[w > 0].max())
        r[f'sce_mean_{nm}'] = float((np.abs(c - lev) * w).sum())
    return r
