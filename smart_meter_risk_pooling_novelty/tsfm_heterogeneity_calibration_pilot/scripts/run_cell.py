"""All calibration methods for one (cell, backbone, level) task (EXPERIMENT_DESIGN.md §4-8).

  python scripts/run_cell.py --cell ausgrid_w3 --bb C2N --level 0.9 [--smoke 20] [--set full|core]
backbones: C2N / TFN (Track II: Chronos-2 / TimesFM-2.5 native pair), F01..F08, F07a, F07m, AV-P0/P3/P6/P2/P7 (Track I)
-> results/raw/<cell>/<bb>_<lev>.npz (compact per-day x household / bin arrays per method), <bb>_<lev>.json (choices,
   diagnostics), results/summary/<cell>_<bb>_<lev>.csv (point summaries per method)
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from hcal import cell as CL, metrics as MT, online as OL
from hcal.engine import Calibrator, make_grid, deff_icc, K0, ND, S, H, ESS_MIN
from hcal.shrink import ha_rho
CL_RES = CL.RES

WS, TAUS, LAMS = [7, 14, 28], [0.5, 1.0, 2.0], [0.95, 1.0]
KAPPAS = [3, 10, 30, 100]
RHOGRID = [round(0.1 * i, 1) for i in range(11)]
FM_OF = {'C2N': 'chronos2', 'TFN': 'timesfm25', 'F07a': 'chronos2', 'F07m': 'chronos2', 'F08': 'timesfm25'}
PRIMARY_PT = {'chronos2': 'F07a', 'timesfm25': 'F08'}


def iv(x):
    """calendar-day (ND, ...) -> interval-day (NDAYS, ...)."""
    return x[K0:]


class Task:
    def __init__(self, a):
        self.a = a
        self.t0 = time.time()
        ds, w = a.cell.split('_w')
        self.c = c = CL.load_cell(ds, int(w))
        if a.smoke:
            self._subset(a.smoke)
        self.lev = a.level
        self.p = 1 - (1 - a.level) / 2
        bb = a.bb
        self.track = 'II' if bb in ('C2N', 'TFN') else 'I'
        self.fm = FM_OF.get(bb)
        Y = c['Y']
        if self.track == 'II':
            self.e = c['err'][PRIMARY_PT[self.fm]]
            lo0, hi0, self.isnat, self.pair, nat, iqr, med = CL.native(c, self.fm, self.lev)
            self.base = (lo0, hi0)
            self.yhat = med
        else:
            self.e = c['err'][bb]
            self.yhat = Y - self.e
            self.base = (self.yhat, self.yhat)
            self.isnat, self.pair = None, None
            nat = iqr = None
            if self.fm:
                _, _, _, _, nat, iqr, _ = CL.native(c, self.fm, self.lev)
        self.nat, self.iqr = nat, iqr
        self.Y = Y
        self.Yi = iv(Y)
        # common state axes for evaluation (identical for every method of the cell): d, Chronos-2 nu, yhat, slot, 3x3
        _, _, _, _, nat_c2, _, _ = CL.native(c, 'chronos2', self.lev)
        self.nu_c2 = np.log(nat_c2)
        d = c['d']
        lab = dict(d=CL.bins(d), nu=CL.bins(self.nu_c2), yhat=CL.bins(self.yhat),
                   slot=np.broadcast_to(np.arange(S, dtype=np.int8)[None, None, :, None], d.shape),
                   nud=(CL.bins(self.nu_c2, q=3) * 3 + CL.bins(d, q=3)).astype(np.int8),
                   load=np.broadcast_to(CL.bins(c['mean_load'][None, :, None, None] * np.ones((1, 1, S, H)),
                                                ref_days=slice(0, 1))[None, 0], d.shape))
        self.binsets = {k: iv(v) for k, v in lab.items()}
        self.nbin = {k: np.stack([np.bincount(v[MT.JTEST][j].ravel(), minlength=int(v.max()) + 1)
                                  for j in range(28)]) for k, v in self.binsets.items()}
        self.res, self.info, self.keep = {}, dict(task=vars(a), N=c['N']), {}
        self.log(f'loaded {a.cell} {bb} lev {self.lev}: N={c["N"]}, track {self.track}')

    def _subset(self, n):
        c = self.c
        for k in ('Y', 'd'):
            c[k] = c[k][:, :n]
        c['err'] = {k: v[:, :n] for k, v in c['err'].items()}
        c['nq'] = {k: (lv, Z[:, :n]) for k, (lv, Z) in c['nq'].items()}
        c['lgbq'] = (c['lgbq'][0], c['lgbq'][1][:, :n])
        c['ids'], c['mean_load'], c['N'] = c['ids'][:n], c['mean_load'][:n], n

    def log(self, s):
        print(f'[{time.time() - self.t0:7.1f}s] {s}', flush=True)

    # ------------------------------------------------------------------ helpers
    def scores(self, u, base=None):
        lo0, hi0 = base or self.base
        return (lo0 - self.Y) / u, (self.Y - hi0) / u          # R-, R+

    def bounds(self, qm, qp, u, base=None):
        lo0, hi0 = base or self.base
        return iv(lo0 - u * qm), iv(hi0 + u * qp)

    def record(self, name, lo, hi, u, with_b=True, keep_theta=False):
        self.res[name] = MT.compact(lo, hi, self.Yi, self.lev, self.binsets)
        if not with_b:
            return
        cands, paths = {}, {}
        ui = iv(u)
        for eta in OL.ETAS:
            l2, h2, th = OL.layer_b(lo, hi, self.Yi, ui, self.lev, eta)
            cands[eta] = (l2, h2); paths[eta] = th
        eta, ok, _ = MT.select(cands, self.Yi, self.lev)
        l2, h2 = cands[eta]
        self.res[name + '+B'] = MT.compact(l2, h2, self.Yi, self.lev, self.binsets)
        self.info.setdefault('eta', {})[name] = [eta, ok]
        self.info.setdefault('identity', {})[name] = OL.identity_check(l2, h2, self.Yi, paths[eta], self.lev, eta,
                                                                       MT.JTEST)
        if keep_theta:
            self.keep[f'theta|{name}'] = paths[eta].astype(np.float32)

    def hist(self, W):
        return CL.floor_scale(CL.trailing_hist(self.e, W))

    def calibrate(self, u, W, lam=1.0, tau=None, Z=None, cc=None, specs=(1.0,), rho_arrays=None, deff=1.0,
                  base=None):
        """both tails -> {spec: (lo, hi)} (interval days) and diagnostics; localised -> ESS fallback to unlocalised."""
        Rm, Rp = self.scores(u, base)
        out, dg = {}, {}
        for side, R in (('m', Rm), ('p', Rp)):
            grid = make_grid(R)
            cal = Calibrator(R, grid, W, lam, tau=tau, Z=Z, cents=cc[0] if cc else None, cidx=cc[1] if cc else None)
            arrs = {k: v[0 if side == 'm' else 1] for k, v in (rho_arrays or {}).items()}
            specs_ = list(specs) if 1.0 in specs else list(specs) + [1.0]
            q, d = cal.quantiles(self.p, specs_, rho_arrays=arrs, kappa_deff=deff)
            if tau is not None:
                q0, _ = Calibrator(R, grid, W, lam).quantiles(self.p, specs_, rho_arrays=arrs, kappa_deff=deff)
                fb = d['ess_g'] < ESS_MIN
                for k in q:
                    q[k] = np.where(fb, q0[k], q[k])
                dg[f'fallback_{side}'] = float(fb[K0:].mean())
            else:
                q0 = q
            # +inf (no grid knot reaches p) -> unlocalised global quantile of the same scores (design §5)
            for k in q:
                q[k] = np.where(np.isinf(q[k]) & (q[k] > 0), q0[1.0], q[k])
            out[side] = q
            dg[f'inf_{side}'] = {str(k): v for k, v in d['inf_share'].items()}
            dg[f'ess_i_med_{side}'] = float(np.nanmedian(d['ess_i'][K0:]))
            dg[f'ess_g_med_{side}'] = float(np.nanmedian(d['ess_g'][K0:]))
            self.keep_ess = d['ess_i']
        bnd = {k: self.bounds(out['m'][k], out['p'][k], u, base) for k in out['m']}
        return bnd, out, dg

    def localise(self, name, u, W, comps, specs=(1.0,), rho_arrays=None, deff=1.0, base=None):
        """select (tau, lam) on the rho = 1 spec; returns the chosen config's outputs for all specs."""
        Z = CL.states(self.c, comps)
        cc = CL.centroids(Z, K=self.a.K)
        best, rows = None, []
        for lam in LAMS:
            for tau in TAUS:
                bnd, q, dg = self.calibrate(u, W, lam, tau, Z, cc, specs, rho_arrays, deff, base)
                wk, cov = MT.tune_stats(*bnd[1.0], self.Yi, self.lev)
                ok = abs(cov - self.lev) <= 0.01
                key = (0 if ok else 1, wk if ok else abs(cov - self.lev))
                rows.append(dict(tau=tau, lam=lam, wink=wk, cov=cov))
                if best is None or key < best[0]:
                    best = (key, (tau, lam), bnd, q, dg)
        self.info.setdefault('loc', {})[name] = dict(choice=best[1], rows=rows, diag=best[4])
        self.log(f'  {name}: tau, lam = {best[1]}')
        return best[2], best[3]

    # ------------------------------------------------------------------ main
    def run(self):
        c, lev = self.c, self.lev
        full = self.a.set == 'full'
        # ---- W on the unlocalised global method (A0)
        cand = {}
        for W in WS:
            u = self.hist(W)
            bnd, _, _ = self.calibrate(u, W)
            cand[W] = bnd[1.0]
        W, ok, rows = MT.select(cand, self.Yi, lev)
        self.W = W
        self.info['W'] = [W, ok, rows]
        self.log(f'W = {W}')
        uh = self.hist(W)
        Rm, Rp = self.scores(uh)
        deff = max(deff_icc(Rm)[0], deff_icc(Rp)[0])
        self.info['deff'] = deff
        # ---- heterogeneity-aware rho (unlocalised, lam = 1), per tail -> use the mean of the two tails' rho per tail
        rho_m, rhoi_m, t2m = ha_rho(Rm, W, self.p)
        rho_p, rhoi_p, t2p = ha_rho(Rp, W, self.p)
        self.keep['rho_ha_m'] = rho_m[K0:].mean((1, 2)).astype(np.float32)
        self.keep['rho_ha_p'] = rho_p[K0:].mean((1, 2)).astype(np.float32)
        self.info['tau2_med'] = [float(np.nanmedian(t2m)), float(np.nanmedian(t2p))]
        self.log(f'HA rho: median {np.nanmedian(rho_m[K0:]):.3f} / {np.nanmedian(rho_p[K0:]):.3f}, deff {deff:.2f}')
        # ---- raw native (M00) and M04
        if self.track == 'II':
            lo0, hi0 = self.base
            self.record('M00', iv(lo0), iv(hi0), uh, keep_theta=True)
        # ---- A0 family: M01 (rho 1), M02 (rho 0), PP-val grid, PP-n (kappa)
        specs = sorted(set(RHOGRID + [0.25, 0.75])) + [('kappa', k) for k in KAPPAS]
        bnd, q0, dg = self.calibrate(uh, W, specs=specs, deff=deff, rho_arrays={'HA': (rho_m, rho_p)})
        self.info['A0_diag'] = dg
        self.record('M01', *bnd[1.0], uh, keep_theta=True)
        self.record('M02', *bnd[0.0], uh)
        for r in (0.25, 0.5, 0.75):
            self.record(f'PPfix{r}', *bnd[r], uh, with_b=False)
        rv, okv, _ = MT.select({r: bnd[r] for r in RHOGRID}, self.Yi, lev)
        self.info['PPval_rho'] = [rv, okv]
        self.record('PPval', *bnd[rv], uh)
        kv, okk, _ = MT.select({k: bnd[('kappa', k)] for k in KAPPAS}, self.Yi, lev)
        self.info['M10_kappa'] = [kv, okk]
        self.record('M10', *bnd[('kappa', kv)], uh)
        self.record('M15u', *bnd['HA'], uh)                 # unlocalised HA: intensity rule without Layer A
        self.log('A0 family done')
        # ---- online baselines on the A0 distribution
        lo0, hi0 = self.base
        cands = {g: OL.aci(lo0, hi0, uh, Rm, Rp, self.Y, lev, W, g)[:2] for g in (0.005, 0.01, 0.05)}
        g, okg, _ = MT.select(cands, self.Yi, lev)
        self.info['M05_gamma'] = [g, okg]
        self.record('M05', *cands[g], uh)
        cands = {g: OL.tqa_e(lo0, hi0, uh, Rm, Rp, self.Y, lev, W, g) for g in (0.005, 0.01, 0.05)}
        g, okg, _ = MT.select(cands, self.Yi, lev)
        self.info['M16_gamma'] = [g, okg]
        self.record('M16', *cands[g], uh)
        ps_m, ps_p = OL.PooledSorted(Rm, W), OL.PooledSorted(Rp, W)
        q0m = np.full(c['N'], np.median([ps_m.q(K0, s, [self.p])[0] for s in range(S)]))
        q0p = np.full(c['N'], np.median([ps_p.q(K0, s, [self.p])[0] for s in range(S)]))
        rngs = np.nanmedian([np.nanmax(R[1:K0], axis=(0, 2, 3)) - np.nanmin(R[1:K0], axis=(0, 2, 3)) for R in (Rm, Rp)])
        cands = {}
        for lr in (0.01, 0.05, 0.1, 0.5):
            for kk in (0.0, 0.5, 1.0, 2.0):
                cands[(lr, kk)] = OL.pid_pi(lo0, hi0, uh, Rm, Rp, self.Y, lev, W, lr, kk * rngs, q0m=q0m, q0p=q0p)
        g, okg, _ = MT.select(cands, self.Yi, lev)
        self.info['M06_lr_k'] = [list(g), okg]
        self.record('M06', *cands[g], uh)
        cands = None
        self.log('online baselines done')
        # ---- CQR comparators
        if self.track == 'II':
            one = np.ones_like(uh)
            bnd, _, _ = self.calibrate(one, W)
            self.record('M07', *bnd[1.0], one)
        lv, Q = c['lgbq']
        pr = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95)}.get(lev)       # LightGBM quantiles exist for these levels only
        if pr is not None:
            bq = (Q[..., lv.index(pr[0])], Q[..., lv.index(pr[1])])
            bnd, _, _ = self.calibrate(uh, W, base=bq)
            self.record('M07-LGBM' if self.track == 'II' else 'M07', *bnd[1.0], uh)
        # ---- scale ablation (Track II): nat, iqr, fit
        dpos = c['d'] + np.nanmedian(c['d'][1:28])
        feats = [uh, dpos] if self.nat is None else [uh, self.nat, dpos]
        ufit, b = CL.fit_scale(self.e, feats)
        ufit = CL.floor_scale(ufit)
        self.info['fit_coef'] = [float(x) for x in b]
        ufit_d, b2 = CL.fit_scale(self.e, [uh, dpos])
        ufit_d = CL.floor_scale(ufit_d)
        if self.track == 'II' and full:
            for nm, u in (('S-nat', self.nat), ('S-iqr', self.iqr), ('S-fit', ufit)):
                if u is None:
                    continue
                u = CL.floor_scale(u)
                bnd, _, _ = self.calibrate(u, W)
                self.record(nm, *bnd[1.0], u)
            self.log('scale ablation done')
        # ---- Layer-A ablation (rho = 1)
        y_c, d_c = self.yhat, c['d']
        fmstate = self.nat is not None
        if full:
            abl = {'A1': (uh, {'y': y_c}), 'A2': (ufit_d, None), 'A3': (uh, {'d': d_c, 'y': y_c})}
            if fmstate:
                abl.update({'A4': (ufit_d, {'d': d_c, 'y': y_c}), 'A6': (uh, {'nu': np.log(self.nat), 'y': y_c}),
                            'A7': (uh, {'nu': np.log(self.nat), 'd': d_c, 'y': y_c})})
            for nm, (u, comps) in abl.items():
                if comps is None:
                    bnd, _, _ = self.calibrate(u, W)
                else:
                    bnd, _ = self.localise(nm, u, W, comps)
                self.record(nm, *bnd[1.0], u)
            self.log('Layer-A ablation done')
        # ---- proposed Layer A (M09 = A8 for FM state backbones, A4 otherwise) with pooling variants
        if fmstate:
            u9, comps9 = ufit, {'nu': np.log(self.nat), 'd': d_c, 'y': y_c}
        else:
            u9, comps9 = ufit_d, {'d': d_c, 'y': y_c}
        R9m, R9p = self.scores(u9)
        hr_m, hri_m, _ = ha_rho(R9m, W, self.p)
        hr_p, hri_p, _ = ha_rho(R9p, W, self.p)
        specs9 = [1.0, 0.0] + [('kappa', k) for k in KAPPAS]
        bnd9, q9 = self.localise('M09', u9, W, comps9, specs9, {'HA': (hr_m, hr_p), 'HAi': (hri_m, hri_p)}, deff)
        tag9 = 'A8' if fmstate else 'A4'
        self.record('M09', *bnd9[1.0], u9, keep_theta=False)
        if full:
            self.res[tag9] = self.res['M09']; self.res[tag9 + '+B'] = self.res['M09+B']
        k11, ok11, _ = MT.select({k: bnd9[('kappa', k)] for k in KAPPAS}, self.Yi, lev)
        self.info['M11_kappa'] = [k11, ok11]
        self.record('M11', *bnd9[('kappa', k11)], u9, keep_theta=True)
        self.res['M12'], self.res['M13'], self.res['M14'] = self.res['M09+B'], self.res['M10+B'], self.res['M11+B']
        self.record('M15', *bnd9['HA'], u9)
        self.record('M15i', *bnd9['HAi'], u9)
        # EBq: direct quantile shrinkage between the own (rho 0) and LOO-global (rho 1) quantiles with rho_HA
        qm = np.where(np.isfinite(q9['m'][0.0]), (1 - hr_m[..., None]) * q9['m'][0.0] + hr_m[..., None] * q9['m'][1.0],
                      q9['m'][1.0])
        qp = np.where(np.isfinite(q9['p'][0.0]), (1 - hr_p[..., None]) * q9['p'][0.0] + hr_p[..., None] * q9['p'][1.0],
                      q9['p'][1.0])
        self.record('EBq', *self.bounds(qm, qp, u9), u9)
        self.log('M09-M15 done')
        # ---- feature CQR (Layer-A ablation by quantile regression)
        if full:
            fc = {'Q-d': {'y': y_c, 'd': d_c}}
            if fmstate:
                fc.update({'Q-nu': {'y': y_c, 'nu': np.log(self.nat)}, 'Q-nud': {'y': y_c, 'nu': np.log(self.nat), 'd': d_c}})
            for nm, comps in fc.items():
                base = self._qr_base(uh, comps)
                bnd, _, _ = self.calibrate(uh, W, base=base)
                self.record(nm, *bnd[1.0], uh)
            self.log('feature CQR done')
        return self.save()

    def _qr_base(self, u, comps):
        """linear quantile regression of the per-tail scores on ECDF-normalised states (days 8..27, pooled,
        subsample 30k), then base shifted by u * fitted quantile."""
        from sklearn.linear_model import QuantileRegressor
        Z = CL.states(self.c, comps)
        Rm, Rp = self.scores(u)
        rng = np.random.default_rng(0)
        fit_days = slice(K0, 28)
        X = Z[fit_days].reshape(-1, Z.shape[-1]); ok = np.isfinite(X).all(1)
        lo0, hi0 = self.base
        out = []
        for R, b0, sgn in ((Rm, lo0, -1), (Rp, hi0, 1)):
            y = R[fit_days].ravel()
            m = ok & np.isfinite(y)
            ii = rng.choice(np.flatnonzero(m), min(30000, m.sum()), replace=False)
            qr = QuantileRegressor(quantile=self.p, alpha=0.0, solver='highs').fit(X[ii], y[ii])
            f = qr.predict(np.nan_to_num(Z.reshape(-1, Z.shape[-1]))).reshape(Z.shape[:4])
            out.append(b0 + sgn * u * f)
        return tuple(out)

    def save(self):
        a = self.a
        od = os.path.join(HERE, CL_RES, 'raw', a.cell + ('_smoke' if a.smoke else ''))
        os.makedirs(od, exist_ok=True)
        tag = f'{a.bb}_{a.level}'
        arr = {f'{m}|{k}': v for m, r in self.res.items() for k, v in r.items() if isinstance(v, np.ndarray)}
        arr.update({f'nbin|{k}': v for k, v in self.nbin.items()})
        arr.update(self.keep)
        np.savez_compressed(os.path.join(od, tag + '.npz'), **arr)
        rows = []
        for m, r in self.res.items():
            s = MT.summarize(r, self.lev, self.nbin)
            s.update(method=m, cross=r['cross'], inf=r['inf'])
            rows.append(s)
        df = pd.DataFrame(rows)
        df.insert(0, 'level', a.level); df.insert(0, 'bb', a.bb); df.insert(0, 'cell', a.cell)
        sd = os.path.join(HERE, CL_RES, 'summary' + ('_smoke' if a.smoke else ''))
        os.makedirs(sd, exist_ok=True)
        df.to_csv(os.path.join(sd, f'{a.cell}_{tag}.csv'), index=False)
        self.info['seconds'] = round(time.time() - self.t0, 1)
        json.dump(self.info, open(os.path.join(od, tag + '.json'), 'w'), indent=1, default=str)
        self.log(f'saved {len(self.res)} methods')
        return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--bb', required=True)
    ap.add_argument('--level', type=float, default=0.9)
    ap.add_argument('--smoke', type=int, default=0)
    ap.add_argument('--set', default='full', choices=['full', 'core'])
    ap.add_argument('--K', type=int, default=256)
    a = ap.parse_args()
    df = Task(a).run()
    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print(df[['method', 'cover', 'miss_lo', 'miss_hi', 'rmsce', 'within5', 'wink', 'sce_max_d', 'inf']]
              .round(4).to_string(index=False))


if __name__ == '__main__':
    main()
