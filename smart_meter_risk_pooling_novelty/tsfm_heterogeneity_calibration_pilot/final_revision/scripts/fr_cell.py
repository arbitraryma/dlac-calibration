"""Final scientific revision (POST HOC; every arm below is exploratory or a retrospective sensitivity analysis).

One (cell, backbone, level) task. Runs the UNCHANGED calibration code path of final_validation/scripts/fv_cell.py
(FVTask) with the hyper-parameters the main run stored (results/raw/<cell>/<bb>_<lev>.json) and adds:

  mode main (default)
    M01, M03            Global-CP, Global-CP + L2 (stored eta)              -> reproduction check vs stored fv arrays
    M09, M12            Global-CP + L1, DLAC (stored tau, lam, eta)         -> reproduction check
    M07, M07+B          CQR and CQR + Layer 2 (NEW; eta selected on tuning days by the original rule)
    R3, R5, R10 (+B)    Layer-1 scale safeguard (NEW): u = u_hist * clip(u_L1 / u_hist, 1/c, c); same (tau, lam) as
                        M09, eta selected on tuning days; tuning-day stats stored so c can be selected afterwards
    D0, D2, D4 (+B)     reduced disagreement ensembles (NEW): no disagreement / SD of {Global LightGBM, Chronos-2} /
                        SD of {Global Ridge, Global LightGBM, Chronos-2, TimesFM-2.5}; full set (7) = M09/M12
                        (skipped when --ens 0, e.g. Full London)
    per method          crossing share and the interval score after endpoint sorting (repair of reported intervals)
    per unit            diagnostics: training mean / SD (kWh), share of near-zero pre-test readings, Layer-1 scale
                        ratio u_L1 / u_hist on test days (median, max), max |state z| on test days
  mode policy (--tau t): cost-sensitive procurement quantile (SSEN). One-sided upper level p = t (two-sided level
    2 t - 1, both tails at p), W and (tau, lam) from the stored 0.9 selection, eta re-selected on tuning days at the new
    level. Saves the test-day upper bounds in kWh per meter (format of analysis/overload_alert/oa_bounds.py).

Nothing in hcal/, scripts/ or final_validation/ is edited. Backbones are not retrained.

  python final_revision/scripts/fr_cell.py --cell ssen_w0 --bb F03 --level 0.9
  FLV_MODE=A FLV_N=all FLV_WORKERS=4 python final_revision/scripts/fr_cell.py --cell london_w0 --bb F05 --level 0.9 \
      --ens 0 --root full
  python final_revision/scripts/fr_cell.py --cell ssen_w0 --bb F03 --mode policy --tau 0.9293
  --full 1 (POST HOC, 18 Dec): also native + L2, CQR on native quantiles, ACI, AgACI, PID, PID-SC, CondCP (+ L2) at
    the policy level with the stored 0.9 settings (eta re-selected); --tau 0.95 gives policy A (used for CQR + L2,
    which the original policy-A pricing lacked). Output tag <bb>_p<tau>_full.
"""
import argparse, importlib.util, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FR = os.path.join(HERE, 'final_revision')


def setup(bb):
    os.chdir(HERE)
    if os.environ.get('FLV_MODE'):
        sys.path.insert(0, os.path.join(HERE, 'full_london_validation', 'scripts'))
        import flv_lib as FLL
        FLL.install(parallel=True)
    if bb == 'F09':
        p = os.path.join(HERE, 'applied_energy_revision', 'scripts', 'ae_ptst_cell.py')
        spec = importlib.util.spec_from_file_location('ae_ptst_cell', p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
    for p in (HERE, os.path.join(HERE, 'final_validation'), os.path.join(HERE, 'final_validation', 'scripts'),
              os.path.join(HERE, 'scripts')):
        sys.path.insert(0, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--bb', required=True)
    ap.add_argument('--level', type=float, default=0.9)
    ap.add_argument('--mode', default='main', choices=['main', 'policy'])
    ap.add_argument('--tau', type=float, default=None)
    ap.add_argument('--ens', type=int, default=1)
    ap.add_argument('--root', default='base')
    ap.add_argument('--K', type=int, default=256)
    ap.add_argument('--full', type=int, default=0)
    a = ap.parse_args()
    setup(a.bb)
    import fv_cell as FC
    from fv_cell import FVTask, iv, CL, MT, OL, FL, K0, S

    class FRTask(FVTask):
        def __init__(self, a):
            a.abl, a.lag = 0, 0
            super().__init__(a)
            self.extra, self.tune, self.U = {}, {}, {}

        def put(self, name, lo, hi):
            super().put(name, lo, hi)
            T = self.T
            L, Hh = MT.cap_infinite(lo, hi)[:2]
            L, Hh, Yt = L[MT.JTEST], Hh[MT.JTEST], T.Yi[MT.JTEST]
            cr = L > Hh
            Ls, Hs = np.minimum(L, Hh), np.maximum(L, Hh)
            self.extra[f'{name}|ncross'] = cr.sum((2, 3)).astype(np.int16)
            self.extra[f'{name}|wk_sorted'] = MT.winkler(Ls, Hs, Yt, T.lev).sum((2, 3)).astype(np.float32)
            self.extra[f'{name}|cov_sorted'] = ((Yt >= Ls) & (Yt <= Hs)).sum((2, 3)).astype(np.int16)
            self.tune[name] = MT.tune_stats(lo, hi, T.Yi, T.lev)
            if a.mode == 'policy':
                sd, mu = self.kwh
                u = hi[FL.JTEST] * sd + mu
                self.U[name] = u.reshape(u.shape[0], u.shape[1], -1).astype(np.float32)

        def layer1(self, d, info, deff):
            """Layer-1 scale (unfloored ratio kept for diagnostics), states and centroids for disagreement d."""
            T, c, uh = self.T, self.T.c, self.uh
            feats = [uh] + ([T.nat] if T.nat is not None else [])
            comps = {}
            if T.nat is not None:
                comps['nu'] = np.log(T.nat)
            if d is not None:
                feats.append(d + np.nanmedian(d[1:28]))
                comps['d'] = d
            comps['y'] = T.yhat
            u9 = CL.floor_scale(CL.fit_scale(T.e, feats)[0])
            Z = CL.states(c, comps)
            cc = CL.centroids(Z, K=a.K)
            return u9, Z, cc

        def run_main(self):
            T, info, W, uh = self.T, self.info, self.W, self.uh
            c, lev = T.c, T.lev
            eta = {k: v[0] for k, v in info['eta'].items()}
            deff = info['deff']
            tau, lam = info['loc']['M09']['choice']
            if T.track == 'II':
                self.put_b('M00', iv(T.base[0]), iv(T.base[1]), uh, eta.get('M00', 0.0))
                self.out['M04'] = self.out.pop('M00+B'); self.extra_rename('M00+B', 'M04')
            self.tic(); bnd, _, _ = T.calibrate(uh, W); self.toc('M01_calibrate')
            self.put_b('M01', *bnd[1.0], uh, eta['M01'])
            self.out['M03'] = self.out.pop('M01+B'); self.extra_rename('M01+B', 'M03')
            self.check('M01', 'M01'); self.check('M03', 'M03')
            # ---- CQR and CQR + Layer 2 (eta selected on tuning days)
            self.tic()
            if T.track == 'II':
                uc = np.ones_like(uh); bnd, _, _ = T.calibrate(uc, W)
            else:
                lv, Q = c['lgbq']
                pr = {0.8: (0.1, 0.9), 0.9: (0.05, 0.95)}[lev]
                uc = uh
                bnd, _, _ = T.calibrate(uh, W, base=(Q[..., lv.index(pr[0])], Q[..., lv.index(pr[1])]))
            self.toc('M07_calibrate')
            self.put_b('M07', *bnd[1.0], uc)
            self.check('M07', 'M07')
            # ---- Layer 1 as stored (full disagreement set), DLAC
            self.tic(); u9, Z, cc = self.layer1(c['d'], info, deff); self.toc('M09_states')
            self.tic(); b9, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=deff); self.toc('M09_cal')
            self.put_b('M09', *b9[1.0], u9, eta['M09'])
            self.out['M12'] = self.out.pop('M09+B'); self.extra_rename('M09+B', 'M12')
            self.check('M09', 'M09'); self.check('M12', 'M12')
            b9 = None
            # ---- diagnostics of the scale ratio
            ratio = u9 / uh
            J = slice(28, 56)
            self.diag = dict(ratio_med=np.nanmedian(ratio[J], axis=(0, 2, 3)), ratio_max=np.nanmax(ratio[J], axis=(0, 2, 3)),
                             zmax=np.nanmax(np.abs(Z[J]), axis=(0, 2, 3, 4)))
            sd, mu = c['sd_load'][None, :, None, None], c['mean_load'][None, :, None, None]
            ypre = T.Y[:28] * sd + mu
            self.diag.update(zero_frac=np.nanmean(np.abs(ypre) < 0.0005, axis=(0, 2, 3)),
                             nonzero_n=np.sum(np.abs(ypre) >= 0.0005, axis=(0, 2, 3)),
                             sd_load=c['sd_load'], mean_load=c['mean_load'])
            # mechanism diagnostics: state occupancy, scale attenuation, drift of the unit's error scale
            dlab = self.strata['d'][MT.JTEST]
            ae = np.abs(T.e)
            self.diag.update(occ_top=(dlab == 9).mean((0, 2, 3)), occ_top3=(dlab >= 7).mean((0, 2, 3)),
                             occ_bot3=(dlab <= 2).mean((0, 2, 3)),
                             ratio_test_mean=np.nanmean(u9[J], axis=(0, 2, 3)) / np.nanmean(uh[J], axis=(0, 2, 3)),
                             drift=np.nanmean(ae[J], axis=(0, 2, 3)) / np.nanmean(ae[8:28], axis=(0, 2, 3)),
                             abse_over_uh=np.nanmean(ae[J], axis=(0, 2, 3)) / np.nanmean(uh[J], axis=(0, 2, 3)))
            self.meta['scale_fit_coef'] = [float(x) for x in CL.fit_scale(T.e, [uh] + ([T.nat] if T.nat is not None
                                                                                   else []) + [c['d'] + np.nanmedian(c['d'][1:28])])[1]]
            act = {}
            for cm in (3, 5, 10):
                act[cm] = dict(hi=float((ratio[J] > cm).mean()), lo=float((ratio[J] < 1 / cm).mean()),
                               unit_any=float(((ratio[J] > cm) | (ratio[J] < 1 / cm)).any((0, 2, 3)).mean()))
                ur = uh * np.clip(ratio, 1 / cm, cm)
                self.tic()
                br, _, _ = T.calibrate(ur, W, lam, tau, Z, cc, specs=[1.0], deff=deff)
                self.toc(f'R{cm}_cal')
                self.put_b(f'R{cm}', *br[1.0], ur)
                br = None
            self.meta['safeguard_activation'] = act
            # ---- reduced disagreement ensembles
            if a.ens:
                E = c['err']
                ens = {'D0': None, 'D2': np.stack([E['F03'], E['F07m']], -1).std(-1),
                       'D4': np.stack([E['F01'], E['F03'], E['F07m'], E['F08']], -1).std(-1)}
                for nm, dd in ens.items():
                    self.tic()
                    ue, Ze, cce = self.layer1(dd, info, deff)
                    be, _, _ = T.calibrate(ue, W, lam, tau, Ze, cce, specs=[1.0], deff=deff)
                    self.toc(f'{nm}_cal')
                    self.put_b(nm, *be[1.0], ue)
                    be = None

        def run_policy(self):
            """cost-sensitive upper quantile p = a.tau (both tails at p)."""
            T, info, W = self.T, self.info, self.W
            c = T.c
            t = a.tau
            T.p, T.lev = t, 2 * t - 1
            self.meta['policy'] = dict(p=t, two_sided_level=T.lev, W=W, loc=info['loc']['M09']['choice'])
            if T.track == 'II':
                lv, Zq = c['nq'][T.fm]
                hi_lv = max(x for x in lv if x <= t + 1e-9); lo_lv = min(x for x in lv if x >= 1 - t - 1e-9)
                T.base = (Zq[..., lv.index(lo_lv)], Zq[..., lv.index(hi_lv)])
                self.meta['policy'].update(native_base_levels=[lo_lv, hi_lv], native_exact=abs(hi_lv - t) < 1e-6)
                self.put('M00', iv(T.base[0]), iv(T.base[1]))
            uh = self.uh
            deff = info['deff']
            tau, lam = info['loc']['M09']['choice']
            bnd, _, _ = T.calibrate(uh, W)
            self.put_b('M01', *bnd[1.0], uh)
            self.out['M03'] = self.out.pop('M01+B'); self.extra_rename('M01+B', 'M03')
            if T.track == 'I':
                lv, Q = c['lgbq']
                hi_lv = [x for x in lv if x <= t + 1e-9]; lo_lv = [x for x in lv if x >= 1 - t - 1e-9]
                if hi_lv and lo_lv:
                    bq = (Q[..., lv.index(min(lo_lv))], Q[..., lv.index(max(hi_lv))])
                    bnd, _, _ = T.calibrate(uh, W, base=bq)
                    self.put_b('M07', *bnd[1.0], uh)
                    self.meta['policy']['cqr_base_levels'] = [min(lo_lv), max(hi_lv)]
            u9, Z, cc = self.layer1(c['d'], info, deff)
            b9, _, _ = T.calibrate(u9, W, lam, tau, Z, cc, specs=[1.0], deff=deff)
            self.put_b('M09', *b9[1.0], u9)
            self.out['M12'] = self.out.pop('M09+B'); self.extra_rename('M09+B', 'M12')
            b9 = u9 = Z = cc = None
            if a.full:
                self.run_policy_rest()

        def run_policy_rest(self):
            """POST HOC (--full 1): the remaining priced calibrators at the policy level, by the code path of
            final_validation/scripts/fv_cell.py. Stored settings from the 0.9 selection: ACI gamma, PID (lr, k),
            PID-SC (lr, k) and the AgACI gamma grid; eta of every +L2 arm re-selected on tuning days. No other choice."""
            T, info, W, uh = self.T, self.info, self.W, self.uh
            c, lev = T.c, T.lev
            lo0, hi0 = T.base
            Rm, Rp = T.scores(uh)
            if T.track == 'II':
                self.put_b('M00', iv(lo0), iv(hi0), uh)                  # M00 already recorded; adds M04
                self.out['M04'] = self.out.pop('M00+B'); self.extra_rename('M00+B', 'M04')
                bnd, _, _ = T.calibrate(np.ones_like(uh), W)
                self.put('M07', *bnd[1.0])
            g5 = info['M05_gamma'][0]
            experts = {g: OL.aci(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, g)[:2] for g in sorted(set(FL.AGACI_GAMMAS + [g5]))}
            self.put('M05', *experts[g5])
            ex = [MT.cap_infinite(*experts[g])[:2] for g in FL.AGACI_GAMMAS]
            self.put('AgACI', *FL.agaci(ex, T.Yi, lev, iv(uh)))
            experts = ex = None
            ps_m, ps_p = OL.PooledSorted(Rm, W), OL.PooledSorted(Rp, W)
            q0m = np.full(c['N'], np.median([ps_m.q(K0, s, [T.p])[0] for s in range(S)]))
            q0p = np.full(c['N'], np.median([ps_p.q(K0, s, [T.p])[0] for s in range(S)]))
            rngs = np.nanmedian([np.nanmax(R[1:K0], axis=(0, 2, 3)) - np.nanmin(R[1:K0], axis=(0, 2, 3)) for R in (Rm, Rp)])
            lr, kk = info['M06_lr_k'][0]
            self.put('M06', *OL.pid_pi(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, lr, kk * rngs, q0m=q0m, q0p=q0p))
            l_sc, k_sc = self.fv_meta['PIDSC_lr_k'][0]
            al2 = (1 - lev) / 2
            sc = [FL.own_quantile(Rm, W, 1 - al2), FL.own_quantile(Rp, W, 1 - al2)]
            self.put('PID-SC', *FL.pid_sc(lo0, hi0, uh, Rm, Rp, T.Y, lev, W, l_sc, k_sc * rngs, sc=sc))
            sc = None
            Fx = FL.cc_features(c, T.yhat, T.nat)
            fm_ = FL.cc_lin(Rm, Fx, W, T.p); fp_ = FL.cc_lin(Rp, Fx, W, T.p)
            self.put_b('CC', iv(lo0 - uh * fm_), iv(hi0 + uh * fp_), uh)
            self.meta['policy'].update(full=True, stored=dict(M05_gamma=g5, M06_lr_k=[lr, kk], PIDSC_lr_k=[l_sc, k_sc]))

        def extra_rename(self, old, new):
            for k in list(self.extra):
                if k.startswith(old + '|'):
                    self.extra[new + k[len(old):]] = self.extra.pop(k)
            if old in self.tune:
                self.tune[new] = self.tune.pop(old)
            if old in self.U:
                self.U[new] = self.U.pop(old)

        def check(self, name, ref):
            if f'{name}|wk' in self.ref_fv.files and name in self.out:
                self.meta.setdefault('repro_maxabs_wk', {})[name] = float(
                    np.abs(self.out[name]['wk'].astype(float) - self.ref_fv[f'{name}|wk'].astype(float)).max())

        def save_fr(self):
            sub = 'fr' if a.mode == 'main' else 'policy'
            tag = f'{a.bb}_{a.level}' if a.mode == 'main' else f'{a.bb}_p{a.tau:.4f}' + ('_full' if a.full else '')
            od = os.path.join(FR, 'work', sub, a.root, a.cell)
            os.makedirs(od, exist_ok=True)
            keep_s = ('s_d|', 's_level|', 's_vol|', 's_ramp|', 's_slot|', 's_weekend|')
            arr = {f'{m}|{k}': v for m, r in self.out.items() for k, v in r.items()
                   if isinstance(v, np.ndarray) and (not k.startswith('s_') or k.startswith(keep_s))}
            arr.update(self.extra)
            arr.update({f'nstrat|{k}': v for k, v in self.nstrat.items()})
            arr.update({f'diag|{k}': np.asarray(v) for k, v in getattr(self, 'diag', {}).items()})
            arr['ids'] = np.array(self.T.c['ids'])
            if a.mode == 'policy':
                arr.update({f'U|{m}': u for m, u in self.U.items()})
                ykwh = self.ykwh[FL.JTEST]
                arr['ykwh'] = ykwh.reshape(ykwh.shape[0], ykwh.shape[1], -1).astype(np.float32)
                arr['td'] = np.int64(self.meta['td'])
            np.savez_compressed(os.path.join(od, tag + '.npz'), **arr)
            self.meta.update(seconds_total=round(time.time() - self.T.t0, 1),
                             time={k: round(v, 3) for k, v in self.time.items()},
                             peak_rss_gb=round(__import__('resource').getrusage(
                                 __import__('resource').RUSAGE_SELF).ru_maxrss / 2 ** 20, 2),
                             N=int(self.T.c['N']), tune=self.tune, eta_sel=self.meta.get('eta'),
                             inf={m: r['inf'] for m, r in self.out.items()},
                             status='POST HOC final scientific revision (exploratory / retrospective)')
            json.dump(self.meta, open(os.path.join(od, tag + '.json'), 'w'), indent=1, default=str)
            print('saved', sorted(self.out), 'repro', self.meta.get('repro_maxabs_wk'), flush=True)

    t = FRTask(a)
    ref = os.path.join(HERE, FC.RES, 'fv', a.cell, f'{a.bb}_{a.level}.npz')
    t.ref_fv = np.load(ref) if os.path.exists(ref) else type('NoRef', (), {'files': []})()
    t.fv_meta = json.load(open(ref[:-4] + '.json')) if os.path.exists(ref[:-4] + '.json') else {}
    if a.mode == 'main':
        t.run_main()
    else:
        t.run_policy()
    t.save_fr()


if __name__ == '__main__':
    main()
