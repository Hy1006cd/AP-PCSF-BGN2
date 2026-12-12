# -*- coding: utf-8 -*-
"""E3: exact area conservation and the naive/L comparison.

Main grid: ellipse/flower/circle, n=1..4, N=256, M=320, T=1, schemes
APB (sp), L (l) and naive.  The nonconvex flower is not robust for these
schemes; failures are recorded (expected_fail / scheme_fail), and a
BGN1-AGA baseline (sign-preserving g for even n, homotopy) supplies the
area evidence there.

Additional sub-studies:
  * scaling: ellipse, N=256/512, T=0.2, M=160..1280, L(n=2), naive(n=2,3):
    area-error slope and the O(h^2) spatial floor;
  * regression: ellipse, n=1, N=2048, T=0.25, M=20..160, APB vs L; the
    difference is the time-average O(tau^2) plus the spatial-pairing
    O(h^2) offset (P1-1), not a bug.

Every run records the final Newton/linear residual and a dense
condition-number estimate of the final Jacobian (D10).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import geometry as geo
import metrics

CONFIG = dict(
    shapes=['ellipse', 'flower', 'circle'],
    ns=[1, 2, 3, 4],
    N=256, T=1.0, M=320,
    schemes=['sp', 'l', 'naive'],
    newton_tol=1e-12, newton_maxit=20, flower_maxit=50,
    scaling=dict(Ns=[256, 512], T=0.2, Ms=[160, 320, 640, 1280],
                 cases=[('l', 2), ('naive', 2), ('naive', 3)]),
    regression=dict(shape='ellipse', n=1, T=0.25, Ms=[20, 40, 80, 160],
                    N_main=2048, N_compare=512, schemes=['sp', 'l']),
)
NAMES = {'sp': 'APB', 'l': 'L', 'naive': 'naive', 'be': 'BGN1AGA'}


def _nan():
    return float('nan')


def _run(name, shape, N, T, M, n, scheme, variant=False, maxit=20,
         diagnostics=True, extra=None):
    """Run one case; return (out, manifest, record).  Never raises."""
    rec = dict(name=name, shape=shape, N=N, T=T, M=M, tau=T / M, n=n,
               scheme=scheme, variant='g' if variant else 'plain',
               area_rel_max=_nan(), newton_residual_max=_nan(),
               newton_fail=0, solver_stagnation=False,
               cond_est=_nan(), linear_residual_final=_nan(),
               mesh_ratio_max=_nan(), mesh_ratio_final=_nan(),
               wall_s=_nan(), status='fail', failure_flags=[],
               reason='')
    try:
        out, man = common.run_case(
            name, shape, N, T, M, n, scheme=scheme,
            regularization=False, sign_preserving=variant,
            newton_tol=CONFIG['newton_tol'], newton_maxit=maxit,
            strict=False, diagnostics=diagnostics, extra=extra)
    except Exception as exc:                       # noqa: BLE001
        rec['reason'] = f"{type(exc).__name__}: {exc}"[:300]
        rec['failure_flags'] = ['F_NEWTON']
        rec['exception'] = True
        return None, None, rec
    rec.update(
        area_rel_max=float(man.get('area_rel_max', _nan())),
        newton_residual_max=float(man.get('newton_residual_max', _nan())),
        newton_fail=int(man.get('newton_fail', 0)),
        solver_stagnation=bool(man.get('solver_stagnation', False)),
        cond_est=float(man.get('cond_est', _nan())),
        linear_residual_final=float(man.get('linear_residual_final', _nan())),
        mesh_ratio_max=float(man.get('mesh_ratio_max', _nan())),
        wall_s=float(man.get('wall_s', _nan())),
        failure_flags=common.failure_flags(man),
    )
    rec['mesh_ratio_final'] = float(out['diag'][-1]['mesh_ratio'])
    bounded = (np.isfinite(rec['area_rel_max'])
               and np.isfinite(rec['mesh_ratio_max'])
               and rec['mesh_ratio_max'] <= 20.0
               and rec['area_rel_max'] <= 1e-2)
    rec['status'] = 'ok' if bounded else 'fail'
    return out, man, rec


def _classify(rec, shape, scheme, n):
    """Assign status from boundedness and flags (see 失败判据.md)."""
    area = rec['area_rel_max']
    psi = rec['mesh_ratio_max']
    bounded = (np.isfinite(area) and np.isfinite(psi)
               and psi <= 20.0 and area <= 1e-2)
    if rec.get('exception') or not bounded:
        if shape == 'flower':
            return 'expected_fail'
        if scheme in ('l', 'naive') and n >= 3:
            return 'scheme_fail'
        return 'fail'
    if rec['newton_fail'] > 0 and not rec['solver_stagnation']:
        return 'fail'
    if rec['newton_fail'] > 0:
        return 'ok_stagnation'
    return 'ok'


def _fit_slope(Ms, errs, floor=None):
    """log-log slope over points above the floor; return (slope, used_Ms)."""
    Ms = np.asarray(Ms, dtype=float)
    errs = np.asarray(errs, dtype=float)
    good = np.isfinite(errs) & (errs > 0)
    if floor is not None and np.isfinite(floor) and floor > 0:
        good &= errs >= 2.0 * floor
    if good.sum() < 2:
        return _nan(), []
    slope = float(np.polyfit(np.log(Ms[good]), np.log(errs[good]), 1)[0])
    return slope, [float(m) for m in Ms[good]]


def _adjacent_orders(Ms, errs):
    out = []
    for i in range(len(Ms) - 1):
        if (np.isfinite(errs[i]) and np.isfinite(errs[i + 1])
                and errs[i] > 0 and errs[i + 1] > 0):
            out.append(float(np.log(errs[i] / errs[i + 1])
                             / np.log(Ms[i + 1] / Ms[i])))
        else:
            out.append(_nan())
    return out


def run_main(entries, cases):
    N, T, M = CONFIG['N'], CONFIG['T'], CONFIG['M']
    for shape in CONFIG['shapes']:
        for n in CONFIG['ns']:
            for scheme in CONFIG['schemes']:
                variant = (shape == 'flower' and n % 2 == 0)
                tag = '_g' if variant else ''
                name = (f"e3_{shape}_n{n}_N{N}_M{M}_{scheme}{tag}")
                out, man, rec = _run(name, shape, N, T, M, n, scheme,
                                     variant=variant,
                                     maxit=CONFIG['newton_maxit'])
                rec['status'] = _classify(rec, shape, scheme, n)
                cases.append(rec)
                if man is not None:
                    man['status'] = rec['status']
                    man['failure_flags'] = rec['failure_flags']
                    entries.append(man)
                print(f"[E3] {shape:7s} n={n} {scheme:5s}: {rec['status']:14s} "
                      f"eA={rec['area_rel_max']:.2e} "
                      f"Psi={rec['mesh_ratio_final']:.2f}")
    # BGN1-AGA baseline on the flower (area-exact, robust)
    for n in CONFIG['ns']:
        variant = (n % 2 == 0)
        tag = '_g' if variant else ''
        name = f"e3_flower_n{n}_N{N}_M{M}_be{tag}"
        out, man, rec = _run(name, 'flower', N, T, M, n, 'be',
                             variant=variant,
                             maxit=CONFIG['flower_maxit'],
                             extra=dict(role='flower_area_baseline'))
        rec['status'] = _classify(rec, 'flower', 'be', n)
        cases.append(rec)
        if man is not None:
            man['status'] = rec['status']
            man['failure_flags'] = rec['failure_flags']
            entries.append(man)
        print(f"[E3] flower  n={n} BGN1AGA: {rec['status']:14s} "
              f"eA={rec['area_rel_max']:.2e} "
              f"Psi={rec['mesh_ratio_final']:.2f}")


def run_scaling():
    cfg = CONFIG['scaling']
    rows = []
    for N in cfg['Ns']:
        for scheme, n in cfg['cases']:
            errs = []
            for M in cfg['Ms']:
                name = f"e3_scale_{scheme}_n{n}_N{N}_M{M}"
                out, man, rec = _run(name, 'ellipse', N, cfg['T'], M, n,
                                     scheme, diagnostics=False)
                errs.append(rec['area_rel_max'])
                rows.append(dict(name=name, N=N, scheme=scheme, n=n, M=M,
                                 tau=cfg['T'] / M, T=cfg['T'],
                                 area_rel_max=rec['area_rel_max'],
                                 status=rec['status'],
                                 mesh_ratio_final=rec['mesh_ratio_final']))
            floor = float(np.nanmin(errs)) if len(errs) else _nan()
            slope_all, used_all = _fit_slope(cfg['Ms'], errs, floor=None)
            slope_floor, used_floor = _fit_slope(cfg['Ms'], errs, floor=floor)
            orders = _adjacent_orders(cfg['Ms'], errs)
            for r in rows[-len(cfg['Ms']):]:
                r['fit_slope'] = slope_floor
                r['fit_Ms'] = used_floor
                r['fit_all'] = slope_all
                r['fit_Ms_all'] = used_all
                r['floor'] = floor
                r['adjacent_orders'] = orders
            print(f"[E3 scale] N={N} {scheme} n={n}: "
                  + " ".join(f"{e:.2e}" for e in errs)
                  + f"  floor={floor:.2e} fit_floor={slope_floor:.2f} "
                  + f"fit_all={slope_all:.2f}")
    return rows


def run_regression():
    cfg = CONFIG['regression']
    rows = []
    for N in (cfg['N_main'], cfg['N_compare']):
        for M in cfg['Ms']:
            out, man, rec = _run(f"e3_reg_sp_n1_N{N}_M{M}", cfg['shape'],
                                 N, cfg['T'], M, cfg['n'], 'sp',
                                 diagnostics=False)
            outl, manl, recl = _run(f"e3_reg_l_n1_N{N}_M{M}", cfg['shape'],
                                    N, cfg['T'], M, cfg['n'], 'l',
                                    diagnostics=False)
            if out is None or outl is None:
                continue
            d = metrics.manifold_distance(out['X'], outl['X'])
            A_sp = geo.signed_area(out['X'])
            A_l = geo.signed_area(outl['X'])
            X0, _ = common.init_curve(cfg['shape'], N)
            A0 = geo.signed_area(X0)
            rows.append(dict(name=f"e3_reg_N{N}_M{M}", N=N, M=M,
                             tau=cfg['T'] / M, T=cfg['T'],
                             dM=float(d), area_diff=float(abs(A_sp - A_l) / A0),
                             area_sp=float(rec['area_rel_max']),
                             area_l=float(recl['area_rel_max'])))
            print(f"[E3 reg] N={N} M={M}: dM={d:.2e} "
                  f"dA={abs(A_sp - A_l) / A0:.2e}")
    # L and naive are algebraically identical at n=1; confirm one case.
    out_l, _, _ = _run("e3_reg_l_n1_identity", cfg['shape'], cfg['N_compare'],
                       cfg['T'], 80, 1, 'l', diagnostics=False)
    out_n, _, _ = _run("e3_reg_naive_n1_identity", cfg['shape'],
                       cfg['N_compare'], cfg['T'], 80, 1, 'naive',
                       diagnostics=False)
    identity = _nan()
    if out_l is not None and out_n is not None:
        identity = float(metrics.manifold_distance(out_l['X'], out_n['X']))
    return rows, identity


def main():
    common.ensure_dirs()
    entries, cases = [], []
    run_main(entries, cases)
    scale_rows = run_scaling()
    reg_rows, identity = run_regression()
    summary = dict(
        experiment='E3_area', config=CONFIG, cases=cases,
        scaling=scale_rows, regression=reg_rows,
        regression_identity_dM=identity,
        n_tests=len(cases),
    )
    common.save_json(summary, os.path.join(common.PROC, 'e3_area.json'))
    common.append_manifest('e3_area', entries)

    hdr = ['shape', 'scheme', 'n', 'N', 'M', 'tau', 'variant',
           'area_rel_max', 'newton_res_max', 'newton_fail',
           'linear_res_final', 'cond_est', 'Psi_max', 'Psi_final',
           'status', 'failure_flags']
    rows = [[r['shape'], NAMES.get(r['scheme'], r['scheme']), r['n'],
             r['N'], r['M'], f"{r['tau']:.3e}", r['variant'],
             f"{r['area_rel_max']:.6e}", f"{r['newton_residual_max']:.3e}",
             r['newton_fail'], f"{r['linear_residual_final']:.3e}",
             f"{r['cond_est']:.3e}", f"{r['mesh_ratio_max']:.3f}",
             f"{r['mesh_ratio_final']:.3f}", r['status'],
             ';'.join(r['failure_flags'])] for r in cases]
    common.csv_table(os.path.join(common.PROC, 'e3_area.csv'), hdr, rows)

    shdr = ['N', 'scheme', 'n', 'M', 'tau', 'area_rel_max', 'order_prev',
            'fit_slope', 'fit_all', 'floor', 'status']
    srows = []
    for r in scale_rows:
        idx = CONFIG['scaling']['Ms'].index(r['M'])
        order = (_nan() if idx == 0
                 else r['adjacent_orders'][idx - 1])
        srows.append([r['N'], NAMES.get(r['scheme'], r['scheme']), r['n'],
                      r['M'], f"{r['tau']:.3e}", f"{r['area_rel_max']:.6e}",
                      f"{order:.3f}" if np.isfinite(order) else '',
                      f"{r['fit_slope']:.3f}" if np.isfinite(r['fit_slope']) else '',
                      f"{r['fit_all']:.3f}" if np.isfinite(r['fit_all']) else '',
                      f"{r['floor']:.3e}", r['status']])
    common.csv_table(os.path.join(common.PROC, 'e3_scaling.csv'), shdr, srows)

    rhdr = ['N', 'M', 'tau', 'dM', 'area_diff']
    common.csv_table(os.path.join(common.PROC, 'e3_regression.csv'), rhdr,
                     [[r['N'], r['M'], f"{r['tau']:.3e}", f"{r['dM']:.6e}",
                       f"{r['area_diff']:.6e}"] for r in reg_rows])

    res_hdr = ['shape', 'n', 'newton_res_max', 'linear_res_final',
               'cond_est', 'area_rel_max', 'status']
    res_rows = [[r['shape'], r['n'], f"{r['newton_residual_max']:.3e}",
                 f"{r['linear_residual_final']:.3e}", f"{r['cond_est']:.3e}",
                 f"{r['area_rel_max']:.3e}", r['status']]
                for r in cases if r['scheme'] == 'sp']
    common.csv_table(os.path.join(common.PROC, 'e3_residuals.csv'),
                     res_hdr, res_rows)
    print("[E3] done -> results/processed/e3_area.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
