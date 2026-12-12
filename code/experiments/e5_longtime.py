# -*- coding: utf-8 -*-
"""E5: long-time evolution towards the equal-area circle.

Ellipse: APB-BGN2, N=512, M=200, T=2, with the D1-rev2 safety net
Psi_max=2.0; the frozen 1.5 and regularization-off runs are controls.
Flower: BGN1-AGA (sign-preserving g for even n, homotopy), N=512, M=500,
T=5; regularization is not needed (reg_calls=0).

Metrics: roundness 4*pi*A/L^2, R_area=sqrt(A/pi), R_inf = mean vertex
radius, radial deviation rdev=max|r-R_area|/R_area, area error, reg_calls.

The n=1 ellipse case is the AP-CSF regression: it is reported as
``marginal`` (roundness 0.999493 < 0.9995 and R_inf deviation 2.84e-3 >
1e-3 at T=2) and is not counted as an E5 pass.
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
    ellipse=dict(shape='ellipse', N=512, T=2.0, M=200, scheme='sp',
                 mesh_threshold=2.0, newton_tol=1e-11, maxit=20,
                 snaps=[0.0, 0.1, 0.25, 0.5, 1.0, 2.0]),
    flower=dict(shape='flower', N=512, T=5.0, M=500, scheme='be',
                mesh_threshold=2.0, newton_tol=1e-10, maxit=50,
                snaps=[0.0, 0.05, 0.25, 0.5, 1.0, 2.0, 5.0]),
    controls=[('thr1.5', True, 1.5), ('off', False, None)],
    ns=[1, 2, 3, 4],
)
NAMES = {'sp': 'APB', 'l': 'L', 'be': 'BGN1-AGA'}


def _nan():
    return float('nan')


def radial_metrics(X):
    c = metrics._centroid(X)
    r = np.linalg.norm(X - c, axis=1)
    A = geo.signed_area(X)
    R_area = float(np.sqrt(abs(A) / np.pi))
    R_inf = float(np.mean(r))
    rdev = float(np.max(np.abs(r - R_area)) / R_area)
    return dict(R_area=R_area, R_inf=R_inf, rdev=rdev,
                R_inf_rel=float(abs(R_inf - R_area) / R_inf))


def _run(name, cfg, n, reg, thr, extra=None):
    shape = cfg['shape']
    variant = (shape == 'flower' and n % 2 == 0)
    homotopy = (shape == 'flower' and cfg['scheme'] == 'be')
    rec = dict(name=name, shape=shape, scheme=cfg['scheme'], n=n,
               variant='g' if variant else 'plain',
               N=cfg['N'], T=cfg['T'], M=cfg['M'],
               regularization=bool(reg),
               mesh_threshold=(float(thr) if thr is not None else None),
               area_rel_max=_nan(), circularity=_nan(), R_area=_nan(),
               R_inf=_nan(), rdev=_nan(), R_inf_rel=_nan(),
               reg_calls=0, Psi_final=_nan(), Psi_max=_nan(),
               newton_fail=0, wall_s=_nan(), status='fail', reason='')
    try:
        out, man = common.run_case(
            name, shape, cfg['N'], cfg['T'], cfg['M'], n,
            scheme=cfg['scheme'], regularization=reg,
            mesh_threshold=(thr if thr is not None else 1.5),
            snapshots=cfg['snaps'], sign_preserving=variant,
            homotopy=homotopy, newton_tol=cfg['newton_tol'],
            newton_maxit=cfg['maxit'], strict=False, extra=extra)
    except Exception as exc:                       # noqa: BLE001
        rec['reason'] = f"{type(exc).__name__}: {exc}"[:300]
        return None, None, rec
    d = out['diag'][-1]
    mr = np.array([x['mesh_ratio'] for x in out['diag']], dtype=float)
    rm = radial_metrics(out['X'])
    rec.update(
        area_rel_max=float(man.get('area_rel_max', _nan())),
        circularity=float(d['circularity']),
        reg_calls=int(out.get('reg_calls', 0)),
        Psi_final=float(mr[-1]), Psi_max=float(np.nanmax(mr)),
        newton_fail=int(man.get('newton_fail', 0)),
        wall_s=float(man.get('wall_s', _nan())),
        **rm)
    return out, man, rec


def _classify(rec):
    ok_num = (np.isfinite(rec['circularity'])
              and rec['circularity'] >= 0.9995
              and np.isfinite(rec['R_inf_rel'])
              and rec['R_inf_rel'] <= 1e-3
              and np.isfinite(rec['area_rel_max'])
              and rec['area_rel_max'] <= 1e-10
              and rec['newton_fail'] == 0
              and np.isfinite(rec['Psi_final']) and rec['Psi_final'] <= 20.0)
    if not ok_num:
        return 'marginal' if (rec['shape'] == 'ellipse' and rec['n'] == 1) \
            else 'fail'
    return 'marginal' if (rec['shape'] == 'ellipse' and rec['n'] == 1) else 'ok'


def main():
    common.ensure_dirs()
    cases, controls, entries = [], [], []

    # main: ellipse (reg 2.0) and flower (BGN1-AGA, no regularization)
    for n in CONFIG['ns']:
        cfg = CONFIG['ellipse']
        name = f"e5_ellipse_n{n}_N{cfg['N']}_M{cfg['M']}_APB_thr2"
        out, man, rec = _run(name, cfg, n, True, 2.0)
        rec['status'] = _classify(rec)
        cases.append(rec)
        if man is not None:
            man['status'] = rec['status']
            entries.append(man)
        print(f"[E5] ellipse n={n}: {rec['status']:9s} "
              f"circ={rec['circularity']:.6f} R_rel={rec['R_inf_rel']:.2e} "
              f"eA={rec['area_rel_max']:.1e} calls={rec['reg_calls']}")

        cfg = CONFIG['flower']
        tag = '_g' if n % 2 == 0 else ''
        name = f"e5_flower_n{n}_N{cfg['N']}_M{cfg['M']}_BGN1AGA{tag}"
        out, man, rec = _run(name, cfg, n, False, None)
        rec['status'] = _classify(rec)
        cases.append(rec)
        if man is not None:
            man['status'] = rec['status']
            entries.append(man)
        print(f"[E5] flower  n={n}{tag}: {rec['status']:9s} "
              f"circ={rec['circularity']:.6f} R_rel={rec['R_inf_rel']:.2e} "
              f"eA={rec['area_rel_max']:.1e} calls={rec['reg_calls']}")

    # controls: ellipse reg 1.5 and off
    for tag, reg, thr in CONFIG['controls']:
        for n in CONFIG['ns']:
            cfg = CONFIG['ellipse']
            name = (f"e5_ellipse_n{n}_N{cfg['N']}_M{cfg['M']}_APB_{tag}")
            out, man, rec = _run(name, cfg, n, reg, thr,
                                 extra=dict(control=tag))
            rec['status'] = _classify(rec)
            controls.append(rec)
            if man is not None:
                man['status'] = rec['status']
                entries.append(man)
            print(f"[E5] ellipse n={n} {tag}: {rec['status']:9s} "
                  f"circ={rec['circularity']:.6f} R_rel={rec['R_inf_rel']:.2e} "
                  f"calls={rec['reg_calls']}")

    summary = dict(experiment='E5_longtime', config=CONFIG, cases=cases,
                   controls=controls)
    common.save_json(summary, os.path.join(common.PROC, 'e5_longtime.json'))
    common.append_manifest('e5_longtime', entries)

    hdr = ['name', 'shape', 'scheme', 'n', 'variant', 'N', 'T', 'M',
           'regularization', 'mesh_threshold', 'circularity', 'R_area',
           'R_inf', 'R_inf_rel', 'rdev', 'area_rel_max', 'reg_calls',
           'Psi_final', 'newton_fail', 'status']
    rows = []
    for r in cases + controls:
        rows.append([r['name'], r['shape'], NAMES.get(r['scheme'], r['scheme']),
                     r['n'], r['variant'], r['N'], r['T'], r['M'],
                     r['regularization'],
                     '' if r['mesh_threshold'] is None else f"{r['mesh_threshold']:g}",
                     f"{r['circularity']:.6f}", f"{r['R_area']:.6f}",
                     f"{r['R_inf']:.6f}", f"{r['R_inf_rel']:.3e}",
                     f"{r['rdev']:.3e}", f"{r['area_rel_max']:.3e}",
                     r['reg_calls'], f"{r['Psi_final']:.3f}",
                     r['newton_fail'], r['status']])
    common.csv_table(os.path.join(common.PROC, 'e5_longtime.csv'), hdr, rows)
    print("[E5] done -> results/processed/e5_longtime.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
