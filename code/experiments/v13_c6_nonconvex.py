# -*- coding: utf-8 -*-
"""v13 C6: non-convex initial data for odd powers.

Reproduces the archived six-petal flower (n=3, k=6, b=0.12) and probes
stronger non-convex shapes (eight petals, two-lobe peanut).  Plain APB-BGN2
without regularization is used throughout.  Results:
results/processed/v13_c6_nonconvex.{json,csv}
"""
import csv
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import geometry as geo
import metrics
import shapes
import solver


CASES = [
    # name, shape_fun, N, T, M, n
    ('flower6_b012', lambda N: shapes.flower(N, 2.0, 0.12, 6), 1024, 2.0, 200, 3),
    ('flower8_b010', lambda N: shapes.flower(N, 2.0, 0.10, 8), 1024, 2.0, 200, 3),
    ('peanut_b080', lambda N: shapes.flower(N, 2.0, 0.80, 2), 512, 1.0, 100, 3),
    ('peanut_b060', lambda N: shapes.flower(N, 2.0, 0.60, 2), 512, 1.0, 100, 3),
]
TOL = 1e-11
MAXIT = 20


def run_one(name, make, N, T, M, n):
    X0 = make(N)
    k0 = geo.initial_curvature(X0)
    snaps = [0.0, T]
    t0 = time.perf_counter()
    out = solver.run(
        X0, k0, T, M, n, scheme='sp', snapshots=snaps,
        sign_preserving=False, regularization=False, mesh_threshold=2.0,
        newton_tol=TOL, newton_maxit=MAXIT, line_search=True, damping=0.0,
        theta_alpha=0.0, homotopy=False, area_projection=False, strict=False,
        progress=False, catch_errors=True)
    wall = time.perf_counter() - t0
    arr = common.diag_to_arrays(out['diag'])
    A0 = abs(geo.signed_area(X0))
    Rinf = float(np.sqrt(A0 / np.pi))
    X = np.asarray(out['X'], float)
    rfin = np.linalg.norm(X - metrics._centroid(X), axis=1)
    kmins = [float(geo.initial_curvature(np.asarray(S)).min())
             for _, S in out['snaps']] if out['snaps'] else []
    rec = dict(
        name=name, N=N, T=T, M=M, n=n,
        kappa_min0=float(k0.min()), kappa_max0=float(k0.max()),
        kappa_min_snapshots=min(kmins) if kmins else None,
        area_rel_max=float(np.nanmax(np.abs(arr['area_rel']))),
        circularity=float(arr['circularity'][-1]),
        psi_final=float(arr['mesh_ratio'][-1]),
        psi_max=float(np.nanmax(arr['mesh_ratio'])),
        Rinf_rel=float(abs(float(rfin.mean()) - Rinf) / Rinf),
        reg_calls=int(out.get('reg_calls', 0)),
        newton_fail=int(np.sum(~arr['newton_converged'][1:])),
        wall_s=round(wall, 3),
        status='ok')
    if out.get('error'):
        rec['status'] = 'fail'
        rec['error'] = out['error']
        rec['failed_phase'] = out.get('failed_phase')
        rec['failed_step'] = out.get('failed_step')
    return rec


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    rows = []
    for name, make, N, T, M, n in CASES:
        rec = run_one(name, make, N, T, M, n)
        rows.append(rec)
        print(f"[C6] {name}: {rec['status']} kmin0={rec['kappa_min0']:.3f} "
              f"eA={rec['area_rel_max']:.2e} circ={rec['circularity']:.6f} "
              f"psi={rec['psi_final']:.3f} Rinf={rec['Rinf_rel']:.2e} "
              f"fail={rec['newton_fail']}"
              + (f" err={rec.get('error')} step={rec.get('failed_step')}"
                 if rec['status'] == 'fail' else ''), flush=True)
    summary = dict(experiment='v13_c6_nonconvex', tol=TOL, maxit=MAXIT,
                   cases=rows, wall_s=round(time.perf_counter() - t0, 2))
    common.save_json(summary, os.path.join(common.PROC, 'v13_c6_nonconvex.json'))
    with open(os.path.join(common.PROC, 'v13_c6_nonconvex.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        cols = ['name', 'N', 'T', 'M', 'n', 'kappa_min0', 'kappa_max0',
                'kappa_min_snapshots', 'area_rel_max', 'circularity',
                'psi_final', 'psi_max', 'Rinf_rel', 'reg_calls',
                'newton_fail', 'wall_s', 'status', 'error', 'failed_step']
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c) for c in cols])
    print(f"[C6] done in {summary['wall_s']} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
