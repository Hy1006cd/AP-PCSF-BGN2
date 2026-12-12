# -*- coding: utf-8 -*-
"""v13 C5: pointwise minimum of the two-step averaged curvature.

Re-runs the nine long-time cases of Table 5 with an extra diagnostic
``kbar_min = min_{m>=1} min_i (kappa_i^{m+1}+kappa_i^{m-1})/2`` and records
it together with the final metrics.  Results:
results/processed/v13_c5_kbar.{json,csv}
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


def pentagon(N, R=2.5, beta=3.8, n_fine=40001):
    """Smooth rounded pentagon: zero level set of the soft-max."""
    ph = 2.0 * np.pi * np.arange(5) / 5.0

    def fun(rho):
        th = 2.0 * np.pi * np.asarray(rho, dtype=float)
        u = np.cos(th[:, None] - ph[None, :])
        lo = np.full(th.shape, 0.05 * R, dtype=float)
        hi = np.full(th.shape, 4.00 * R, dtype=float)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            z = beta * (mid[:, None] * u - R)
            mx = z.max(axis=1)
            g = (mx + np.log(np.exp(z - mx[:, None]).sum(axis=1))) / beta
            neg = g < 0.0
            lo = np.where(neg, mid, lo)
            hi = np.where(neg, hi, mid)
        r = 0.5 * (lo + hi)
        return np.column_stack([r * np.cos(th), r * np.sin(th)])

    return shapes._resample_by_arclength(fun, N, n_fine=n_fine)


def triangle(N, h=0.42, p=1.0, a=2.0):
    def fun(rho):
        th = 2.0 * np.pi * rho
        r = a + h * ((1.0 + np.cos(3.0 * th)) / 2.0) ** p
        return np.column_stack([r * np.cos(th), r * np.sin(th)])
    return shapes._resample_by_arclength(fun, N)


CASES = [
    ('ellipse', 512, 2.0, 200, lambda N: shapes.ellipse(N, 2.0, 1.0)),
    ('pentagon', 2048, 3.0, 300, lambda N: pentagon(N, 2.5, 3.8)),
    ('triangle', 2048, 4.0, 400, lambda N: triangle(N, 0.42, 1.0)),
]
NS = [2, 3, 4]
TOL = 1e-11
MAXIT = 20


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    rows, entries = [], []
    for shape, N, T, M, make in CASES:
        common.SHAPES[shape] = make
        for n in NS:
            name = f"v13_c5_{shape}_n{n}_N{N}_M{M}"
            out, man = common.run_case(
                name, shape, N, T, M, n, scheme='sp',
                regularization=False, sign_preserving=False, homotopy=False,
                newton_tol=TOL, newton_maxit=MAXIT, strict=False,
                catch_errors=True, save=True)
            entries.append(man)
            if out.get('error'):
                rows.append(dict(shape=shape, n=n, status='fail',
                                 error=out['error']))
                print(f"[C5] {shape} n={n}: fail {out['error']}")
                continue
            X = np.asarray(out['X'], float)
            arr = common.diag_to_arrays(out['diag'])
            A0 = abs(geo.signed_area(np.asarray(common.init_curve(shape, N)[0])))
            Rinf = float(np.sqrt(A0 / np.pi))
            rfin = np.linalg.norm(X - metrics._centroid(X), axis=1)
            Rinf_rel = abs(float(rfin.mean()) - Rinf) / Rinf
            row = dict(
                shape=shape, n=n, N=N, M=M, T=T,
                kbar_min=man['kbar_min'],
                area_rel_max=man['area_rel_max'],
                circularity=float(arr['circularity'][-1]),
                psi_final=float(arr['mesh_ratio'][-1]),
                psi_max=float(np.nanmax(arr['mesh_ratio'])),
                Rinf_rel=float(Rinf_rel),
                reg_calls=int(man['reg_calls']),
                newton_fail=int(man['newton_fail']),
                status=man['status'])
            rows.append(row)
            print(f"[C5] {shape} n={n}: kbar_min={row['kbar_min']:.4f} "
                  f"eA={row['area_rel_max']:.2e} circ={row['circularity']:.6f} "
                  f"psi={row['psi_final']:.3f}", flush=True)
    summary = dict(experiment='v13_c5_kbar', ns=NS, tol=TOL, maxit=MAXIT,
                   rows=rows, wall_s=round(time.perf_counter() - t0, 2))
    common.save_json(summary, os.path.join(common.PROC, 'v13_c5_kbar.json'))
    common.append_manifest('v13_c5_kbar', entries)
    keys = ['shape', 'n', 'N', 'M', 'T', 'kbar_min', 'area_rel_max',
            'circularity', 'psi_final', 'psi_max', 'Rinf_rel', 'reg_calls',
            'newton_fail', 'status']
    with open(os.path.join(common.PROC, 'v13_c5_kbar.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(keys)
        for r in rows:
            w.writerow([r.get(k) for k in keys])
    print(f"[C5] done in {summary['wall_s']} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
