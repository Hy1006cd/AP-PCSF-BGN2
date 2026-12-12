# -*- coding: utf-8 -*-
"""v13 C7 auxiliary check: T=1 convergence with mesh regularization.

The unregularized T=1 run for n=4 loses order as the mesh ratio grows.  Here
the same APB-BGN2 runs include the BGN1-AGA regularization at Psi_max=2.0,
which is part of the scheme, to separate time-integration error from mesh
degradation.  Results: results/processed/v13_c7_reg.{json,csv}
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
import metrics

T = 1.0
N = 2048
MS = [50, 100, 200]
M_REF = 800
N_POWER = 4
TOL = 1e-12
MAXIT = 20
THR = 2.0


def run(name, M):
    return common.run_case(
        name, 'ellipse', N, T, M, N_POWER, scheme='sp',
        regularization=True, mesh_threshold=THR, sign_preserving=False,
        homotopy=False, newton_tol=TOL, newton_maxit=MAXIT, strict=False,
        catch_errors=True, save=True)


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    ref, refman = run(f"v13_c7reg_ref_n{N_POWER}_N{N}_M{M_REF}", M_REF)
    rows, entries = [], [refman]
    if ref.get('error'):
        print('reference failed', ref['error'])
        return 1
    errs, prev = [], None
    for M in MS:
        out, man = run(f"v13_c7reg_n{N_POWER}_N{N}_M{M}", M)
        entries.append(man)
        if out.get('error'):
            rows.append(dict(M=M, dM=None, order=None, status='fail'))
            continue
        d = float(metrics.manifold_distance(out['X'], ref['X']))
        order = None if prev is None else float(np.log(prev / d) / np.log(2.0))
        rows.append(dict(M=M, tau=T / M, dM=d, order=order,
                         reg_calls=man['reg_calls'],
                         newton_fail=man['newton_fail'],
                         status=man['status']))
        errs.append(d)
        prev = d
        print(f"[C7reg] M={M}: dM={d:.3e} order={order} reg={man['reg_calls']}",
              flush=True)
    fit = float(np.polyfit(np.log([T / M for M in MS]), np.log(errs), 1)[0]) \
        if len(errs) == len(MS) else None
    summary = dict(experiment='v13_c7_reg', T=T, N=N, Ms=MS, M_ref=M_REF,
                   n=N_POWER, threshold=THR, rows=rows, fit_order=fit,
                   wall_s=round(time.perf_counter() - t0, 2))
    common.save_json(summary, os.path.join(common.PROC, 'v13_c7_reg.json'))
    common.append_manifest('v13_c7_reg', entries)
    with open(os.path.join(common.PROC, 'v13_c7_reg.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['M', 'tau', 'dM', 'order', 'reg_calls', 'newton_fail',
                    'status'])
        for r in rows:
            w.writerow([r.get(k) for k in ('M', 'tau', 'dM', 'order',
                                           'reg_calls', 'newton_fail',
                                           'status')])
    print(f"[C7reg] fit={fit}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
