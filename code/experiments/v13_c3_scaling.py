# -*- coding: utf-8 -*-
"""v13 C3: N-scaling of the APB-BGN2 solver.

Ellipse, n=2, T=0.2, tau=2.5e-3 (M=80), N=128..2048.  Wall time comes from
the run manifest; the sparse-LU time is accumulated by monkey-patching
``schemes.assemble.splu`` (each Newton iteration forms one LU factorisation
of the 3N x 3N Jacobian).  Results: results/processed/v13_c3_scaling.{json,csv}
"""
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import schemes.assemble as asm


NS = [128, 256, 512, 1024, 2048]
T = 0.2
M = 80
N_POWER = 2
TOL = 1e-12
MAXIT = 20

_ORIG_SPLU = asm.splu
_LU = {'time': 0.0, 'count': 0}


def _timed_splu(*args, **kwargs):
    t = time.perf_counter()
    lu = _ORIG_SPLU(*args, **kwargs)
    _LU['time'] += time.perf_counter() - t
    _LU['count'] += 1
    return lu


def main():
    common.ensure_dirs()
    asm.splu = _timed_splu
    rows, entries = [], []
    try:
        for N in NS:
            _LU['time'] = 0.0
            _LU['count'] = 0
            name = f"v13_c3_N{N}_n{N_POWER}_M{M}"
            out, man = common.run_case(
                name, 'ellipse', N, T, M, N_POWER, scheme='sp',
                regularization=False, sign_preserving=False, homotopy=False,
                newton_tol=TOL, newton_maxit=MAXIT, strict=False,
                catch_errors=True, save=True)
            entries.append(man)
            wall = man['wall_s']
            lu_s = _LU['time']
            rows.append(dict(
                N=N, wall_s=wall, time_per_step_ms=1e3 * wall / M,
                lu_s=lu_s, lu_per_step_ms=1e3 * lu_s / M,
                lu_fraction=lu_s / wall if wall > 0 else None,
                lu_count=_LU['count'],
                newton_mean=man['newton_mean'], newton_max=man['newton_max'],
                newton_fail=man['newton_fail'],
                area_rel_max=man['area_rel_max'], status=man['status']))
            print(f"[C3] N={N}: wall={wall:.3f}s step={1e3*wall/M:.2f}ms "
                  f"LU={lu_s:.3f}s ({lu_s/wall:.2f}) newton={man['newton_mean']:.2f}",
                  flush=True)
    finally:
        asm.splu = _ORIG_SPLU

    good = [r for r in rows if r['status'] == 'ok' and r['newton_fail'] == 0]
    fit_wall = fit_lu = None
    if len(good) >= 3:
        lx = np.log([r['N'] for r in good])
        fit_wall = float(np.polyfit(lx, np.log([r['wall_s'] for r in good]), 1)[0])
        fit_lu = float(np.polyfit(lx, np.log([r['lu_s'] for r in good]), 1)[0])
    summary = dict(experiment='v13_c3_scaling', T=T, M=M, n=N_POWER,
                   tol=TOL, maxit=MAXIT, rows=rows,
                   slope_wall=fit_wall, slope_lu=fit_lu)
    common.save_json(summary, os.path.join(common.PROC, 'v13_c3_scaling.json'))
    common.append_manifest('v13_c3_scaling', entries)
    with open(os.path.join(common.PROC, 'v13_c3_scaling.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['N', 'wall_s', 'time_per_step_ms', 'lu_s',
                    'lu_per_step_ms', 'lu_fraction', 'lu_count',
                    'newton_mean', 'newton_max', 'newton_fail',
                    'area_rel_max', 'status'])
        for r in rows:
            w.writerow([r[k] for k in ('N', 'wall_s', 'time_per_step_ms',
                                       'lu_s', 'lu_per_step_ms',
                                       'lu_fraction', 'lu_count',
                                       'newton_mean', 'newton_max',
                                       'newton_fail', 'area_rel_max',
                                       'status')])
    print(f"[C3] slopes: wall={fit_wall}, LU={fit_lu}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
