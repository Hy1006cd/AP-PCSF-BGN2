# -*- coding: utf-8 -*-
"""v13 C7: temporal convergence at T=1.

Ellipse, N=2048, n=2,3,4, tau = 2e-2, 1e-2, 5e-3 (M=50,100,200), with a
same-scheme reference at M=800 (tau_ref=1.25e-3).  Results:
results/processed/v13_c7_longtime_conv.{json,csv}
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
import metrics


T = 1.0
N_T = 2048
MS = [50, 100, 200]
M_REF = 800
NS = [2, 3, 4]
TOL = 1e-12
MAXIT = 20


def _run(name, M, n):
    return common.run_case(
        name, 'ellipse', N_T, T, M, n, scheme='sp',
        regularization=False, sign_preserving=False, homotopy=False,
        newton_tol=TOL, newton_maxit=MAXIT, strict=False,
        catch_errors=True, save=True)


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    rows, entries = [], []
    for n in NS:
        ref, refman = _run(f"v13_c7_ref_n{n}_N{N_T}_M{M_REF}", M_REF, n)
        entries.append(refman)
        if ref.get('error'):
            print(f"[C7] n={n}: reference failed: {ref['error']}")
            rows.append(dict(n=n, M=None, tau=None, dM=None, order=None,
                             status='fail_ref'))
            continue
        errs, prev = [], None
        for M in MS:
            out, man = _run(f"v13_c7_n{n}_N{N_T}_M{M}", M, n)
            entries.append(man)
            if out.get('error'):
                rows.append(dict(n=n, M=M, tau=T / M, dM=None, order=None,
                                 status='fail'))
                print(f"[C7] n={n} M={M}: fail {out['error']}")
                continue
            d = float(metrics.manifold_distance(out['X'], ref['X']))
            order = None if prev is None else float(np.log(prev / d) / np.log(2.0))
            errs.append(d)
            rows.append(dict(n=n, M=M, tau=T / M, dM=d, order=order,
                             status=man['status'],
                             newton_fail=man['newton_fail'],
                             area_rel_max=man['area_rel_max']))
            prev = d
            print(f"[C7] n={n} M={M}: dM={d:.3e} order={order}", flush=True)
        fit = float(np.polyfit(np.log([T / M for M in MS]), np.log(errs), 1)[0]) \
            if len(errs) == len(MS) else None
        for r in rows:
            if r['n'] == n:
                r['fit_order'] = fit
        print(f"[C7] n={n}: fit={fit}")

    summary = dict(experiment='v13_c7_longtime_conv', T=T, N=N_T, Ms=MS,
                   M_ref=M_REF, ns=NS, tol=TOL, maxit=MAXIT, rows=rows,
                   wall_s=round(time.perf_counter() - t0, 2))
    common.save_json(summary, os.path.join(common.PROC, 'v13_c7_longtime_conv.json'))
    common.append_manifest('v13_c7_longtime_conv', entries)
    with open(os.path.join(common.PROC, 'v13_c7_longtime_conv.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['n', 'M', 'tau', 'dM', 'order', 'fit_order', 'status',
                    'newton_fail', 'area_rel_max'])
        for r in rows:
            w.writerow([r.get('n'), r.get('M'), r.get('tau'), r.get('dM'),
                        r.get('order'), r.get('fit_order'), r.get('status'),
                        r.get('newton_fail'), r.get('area_rel_max')])
    print(f"[C7] done in {summary['wall_s']} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
