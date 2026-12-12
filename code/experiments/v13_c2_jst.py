# -*- coding: utf-8 -*-
"""v13 C2: frozen-unit-normal BGN2 (JST-type) baseline.

Temporal convergence on the ellipse, N=2048, T=0.2, M=10,20,40, with a
same-scheme reference at M=1280 (fallback 640/320 if the reference fails),
and the area error at N=256, M=320, T=1.  Results go to
results/processed/v13_c2_jst.{json,csv}.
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


T = 0.2
N_T = 2048
MS = [10, 20, 40]
REF_CANDIDATES = [1280, 640, 320]
NS = [2, 3, 4]
N_A = 256
M_A = 320
T_A = 1.0
TOL = 1e-12
MAXIT = 20


def _run(name, N, T, M, n, **kwargs):
    out, man = common.run_case(
        name, 'ellipse', N, T, M, n, scheme='jst',
        regularization=False, sign_preserving=False, homotopy=False,
        newton_tol=TOL, newton_maxit=MAXIT, strict=False,
        catch_errors=True, save=True, **kwargs)
    return out, man


def _ref(n):
    for M in REF_CANDIDATES:
        name = f"v13_c2_ref_n{n}_N{N_T}_M{M}_jst"
        out, man = _run(name, N_T, T, M, n)
        if not out.get('error') and int(man.get('newton_fail', 0)) == 0:
            return out, man, M
        print(f"  reference n={n} M={M} failed: {out.get('error', '')}")
    return None, None, None


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    rows = []
    entries = []
    for n in NS:
        ref, refman, Mref = _ref(n)
        entries.append(refman)
        if ref is None:
            rows.append(dict(n=n, M=None, tau=None, dM=None, order=None,
                             status='fail_ref', eA=None, Mref=None))
            print(f"[C2] n={n}: no stable reference")
            continue
        refX = np.asarray(ref['X'], float)
        errs, taus = [], []
        prev = None
        for M in MS:
            name = f"v13_c2_n{n}_N{N_T}_M{M}_jst"
            out, man = _run(name, N_T, T, M, n)
            entries.append(man)
            if out.get('error'):
                rows.append(dict(n=n, M=M, tau=T / M, dM=None, order=None,
                                 status='fail', eA=None, Mref=Mref,
                                 error=out.get('error', '')))
                print(f"[C2] n={n} M={M}: fail {out.get('error', '')}")
                continue
            dM = float(metrics.manifold_distance(out['X'], refX))
            order = None if prev is None else float(
                np.log(prev / dM) / np.log(2.0))
            rows.append(dict(n=n, M=M, tau=T / M, dM=dM, order=order,
                             status=man.get('status', 'ok'),
                             eA=man.get('area_rel_max'), Mref=Mref,
                             newton_fail=man.get('newton_fail', 0)))
            errs.append(dM)
            taus.append(T / M)
            prev = dM
            print(f"[C2] n={n} M={M}: dM={dM:.3e} order={order}")
        fit = float(np.polyfit(np.log(taus), np.log(errs), 1)[0]) \
            if len(errs) == len(MS) and all(e > 0 for e in errs) else None

        # area error at N=256, M=320, T=1
        name = f"v13_c2_area_n{n}_N{N_A}_M{M_A}_jst"
        outa, mana = _run(name, N_A, T_A, M_A, n)
        entries.append(mana)
        eA = None if outa.get('error') else mana.get('area_rel_max')
        for r in rows:
            if r['n'] == n:
                r['fit_order'] = fit
                r['eA_N256_M320_T1'] = eA
        print(f"[C2] n={n}: fit order={fit}, eA={eA}")

    summary = dict(experiment='v13_c2_jst', N_T=N_T, T=T, Ms=MS,
                   ref_candidates=REF_CANDIDATES, ns=NS,
                   N_A=N_A, M_A=M_A, T_A=T_A, tol=TOL, maxit=MAXIT,
                   rows=rows, wall_s=round(time.perf_counter() - t0, 2))
    common.save_json(summary, os.path.join(common.PROC, 'v13_c2_jst.json'))
    common.append_manifest('v13_c2_jst', entries)
    with open(os.path.join(common.PROC, 'v13_c2_jst.csv'), 'w',
              newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['n', 'M', 'tau', 'dM', 'order', 'fit_order', 'status',
                    'eA_N256_M320_T1', 'Mref'])
        for r in rows:
            w.writerow([r.get('n'), r.get('M'), r.get('tau'), r.get('dM'),
                        r.get('order'), r.get('fit_order'), r.get('status'),
                        r.get('eA_N256_M320_T1'), r.get('Mref')])
    print(f"[C2] done in {summary['wall_s']} s")
    return 0


if __name__ == '__main__':
    sys.exit(main())
