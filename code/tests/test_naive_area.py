# -*- coding: utf-8 -*-
"""naive BGN2: two-step area defect and steady-run area drift.

The naive scheme (4.5) uses N^m pairing, so the area defect over two steps is
formally O(tau^3) (global O(tau^2)); it is not exact like APB-BGN2.  This
test checks Newton convergence, a decreasing one-step defect, and a bounded
area drift on a steady run.  The formal O(tau^3) is not a strict numerical
slope requirement (see HANDOFF2 §5.1).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
from schemes.bgn2_naive import step_naive
from schemes.reference_peili import step_be


def main():
    N = 64
    Xp = shapes.ellipse(N)
    kp = geo.initial_curvature(Xp)
    A0 = geo.signed_area(Xp)
    ok = True

    for n in (2, 3):
        defects = []
        for tau in (0.02, 0.01, 0.005):
            X1, k1, info1 = step_be(Xp, kp, tau, n)
            X2, k2, info2 = step_naive(X1, Xp, kp, k1, tau, n)
            defect = abs(geo.signed_area(X2) - A0)
            defects.append(defect)
            good = (info1['converged'] and info2['converged']
                    and np.isfinite(defect))
            ok &= good
            print(f"n={n} tau={tau:.4f}  |A2-A0|={defect:.3e}  "
                  f"iters=({info1['iters']},{info2['iters']})  "
                  f"{'PASS' if good else 'FAIL'}")
        ratios = [defects[i] / max(defects[i + 1], 1e-300)
                  for i in range(len(defects) - 1)]
        print(f"  defect ratios (tau/2): "
              + " ".join(f"{r:.2f}" for r in ratios))
        # the defect must decrease with tau; the asymptotic O(tau^3) is not
        # asserted (pre-asymptotic range, formal bound only)
        ok &= defects[-1] < defects[0] and defects[-1] < 1e-3

    # steady run: Newton convergence and bounded area drift
    M, T, n = 40, 0.2, 2
    tau = T / M
    X1, k1, info = step_be(Xp, kp, tau, n)
    if not info['converged']:
        ok = False
    Xprev, kprev = Xp, kp
    Xcur, kcur = X1, k1
    area_max = abs(geo.signed_area(Xcur) - A0) / abs(A0)
    for _ in range(1, M):
        Xn, kn, info = step_naive(Xcur, Xprev, kprev, kcur, tau, n)
        if not info['converged']:
            ok = False
            break
        area_max = max(area_max,
                       abs(geo.signed_area(Xn) - A0) / abs(A0))
        Xprev, kprev = Xcur, kcur
        Xcur, kcur = Xn, kn
    good = ok and area_max < 1e-3 and np.all(np.isfinite(Xcur))
    print(f"steady run n=2 M={M}: area_rel_max={area_max:.3e}  "
          f"{'PASS' if good else 'FAIL'}")
    ok &= good

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
