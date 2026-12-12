# -*- coding: utf-8 -*-
"""Regression: L-BGN2 with n=1 vs the independent JST BGN2-AP-CSF step."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
from schemes.bgn2_l import step_l
from schemes.jst_ref import step_jst_dense


def main():
    ok = True
    for N in (17, 33):
        rng = np.random.default_rng(10 + N)
        Xm = shapes.ellipse(N) + 0.02 * rng.standard_normal((N, 2))
        Xp = shapes.ellipse(N) + 0.01 * rng.standard_normal((N, 2))
        kp = geo.initial_curvature(Xp)
        km = geo.initial_curvature(Xm)
        for tau in (0.02, 0.01):
            Xl, kl, _ = step_l(Xm, Xp, kp, km, tau, 1, startup=False)
            Xj, kj = step_jst_dense(Xm, Xp, kp, tau)
            dx = float(np.max(np.abs(Xl - Xj)))
            dk = float(np.max(np.abs(kl - kj)))
            good = dx < 1e-11 and dk < 1e-11
            ok &= good
            print(f"N={N} tau={tau}: dX={dx:.3e} dk={dk:.3e} "
                  f"{'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
