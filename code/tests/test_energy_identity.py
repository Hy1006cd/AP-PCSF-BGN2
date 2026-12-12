# -*- coding: utf-8 -*-
"""Discrete energy identity for one SP-BGN2 step on a smooth state.

  (1/(4 tau)) (E^{m+1} - E^{m-1})
      = - L^m [ <kbar^{n+1}> - <kbar^n><kbar> ].
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
from schemes.bgn2_l import step_l
from schemes.bgn2_sp import step_sp


def main():
    ok = True
    N = 64
    Xp = shapes.ellipse(N)
    kp = geo.initial_curvature(Xp)
    for n in (1, 2, 3):
        tau = 0.01
        Xm, km, _ = step_l(Xp, Xp, kp, kp, tau, n, startup=True)
        X, k, info = step_sp(Xm, Xp, kp, km, tau, n, startup=False)
        _, le_m, _, M = geo.geometry(Xm)
        _, le_new, _, _ = geo.geometry(X)
        _, le_p, _, _ = geo.geometry(Xp)
        L = float(np.sum(le_m))
        Msum = float(np.sum(M))
        Eplus = float(np.sum(le_new ** 2 / le_m))
        Eminus = float(np.sum(le_p ** 2 / le_m))
        kbar = 0.5 * (k + kp)
        Lam = kbar ** n
        meanLam = float(np.dot(M, Lam) / Msum)
        meanKbar = float(np.dot(M, kbar) / Msum)
        meanKbarLam = float(np.dot(M, kbar * Lam) / Msum)
        lhs = (Eplus - Eminus) / (4.0 * tau)
        rhs = -L * (meanKbarLam - meanLam * meanKbar)
        diff = abs(lhs - rhs)
        good = diff < 1e-10 and info['converged']
        ok &= good
        print(f"n={n}: lhs={lhs:+.6e} rhs={rhs:+.6e} diff={diff:.3e} "
              f"iters={info['iters']} {'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
