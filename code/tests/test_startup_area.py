# -*- coding: utf-8 -*-
"""Checks of the lumped mean and the startup area (smooth ellipse)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
from schemes.bgn2_sp import step_sp
from schemes.bgn2_l import step_l
from schemes.reference_peili import step_be


def main():
    ok = True
    N = 64
    X = shapes.ellipse(N)
    _, _, _, M = geo.geometry(X)
    rng = np.random.default_rng(5)
    lam = rng.standard_normal(N)
    m = geo.mean_lumped(lam, M)
    res = abs(float(np.dot(M, lam - m)))
    print(f"mean annihilation: {res:.3e}")
    ok &= res < 1e-12

    k = geo.initial_curvature(X)
    A0 = geo.signed_area(X)
    for n in (1, 2, 3):
        Xs, _, info_s = step_sp(X, X, k, k, 0.01, n, startup=True)
        Xb, _, info_b = step_be(X, k, 0.01, n)
        Xl, _, _ = step_l(X, X, k, k, 0.01, n, startup=True)
        es = abs(geo.signed_area(Xs) - A0)
        eb = abs(geo.signed_area(Xb) - A0)
        el = abs(geo.signed_area(Xl) - A0)
        good = (es < 1e-11 and eb < 1e-11
                and info_s['converged'] and info_b['converged'])
        ok &= good
        print(f"n={n}: startup area  SP={es:.3e}  BE={eb:.3e}  L={el:.3e}  "
              f"iters=({info_s['iters']},{info_b['iters']})  "
              f"{'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
