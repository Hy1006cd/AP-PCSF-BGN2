# -*- coding: utf-8 -*-
"""Lumped-mean annihilation: sum_i M_i (Lambda_i - <Lambda>) = 0."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo


def main():
    rng = np.random.default_rng(7)
    ok = True
    for N in (17, 64, 257):
        X = shapes.flower(N)
        _, _, _, M = geo.geometry(X)
        lam = rng.standard_normal(N)
        m = geo.mean_lumped(lam, M)
        res = abs(float(np.dot(M, lam - m)))
        good = res < 1e-12
        ok &= good
        print(f"N={N}: residual={res:.3e} {'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
