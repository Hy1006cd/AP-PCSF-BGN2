# -*- coding: utf-8 -*-
"""Smoke convergence test above the shape-metric floor.

The formal E1 uses N=2048 with its own floor checks.  Here we use a coarse
time-step range (M=5,10,20) so that the temporal error is above the
manifold-distance floor; area_projection is off because the scheme is
area-exact without it and the projection would dominate the shape error.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
import solver
import metrics


def main():
    N = 2048
    X0 = shapes.ellipse(N)
    k0 = geo.initial_curvature(X0)
    T = 0.25
    n = 2
    ref = solver.run(X0, k0, T, 160, n, scheme='sp', regularization=False,
                     area_projection=False, newton_tol=1e-12, strict=False)
    errs, hs = [], []
    Ms = [5, 10, 20]
    for M in Ms:
        out = solver.run(X0, k0, T, M, n, scheme='sp', regularization=False,
                         area_projection=False, newton_tol=1e-12, strict=False)
        errs.append(metrics.manifold_distance(out['X'], ref['X']))
        hs.append(metrics.hausdorff_distance(out['X'], ref['X']))
    print("M:", Ms)
    print("manifold:", ["%.3e" % x for x in errs])
    print("Hausdorff:", ["%.3e" % x for x in hs])
    orders = metrics.convergence_order(errs)
    print("manifold orders:", ["%.2f" % o for o in orders])
    area = max(max(abs(d['area_rel']) for d in
                   solver.run(X0, k0, T, M, n, scheme='sp',
                              regularization=False, area_projection=False,
                              newton_tol=1e-12, strict=False)['diag'])
               for M in Ms)
    print("max area rel:", "%.3e" % area)
    ok = orders[-1] > 1.5 and area < 1e-10
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
