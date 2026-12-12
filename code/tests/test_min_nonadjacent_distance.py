# -*- coding: utf-8 -*-
"""Simplicity monitor (D8): non-adjacent edge distance and crossing flag."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo


def main():
    ok = True

    # 1. convex polygon: non-adjacent edges are at a positive distance
    X = shapes.ellipse(64)
    d, crossing = geo.min_nonadjacent_distance(X)
    good = np.isfinite(d) and d > 0.0 and not crossing
    ok &= good
    print(f"ellipse N=64: d_min={d:.3e} crossing={crossing} "
          f"{'PASS' if good else 'FAIL'}")

    # 2. star-ordering produces a self-intersecting polygon
    N = 10
    th = 2.0 * np.pi * np.arange(N) / N
    Xc = np.column_stack([np.cos(th), np.sin(th)])
    order = [0, 5, 1, 6, 2, 7, 3, 8, 4, 9]
    Xstar = Xc[order]
    d2, crossing2 = geo.min_nonadjacent_distance(Xstar)
    good = crossing2 and d2 < 1e-12
    ok &= good
    print(f"pentagram N={N}: d_min={d2:.3e} crossing={crossing2} "
          f"{'PASS' if good else 'FAIL'}")

    # 3. adjacent edges are excluded: a regular polygon has adjacent
    #    edges meeting at a vertex (distance 0) but the reported value is
    #    the non-adjacent minimum.
    Xr = shapes.circle(32)
    d3, crossing3 = geo.min_nonadjacent_distance(Xr)
    good = np.isfinite(d3) and d3 > 0.0 and not crossing3
    ok &= good
    print(f"circle N=32: d_min={d3:.3e} crossing={crossing3} "
          f"{'PASS' if good else 'FAIL'}")

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
