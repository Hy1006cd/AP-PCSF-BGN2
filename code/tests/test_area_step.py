# -*- coding: utf-8 -*-
"""One-step area checks on smooth, time-consistent states.

SP and BE conserve the area exactly; L has an O(tau^2) area error.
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
from schemes.reference_peili import step_be


def main():
    N = 64
    Xp = shapes.ellipse(N)
    kp = geo.initial_curvature(Xp)
    Ap = geo.signed_area(Xp)
    n = 2
    ok = True

    for tau in (0.02, 0.01, 0.005):
        # a smooth, time-consistent middle state at t = tau
        Xm, km, _ = step_l(Xp, Xp, kp, kp, tau, n, startup=True)
        Xs, _, info_s = step_sp(Xm, Xp, kp, km, tau, n, startup=False)
        Xb, _, info_b = step_be(Xm, km, tau, n)
        Xl, _, _ = step_l(Xm, Xp, kp, km, tau, n, startup=False)
        es = abs(geo.signed_area(Xs) - Ap)
        eb = abs(geo.signed_area(Xb) - geo.signed_area(Xm))
        el = abs(geo.signed_area(Xl) - Ap)
        good = (es < 1e-11 and eb < 1e-11
                and info_s['converged'] and info_b['converged'])
        ok &= good
        print(f"tau={tau:.4f}  SP={es:.3e}  BE={eb:.3e}  L={el:.3e}  "
              f"iters=({info_s['iters']},{info_b['iters']})  "
              f"{'PASS' if good else 'FAIL'}")

    # L area error scaling ~ tau^2 on a fixed state pair
    th = 2.0 * np.pi * np.arange(N) / N
    Xm = Xp + 0.01 * np.column_stack([np.cos(th), np.sin(th)])
    km = geo.initial_curvature(Xm)
    e1 = abs(geo.signed_area(step_l(Xm, Xp, kp, km, 0.02, n)[0]) - Ap)
    e2 = abs(geo.signed_area(step_l(Xm, Xp, kp, km, 0.01, n)[0]) - Ap)
    ratio = e1 / max(e2, 1e-300)
    print(f"L area-error ratio tau/2: {ratio:.2f} (expect ~4)")
    ok &= ratio > 2.5

    # startup: A^1 = A^0 for SP and BE
    A0 = geo.signed_area(Xp)
    for n2 in (1, 2, 3):
        Xs, _, info_s = step_sp(Xp, Xp, kp, kp, 0.01, n2, startup=True)
        Xb, _, info_b = step_be(Xp, kp, 0.01, n2)
        es = abs(geo.signed_area(Xs) - A0)
        eb = abs(geo.signed_area(Xb) - A0)
        good = es < 1e-11 and eb < 1e-11 and info_s['converged'] and info_b['converged']
        ok &= good
        print(f"startup n={n2}: SP={es:.3e} BE={eb:.3e} "
              f"iters=({info_s['iters']},{info_b['iters']}) "
              f"{'PASS' if good else 'FAIL'}")

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
