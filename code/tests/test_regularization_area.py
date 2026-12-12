# -*- coding: utf-8 -*-
"""D1 regularization path: one BGN1-AGA step, exact area.

The run uses a very low mesh threshold so that every loop step is a
regularization step.  The startup is BGN1-AGA as well.  The check is that
the regularization path is actually exercised and that A_h is preserved.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
import solver


def main():
    ok = True
    N = 64
    X0 = shapes.ellipse(N, 2.0, 1.0)
    k0 = geo.initial_curvature(X0)
    A0 = geo.signed_area(X0)

    out = solver.run(X0, k0, T=0.03, M=3, n=1, scheme='be',
                     regularization=True, mesh_threshold=1.0,
                     newton_tol=1e-10, newton_maxit=50, strict=False)
    area_err = max(abs(d['area'] - A0) for d in out['diag'])
    reg_calls = int(out['reg_calls'])
    conv = all(bool(d['newton_converged']) for d in out['diag'][1:])
    print(f"regularization: reg_calls={reg_calls} "
          f"area_err={area_err:.3e} newton_ok={conv}")
    ok &= (reg_calls >= 1)
    ok &= (area_err < 1e-11)
    ok &= conv
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
