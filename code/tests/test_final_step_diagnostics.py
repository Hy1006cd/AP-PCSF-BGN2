# -*- coding: utf-8 -*-
"""Sanity check for the final-step Jacobian diagnostics (D10).

Runs a few APB/L steps on a small ellipse and checks that
  * the last-step arguments are returned;
  * the linear residual of the final solve is small;
  * the dense condition-number estimate is finite and positive.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
sys.path.insert(0, CODE)
sys.path.insert(0, os.path.join(CODE, 'experiments'))

import geometry as geo
import shapes
import solver
import diagnostics


def main():
    ok = True
    N = 32
    X0 = shapes.ellipse(N)
    k0 = geo.initial_curvature(X0)
    T, M, n = 0.01, 3, 2
    tau = T / M

    out = solver.run(X0, k0, T, M, n, scheme='sp', newton_tol=1e-12,
                     newton_maxit=20, strict=True, return_last_args=True)
    assert out.get('last_args') is not None, "sp: last_args missing"
    d = diagnostics.final_step_diagnostics('sp', out['X'], out['k'],
                                           out['last_args'], tau, n)
    print(f"sp n=2: lin_res={d['linear_residual']:.3e} "
          f"cond={d['cond_est']:.3e} status={d['diagnostics_status']}")
    good = (d['diagnostics_status'] == 'ok'
            and np.isfinite(d['cond_est']) and d['cond_est'] > 0
            and d['linear_residual'] < 1e-10)
    ok &= good

    out = solver.run(X0, k0, T, M, 1, scheme='l', strict=True,
                     return_last_args=True)
    d = diagnostics.final_step_diagnostics('l', out['X'], out['k'],
                                           out['last_args'], tau, 1)
    print(f"l  n=1: lin_res={d['linear_residual']:.3e} "
          f"cond={d['cond_est']:.3e} status={d['diagnostics_status']}")
    ok &= (d['diagnostics_status'] == 'ok'
           and np.isfinite(d['cond_est']) and d['cond_est'] > 0
           and d['linear_residual'] < 1e-8)

    out = solver.run(X0, k0, T, M, 2, scheme='be', strict=True,
                     return_last_args=True)
    d = diagnostics.final_step_diagnostics('be', out['X'], out['k'],
                                           out['last_args'], tau, 2)
    print(f"be n=2: lin_res={d['linear_residual']:.3e} "
          f"cond={d['cond_est']:.3e} status={d['diagnostics_status']}")
    ok &= (d['diagnostics_status'] == 'ok'
           and np.isfinite(d['cond_est']) and d['cond_est'] > 0
           and d['linear_residual'] < 1e-8)

    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
