# -*- coding: utf-8 -*-
"""Analytic Jacobian vs central finite differences (SP-BGN2)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import shapes
import geometry as geo
from schemes.bgn2_sp import residual_jacobian
from schemes.bgn2_l import step_l


def check(startup, n=2, N=16, seed=1):
    rng = np.random.default_rng(seed)
    Xm = shapes.ellipse(N) + 0.02 * rng.standard_normal((N, 2))
    Xp = shapes.ellipse(N) + 0.01 * rng.standard_normal((N, 2))
    kp = geo.initial_curvature(Xp)
    km = geo.initial_curvature(Xm)
    tau = 0.01
    X, k, _ = step_l(Xm, Xp, kp, km, tau, n, startup=startup)
    F, A0, u, v = residual_jacobian(X, k, Xm, Xp, kp, tau, n,
                                    startup=startup)
    J = A0.toarray() + np.outer(u, v)

    def pack(Xx, kk):
        return np.concatenate([Xx[:, 0], Xx[:, 1], kk])

    def Fof(U):
        Xx = np.column_stack([U[:N], U[N:2 * N]])
        kk = U[2 * N:]
        return residual_jacobian(Xx, kk, Xm, Xp, kp, tau, n,
                                 startup=startup)[0]

    U0 = pack(X, k)
    eps = 1e-6
    Jfd = np.zeros((3 * N, 3 * N))
    for j in range(3 * N):
        e = np.zeros(3 * N)
        e[j] = eps
        Jfd[:, j] = (Fof(U0 + e) - Fof(U0 - e)) / (2 * eps)
    rel = np.linalg.norm(J - Jfd) / max(np.linalg.norm(Jfd), 1e-300)
    return rel, float(np.linalg.norm(F))


def main():
    ok = True
    for startup in (False, True):
        for n in (1, 2, 3):
            rel, fn = check(startup, n=n)
            good = rel < 1e-6
            ok &= good
            print(f"startup={startup} n={n}: rel_jac={rel:.3e} "
                  f"||F||={fn:.3e} {'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
