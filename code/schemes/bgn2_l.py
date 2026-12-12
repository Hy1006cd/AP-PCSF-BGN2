# -*- coding: utf-8 -*-
"""L-BGN2: linearly implicit variant (frozen area gradient + frozen power).

Scheme (multiplied by 2):

  cx * N_i^m . (X_i - X_i^p) + 2 M_i (kbar_i w_i - <kbar w>) = 0,
  2 N_i^m,a kbar_i - (S X)_i^a - (S X^p)_i^a = 0,

with N_i^m = N_i(X^m), w_i = (kappa_i^m)^{n-1}, kbar_i = (kappa_i+kappa_i^p)/2,
cx = 1/tau (regular) or 2/tau (startup).

For n = 1 this is algebraically identical to the JST BGN2-AP-CSF step (4.3)
in Jiang-Su-Zhang, JCP 514 (2024) 113220.
"""

import numpy as np

import geometry as geo
from .assemble import (lumped, s_coeffs, put, build_matrix,
                       sherman_morrison)


def assemble_l(Xm, Xp, kp, km, tau, n, startup=False, sign_preserving=False,
               Ntil=None, w=None):
    """Assemble A0 + u v^T = rhs for the L-BGN2 step.

    Ntil/w may be supplied to freeze the area-gradient normal and the power
    weight at an iterate (used by the Picard iteration for SP-BGN2).
    """
    N = len(Xm)
    _, le, Nv, M, Msum = lumped(Xm)
    a, b = s_coeffs(le)
    ip = (np.arange(N) + 1) % N
    im = (np.arange(N) - 1) % N
    idx = np.arange(N)

    if Ntil is None:
        Ntil = Nv
    if w is None:
        if sign_preserving:
            w = np.abs(km) ** (n - 1)
        else:
            w = km ** (n - 1)

    cx = (2.0 if startup else 1.0) / tau

    rows, cols, vals = [], [], []
    rhs = np.zeros(3 * N)

    # ---- block 1: F1 ----
    put(rows, cols, vals, idx, idx, cx * Ntil[:, 0])
    put(rows, cols, vals, idx, N + idx, cx * Ntil[:, 1])
    put(rows, cols, vals, idx, 2 * N + idx, M * w)
    rhs[:N] = (cx * np.sum(Ntil * Xp, axis=1)
               - M * w * kp
               + (M / Msum) * float(np.sum(M * w * kp)))

    # ---- blocks 2/3: F2 (x and y components) ----
    put(rows, cols, vals, N + idx, idx, -(a + b))
    put(rows, cols, vals, N + idx, ip, b)
    put(rows, cols, vals, N + idx, im, a)

    put(rows, cols, vals, 2 * N + idx, N + idx, -(a + b))
    put(rows, cols, vals, 2 * N + idx, N + ip, b)
    put(rows, cols, vals, 2 * N + idx, N + im, a)

    put(rows, cols, vals, N + idx, 2 * N + idx, Ntil[:, 0])
    put(rows, cols, vals, 2 * N + idx, 2 * N + idx, Ntil[:, 1])

    SXp = geo.stiffness_action(Xp, le)
    rhs[N:2 * N] = -Ntil[:, 0] * kp + SXp[:, 0]
    rhs[2 * N:3 * N] = -Ntil[:, 1] * kp + SXp[:, 1]

    A0 = build_matrix(rows, cols, vals, N)

    u = np.zeros(3 * N)
    v = np.zeros(3 * N)
    u[:N] = -M / Msum
    v[2 * N:3 * N] = M * w
    return A0, u, v, rhs, dict(nnz=A0.nnz, w_min=float(w.min()), w_max=float(w.max()))


def step_l(Xm, Xp, kp, km, tau, n, startup=False, sign_preserving=False,
           Ntil=None, w=None):
    """One L-BGN2 step. Returns (Xnew, knew, info)."""
    A0, u, v, rhs, info = assemble_l(Xm, Xp, kp, km, tau, n,
                                     startup=startup,
                                     sign_preserving=sign_preserving,
                                     Ntil=Ntil, w=w)
    sol, _ = sherman_morrison(A0, rhs, u, v)
    X = np.column_stack([sol[:len(Xm)], sol[len(Xm):2 * len(Xm)]])
    k = sol[2 * len(Xm):]
    info = dict(info)
    info['residual'] = float(np.linalg.norm(A0 @ sol + u * float(np.dot(v, sol)) - rhs, np.inf))
    # L-BGN2 is a single linear solve: no Newton iterations, one sparse LU.
    info['iters'] = 0
    info['lu_count'] = 1
    info['converged'] = bool(np.isfinite(info['residual']))
    return X, k, info
