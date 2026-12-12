# -*- coding: utf-8 -*-
"""Independent dense implementation of the JST BGN2-AP-CSF step (n = 1).

Reference: Jiang, Su, Zhang, J. Comput. Phys. 514 (2024) 113220, eq. (4.3).

This implementation is intentionally written with an edge-wise assembly and a
dense solve; it is used only in the regression test (small N), not in the
production solver.
"""

import numpy as np


def step_jst_dense(Xm, Xp, kp, tau):
    Xm = np.asarray(Xm, dtype=float)
    Xp = np.asarray(Xp, dtype=float)
    N = len(Xm)
    e = np.roll(Xm, -1, axis=0) - Xm
    le = np.linalg.norm(e, axis=1)
    ne = np.column_stack([e[:, 1], -e[:, 0]]) / le[:, None]      # outward edge normal
    M = 0.5 * (le + np.roll(le, 1))
    Msum = float(np.sum(M))
    # N_i = 1/2 (|e_i| n_i + |e_{i-1}| n_{i-1})  (edge-wise lumped pairing)
    Nv = 0.5 * (le[:, None] * ne + np.roll(le, 1)[:, None] * np.roll(ne, 1, axis=0))

    a = 1.0 / np.roll(le, 1)
    b = 1.0 / le
    ip = (np.arange(N) + 1) % N
    im = (np.arange(N) - 1) % N

    A = np.zeros((3 * N, 3 * N))
    rhs = np.zeros(3 * N)

    # First equation, multiplied by 2 to match the production scaling.
    for i in range(N):
        A[i, i] = Nv[i, 0] / tau
        A[i, N + i] = Nv[i, 1] / tau
        A[i, 2 * N + i] = M[i]
        A[i, 2 * N:3 * N] += -(M[i] / Msum) * M
        rhs[i] = (Nv[i, 0] * Xp[i, 0] + Nv[i, 1] * Xp[i, 1]) / tau \
                 - M[i] * kp[i] + (M[i] / Msum) * float(np.sum(M * kp))

    # Second equation (x and y components).
    SXp = np.zeros_like(Xp)
    for i in range(N):
        SXp[i] = (Xp[i] - Xp[im[i]]) / le[im[i]] - (Xp[ip[i]] - Xp[i]) / le[i]

    for i in range(N):
        # x component
        A[N + i, 2 * N + i] = Nv[i, 0]
        A[N + i, i] = -(a[i] + b[i])
        A[N + i, im[i]] = a[i]
        A[N + i, ip[i]] = b[i]
        rhs[N + i] = -Nv[i, 0] * kp[i] + SXp[i, 0]
        # y component
        A[2 * N + i, 2 * N + i] = Nv[i, 1]
        A[2 * N + i, N + i] = -(a[i] + b[i])
        A[2 * N + i, N + im[i]] = a[i]
        A[2 * N + i, N + ip[i]] = b[i]
        rhs[2 * N + i] = -Nv[i, 1] * kp[i] + SXp[i, 1]

    sol = np.linalg.solve(A, rhs)
    X = np.column_stack([sol[:N], sol[N:2 * N]])
    k = sol[2 * N:]
    return X, k
