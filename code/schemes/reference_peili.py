# -*- coding: utf-8 -*-
"""Pei--Li-type first-order baseline: backward Euler with area-gradient average.

  (2/tau) Ntil_i . (X_i - X_i^m) + 2 M_i (kappa_i^n - <kappa^n>) = 0,
  2 Ntil_i^a kappa_i - 2 (S X)_i^a = 0,
  Ntil_i = 1/2 (N_i(X) + N_i(X^m)).

Exact area conservation, first order in time.  This is a *Pei--Li-type*
baseline, not a verbatim copy of their unit-normal scheme.
"""

import numpy as np

import geometry as geo
from .assemble import (lumped, s_coeffs, put, build_matrix,
                       sherman_morrison, area_gradient_average)
from .bgn2_l import step_l


def residual_jacobian_be(X, k, Xm, km, tau, n, sign_preserving=False):
    N = len(Xm)
    _, le, Nv_m, M, Msum = lumped(Xm)
    a, b = s_coeffs(le)
    ip = (np.arange(N) + 1) % N
    im = (np.arange(N) - 1) % N
    idx = np.arange(N)

    Ntil = area_gradient_average(X, Xm)
    D = X - Xm
    if sign_preserving:
        Lam = k * np.abs(k) ** (n - 1)
        w = n * np.abs(k) ** (n - 1)
    else:
        Lam = k ** n
        w = n * k ** (n - 1)
    meanLam = float(np.dot(M, Lam) / Msum)
    cx = 2.0 / tau

    F = np.zeros(3 * N)
    F[:N] = cx * np.sum(Ntil * D, axis=1) + 2.0 * M * (Lam - meanLam)
    SX = geo.stiffness_action(X, le)
    F[N:2 * N] = 2.0 * Ntil[:, 0] * k - 2.0 * SX[:, 0]
    F[2 * N:3 * N] = 2.0 * Ntil[:, 1] * k - 2.0 * SX[:, 1]

    rows, cols, vals = [], [], []
    # J11
    put(rows, cols, vals, idx, idx, cx * Ntil[:, 0])
    put(rows, cols, vals, idx, N + idx, cx * Ntil[:, 1])
    coef_x_ip = cx * 0.25 * (-D[:, 1])
    coef_y_ip = cx * 0.25 * D[:, 0]
    put(rows, cols, vals, idx, ip, coef_x_ip)
    put(rows, cols, vals, idx, N + ip, coef_y_ip)
    put(rows, cols, vals, idx, im, -coef_x_ip)
    put(rows, cols, vals, idx, N + im, -coef_y_ip)
    # J13: diag 2 M w, rank one u=-2M/Msum, v=M w
    put(rows, cols, vals, idx, 2 * N + idx, 2.0 * M * w)
    # J21
    put(rows, cols, vals, N + idx, N + ip, 0.5 * k)
    put(rows, cols, vals, N + idx, N + im, -0.5 * k)
    put(rows, cols, vals, N + idx, idx, -2.0 * (a + b))
    put(rows, cols, vals, N + idx, im, 2.0 * a)
    put(rows, cols, vals, N + idx, ip, 2.0 * b)
    put(rows, cols, vals, N + idx, 2 * N + idx, 2.0 * Ntil[:, 0])
    # J31
    put(rows, cols, vals, 2 * N + idx, ip, -0.5 * k)
    put(rows, cols, vals, 2 * N + idx, im, 0.5 * k)
    put(rows, cols, vals, 2 * N + idx, N + idx, -2.0 * (a + b))
    put(rows, cols, vals, 2 * N + idx, N + im, 2.0 * a)
    put(rows, cols, vals, 2 * N + idx, N + ip, 2.0 * b)
    put(rows, cols, vals, 2 * N + idx, 2 * N + idx, 2.0 * Ntil[:, 1])

    A0 = build_matrix(rows, cols, vals, N)
    u = np.zeros(3 * N)
    v = np.zeros(3 * N)
    u[:N] = -2.0 * M / Msum
    v[2 * N:3 * N] = M * w
    return F, A0, u, v


def step_be(Xm, km, tau, n, sign_preserving=False, tol=1e-12, maxit=20,
            X0=None, k0=None, line_search=True):
    N = len(Xm)
    if X0 is None or k0 is None:
        X, k, _ = step_l(Xm, Xm, km, km, tau, n, startup=True,
                         sign_preserving=sign_preserving)
    else:
        X, k = np.array(X0, copy=True), np.array(k0, copy=True)

    F, A0, u, v = residual_jacobian_be(X, k, Xm, km, tau, n,
                                       sign_preserving=sign_preserving)
    f2 = float(np.linalg.norm(F))
    finf = float(np.linalg.norm(F, np.inf))
    converged = finf < tol
    it = 0
    lu_count = 0
    for it in range(1, maxit + 1):
        if converged:
            break
        delta, _ = sherman_morrison(A0, -F, u, v)
        lu_count += 1
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            Xn = X + alpha * np.column_stack([delta[:N], delta[N:2 * N]])
            kn = k + alpha * delta[2 * N:]
            Fn, A0n, un, vn = residual_jacobian_be(
                Xn, kn, Xm, km, tau, n, sign_preserving=sign_preserving)
            fn2 = float(np.linalg.norm(Fn))
            fninf = float(np.linalg.norm(Fn, np.inf))
            if (not line_search) or fn2 <= (1.0 - 1e-4 * alpha) * f2:
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            converged = False
            break
        step_norm = float(np.linalg.norm(alpha * delta, np.inf))
        X, k, F, A0, u, v = Xn, kn, Fn, A0n, un, vn
        f2, finf = fn2, fninf
        if step_norm < tol or finf < tol:
            converged = True
            break
    return X, k, dict(iters=it, residual=finf, residual2=f2,
                      converged=bool(converged),
                      lu_count=lu_count, nnz=A0.nnz)
