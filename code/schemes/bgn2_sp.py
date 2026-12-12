# -*- coding: utf-8 -*-
"""SP-BGN2: area-gradient-averaged BGN2 with implicit power.

Residual (multiplied by 2):

  F1_i = cx * Ntil_i . (X_i - X_i^p) + 2 M_i (Lambda_i - <Lambda>) = 0,
  F2_i^a = 2 Ntil_i^a kbar_i - (S X)_i^a - (S X^p)_i^a = 0,

  Ntil_i = 1/2 (N_i(X) + N_i(X^p)),
  kbar_i = 1/2 (kappa_i + kappa_i^p),
  Lambda_i = kbar_i^n  (or kbar_i |kbar_i|^{n-1}),
  cx = 1/tau (regular) or 2/tau (startup).

The Jacobian is assembled analytically; the rank-one mean term is handled by
Sherman-Morrison.  The initial guess is the L-BGN2 step.
"""

import numpy as np
import scipy.sparse as sp

import geometry as geo
from .assemble import (lumped, s_coeffs, put, build_matrix,
                       sherman_morrison, area_gradient_average,
                       power_weight)
from .bgn2_l import step_l


def step_sp_picard(Xm, Xp, kp, km, tau, n, startup=False,
                   sign_preserving=False, tol=1e-11, maxit=30,
                   relaxation=1.0):
    """Picard (frozen-normal / frozen-power) iteration for the SP-BGN2 step.

    At each iteration, freeze Ntil = 1/2(N(X)+N(Xp)) and w = n*kbar^(n-1)
    at the current state and solve the *linear* L-BGN2 system.  At the fixed
    point the equations are exactly the SP-BGN2 equations, and the discrete
    area is conserved.

    This is more robust than a full Newton step for the present saddle-point
    system, whose Jacobian can be poorly scaled.
    """
    N = len(Xm)
    X, k, _ = step_l(Xm, Xp, kp, km, tau, n, startup=startup,
                     sign_preserving=sign_preserving)
    info = dict(iters=0, residual=np.inf, converged=False, lu_count=0)
    prev = np.inf
    for it in range(1, maxit + 1):
        Ntil = area_gradient_average(X, Xp)
        kbar = 0.5 * (k + kp)
        _, w = power_weight(kbar, n, sign_preserving)
        Xn, kn, info = step_l(Xm, Xp, kp, km, tau, n, startup=startup,
                              sign_preserving=sign_preserving,
                              Ntil=Ntil, w=w)
        if relaxation != 1.0:
            Xn = X + relaxation * (Xn - X)
            kn = k + relaxation * (kn - k)
        diff = max(float(np.linalg.norm(Xn - X, np.inf)),
                   float(np.linalg.norm(kn - k, np.inf)))
        X, k = Xn, kn
        # residual of the true SP equations at the new state
        F, _, _, _ = residual_jacobian(X, k, Xm, Xp, kp, tau, n,
                                       startup=startup,
                                       sign_preserving=sign_preserving)
        finf = float(np.linalg.norm(F, np.inf))
        info.update(iters=it, residual=finf, residual2=float(np.linalg.norm(F)),
                    lu_count=it, converged=(finf < 10.0 * tol))
        if finf < 10.0 * tol or diff < tol:
            info['converged'] = True
            break
        if finf > 10.0 * prev:
            info['converged'] = False
            break
        prev = finf
    return X, k, info


def residual_jacobian(X, k, Xm, Xp, kp, tau, n,
                      startup=False, sign_preserving=False, theta=0.5):
    """Return (F, A0, u, v) for the SP-BGN2 residual at (X, k).

    theta = 1/2 is the pure CNLF; theta = 1/2 + alpha*tau is a filtered
    CNLF (second order, with O(tau^2) damping).  theta = 1 is backward Euler.
    """
    N = len(Xm)
    _, le, Nv_m, M, Msum = lumped(Xm)
    a, b = s_coeffs(le)
    ip = (np.arange(N) + 1) % N
    im = (np.arange(N) - 1) % N
    idx = np.arange(N)

    Ntil = area_gradient_average(X, Xp)
    D = X - Xp
    kbar = theta * k + (1.0 - theta) * kp
    Lam, w = power_weight(kbar, n, sign_preserving)
    meanLam = float(np.dot(M, Lam) / Msum)
    cx = (2.0 if startup else 1.0) / tau

    F = np.zeros(3 * N)
    F[:N] = cx * np.sum(Ntil * D, axis=1) + 2.0 * M * (Lam - meanLam)
    SX = geo.stiffness_action(X, le)
    SXp = geo.stiffness_action(Xp, le)
    F[N:2 * N] = 2.0 * Ntil[:, 0] * kbar - (SX[:, 0] + SXp[:, 0])
    F[2 * N:3 * N] = 2.0 * Ntil[:, 1] * kbar - (SX[:, 1] + SXp[:, 1])

    rows, cols, vals = [], [], []

    # ---- J11: F1 wrt X ----
    put(rows, cols, vals, idx, idx, cx * Ntil[:, 0])
    put(rows, cols, vals, idx, N + idx, cx * Ntil[:, 1])
    coef_x_ip = cx * 0.25 * (-D[:, 1])
    coef_y_ip = cx * 0.25 * D[:, 0]
    put(rows, cols, vals, idx, ip, coef_x_ip)
    put(rows, cols, vals, idx, N + ip, coef_y_ip)
    put(rows, cols, vals, idx, im, -coef_x_ip)
    put(rows, cols, vals, idx, N + im, -coef_y_ip)

    # ---- J13: F1 wrt kappa (diagonal + rank one) ----
    put(rows, cols, vals, idx, 2 * N + idx, 2.0 * theta * M * w)

    # ---- J21: F2^x wrt X ----
    put(rows, cols, vals, N + idx, N + ip, 0.5 * kbar)
    put(rows, cols, vals, N + idx, N + im, -0.5 * kbar)
    put(rows, cols, vals, N + idx, idx, -(a + b))
    put(rows, cols, vals, N + idx, im, a)
    put(rows, cols, vals, N + idx, ip, b)

    # ---- J23: F2^x wrt kappa ----
    put(rows, cols, vals, N + idx, 2 * N + idx, 2.0 * theta * Ntil[:, 0])

    # ---- J31: F2^y wrt X ----
    put(rows, cols, vals, 2 * N + idx, ip, -0.5 * kbar)
    put(rows, cols, vals, 2 * N + idx, im, 0.5 * kbar)
    put(rows, cols, vals, 2 * N + idx, N + idx, -(a + b))
    put(rows, cols, vals, 2 * N + idx, N + im, a)
    put(rows, cols, vals, 2 * N + idx, N + ip, b)

    # ---- J33: F2^y wrt kappa ----
    put(rows, cols, vals, 2 * N + idx, 2 * N + idx, 2.0 * theta * Ntil[:, 1])

    A0 = build_matrix(rows, cols, vals, N)

    u = np.zeros(3 * N)
    v = np.zeros(3 * N)
    u[:N] = -M / Msum
    v[2 * N:3 * N] = 2.0 * theta * M * w
    return F, A0, u, v


def step_sp(Xm, Xp, kp, km, tau, n, startup=False, sign_preserving=False,
            tol=1e-12, maxit=20, X0=None, k0=None, line_search=True,
            damping=0.0, theta=0.5):
    """One SP-BGN2 step. Returns (Xnew, knew, info).

    damping > 0 adds a small diagonal shift to the Newton matrix.  It does
    not change the discrete solution; it stabilizes the near-null modes of
    the saddle-point Jacobian (needed for strongly nonconvex shapes).
    """
    N = len(Xm)
    if X0 is None or k0 is None:
        X, k, _ = step_l(Xm, Xp, kp, km, tau, n,
                         startup=startup,
                         sign_preserving=sign_preserving)
    else:
        X, k = np.array(X0, copy=True), np.array(k0, copy=True)

    F, A0, u, v = residual_jacobian(X, k, Xm, Xp, kp, tau, n,
                                    startup=startup,
                                    sign_preserving=sign_preserving,
                                    theta=theta)
    f2 = float(np.linalg.norm(F))
    finf = float(np.linalg.norm(F, np.inf))
    converged = finf < tol
    it = 0
    lu_count = 0

    for it in range(1, maxit + 1):
        if converged:
            break
        delta, _ = sherman_morrison(A0 if damping == 0.0
                                    else A0 + damping * sp.eye(3 * N, format='csr'),
                                    -F, u, v)
        lu_count += 1
        alpha = 1.0
        accepted = False
        for _ls in range(10):
            Xn = X + alpha * np.column_stack([delta[:N], delta[N:2 * N]])
            kn = k + alpha * delta[2 * N:]
            Fn, A0n, un, vn = residual_jacobian(
                Xn, kn, Xm, Xp, kp, tau, n,
                startup=startup, sign_preserving=sign_preserving,
                theta=theta)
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

    M = lumped(Xm)[3]
    wvec = v[2 * N:] / M
    info = dict(iters=it, residual=finf, residual2=f2,
                converged=bool(converged), lu_count=lu_count, nnz=A0.nnz,
                w_min=float(np.min(wvec)), w_max=float(np.max(wvec)))
    return X, k, info
