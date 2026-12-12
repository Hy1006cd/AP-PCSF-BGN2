# -*- coding: utf-8 -*-
"""Frozen-unit-normal BGN2 (JST-type) with implicit power.

Scheme (multiplied by 2), matching (2.5) of the manuscript:

  F1_i = cx * P_i . (X_i - X_i^p) + 2 M_i (Lambda_i - <Lambda>) = 0,
  F2_i^a = 2 P_i^a kbar_i - (S X)_i^a - (S X^p)_i^a = 0,

with

  P_i = mu_i n_i,   n_i = N_i(X^m) / |N_i(X^m)|,
  mu_i = 1/2 (|e_{i-1}| + |e_i|),
  kbar_i = 1/2 (kappa_i + kappa_i^p),
  Lambda_i = kbar_i^n  (or kbar_i |kbar_i|^{n-1}),
  cx = 1/tau (regular) or 2/tau (startup).

The geometry (n^m, mu^m, S coefficients) is frozen at Gamma^m, so the
system is linear in X^{m+1} and nonlinear only through Lambda(kbar).
This is the frozen-unit-normal variant used for the comparison with
Jiang--Su--Zhang, J. Comput. Phys. 514 (2024) 113220.

The Jacobian is assembled analytically; the rank-one mean term is handled
by Sherman-Morrison.  The initial guess is the L-BGN2 step.
"""

import numpy as np
import scipy.sparse as sp

import geometry as geo
from .assemble import (lumped, s_coeffs, put, build_matrix,
                       sherman_morrison, power_weight)
from .bgn2_l import step_l


def frozen_normal_pairing(Xm):
    """Return (P, M, Msum) with P_i = mu_i * n_i and n_i = N_i/|N_i|."""
    _, le, Nv, M, Msum = lumped(Xm)
    nrm = np.linalg.norm(Nv, axis=1)
    nrm = np.where(nrm > 1e-14, nrm, 1.0)
    nunit = Nv / nrm[:, None]
    P = M[:, None] * nunit
    return P, M, Msum


def residual_jacobian_jst(X, k, Xm, Xp, kp, tau, n,
                          startup=False, sign_preserving=False):
    """Return (F, A0, u, v) for the frozen-normal BGN2 residual at (X, k)."""
    N = len(Xm)
    _, le, _, M, Msum = lumped(Xm)
    a, b = s_coeffs(le)
    ip = (np.arange(N) + 1) % N
    im = (np.arange(N) - 1) % N
    idx = np.arange(N)

    P, _, _ = frozen_normal_pairing(Xm)
    D = X - Xp
    kbar = 0.5 * (k + kp)
    Lam, w = power_weight(kbar, n, sign_preserving)
    meanLam = float(np.dot(M, Lam) / Msum)
    cx = (2.0 if startup else 1.0) / tau

    F = np.zeros(3 * N)
    F[:N] = cx * np.sum(P * D, axis=1) + 2.0 * M * (Lam - meanLam)
    SX = geo.stiffness_action(X, le)
    SXp = geo.stiffness_action(Xp, le)
    F[N:2 * N] = 2.0 * P[:, 0] * kbar - (SX[:, 0] + SXp[:, 0])
    F[2 * N:3 * N] = 2.0 * P[:, 1] * kbar - (SX[:, 1] + SXp[:, 1])

    rows, cols, vals = [], [], []

    # ---- J11: F1 wrt X (P frozen: diagonal) ----
    put(rows, cols, vals, idx, idx, cx * P[:, 0])
    put(rows, cols, vals, idx, N + idx, cx * P[:, 1])

    # ---- J13: F1 wrt kappa (diagonal + rank one) ----
    put(rows, cols, vals, idx, 2 * N + idx, M * w)

    # ---- J21: F2^x wrt X ----
    put(rows, cols, vals, N + idx, idx, -(a + b))
    put(rows, cols, vals, N + idx, ip, b)
    put(rows, cols, vals, N + idx, im, a)

    # ---- J23: F2^x wrt kappa ----
    put(rows, cols, vals, N + idx, 2 * N + idx, P[:, 0])

    # ---- J31: F2^y wrt X ----
    put(rows, cols, vals, 2 * N + idx, N + idx, -(a + b))
    put(rows, cols, vals, 2 * N + idx, N + ip, b)
    put(rows, cols, vals, 2 * N + idx, N + im, a)

    # ---- J33: F2^y wrt kappa ----
    put(rows, cols, vals, 2 * N + idx, 2 * N + idx, P[:, 1])

    A0 = build_matrix(rows, cols, vals, N)

    u = np.zeros(3 * N)
    v = np.zeros(3 * N)
    u[:N] = -M / Msum
    v[2 * N:3 * N] = M * w
    return F, A0, u, v


def step_jst(Xm, Xp, kp, km, tau, n, startup=False, sign_preserving=False,
             tol=1e-12, maxit=20, X0=None, k0=None, line_search=True,
             damping=0.0):
    """One frozen-normal BGN2 step. Returns (Xnew, knew, info)."""
    N = len(Xm)
    if X0 is None or k0 is None:
        X, k, _ = step_l(Xm, Xp, kp, km, tau, n, startup=startup,
                         sign_preserving=sign_preserving)
    else:
        X, k = np.array(X0, copy=True), np.array(k0, copy=True)

    F, A0, u, v = residual_jacobian_jst(X, k, Xm, Xp, kp, tau, n,
                                        startup=startup,
                                        sign_preserving=sign_preserving)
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
            Fn, A0n, un, vn = residual_jacobian_jst(
                Xn, kn, Xm, Xp, kp, tau, n,
                startup=startup, sign_preserving=sign_preserving)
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

    Ml = lumped(Xm)[3]
    wvec = v[2 * N:] / Ml
    info = dict(iters=it, residual=finf, residual2=f2,
                converged=bool(converged), lu_count=lu_count, nnz=A0.nnz,
                w_min=float(np.min(wvec)), w_max=float(np.max(wvec)))
    return X, k, info
