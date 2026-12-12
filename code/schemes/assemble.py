# -*- coding: utf-8 -*-
"""Shared assembly helpers for the SP-BGN2 / L-BGN2 / BE-AGA schemes.

Unknown ordering: U = [x_0..x_{N-1}, y_0..y_{N-1}, kappa_0..kappa_{N-1}].
Row blocks:        F1 (N), F2^x (N), F2^y (N).

All systems are written in the "multiplied by 2" scaling:
  regular step : cx = 1/tau,  startup step : cx = 2/tau.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

import geometry as geo


def lumped(X):
    """Return e, le, Nv, M, Msum for the polygon X."""
    e, le, Nv, M = geo.geometry(X)
    return e, le, Nv, M, float(np.sum(M))


def s_coeffs(le):
    """Coefficients of S(X) on the frozen geometry: a=1/l_{i-1}, b=1/l_i."""
    a = 1.0 / np.roll(le, 1)
    b = 1.0 / le
    return a, b


def put(rows, cols, vals, r, c, v):
    """Append entries to COO lists (broadcasting v)."""
    r = np.asarray(r).ravel()
    c = np.asarray(c).ravel()
    rows.append(r)
    cols.append(c)
    vals.append(np.broadcast_to(np.asarray(v, dtype=float), np.shape(r)).ravel())


def build_matrix(rows, cols, vals, N):
    return coo_matrix((np.concatenate(vals),
                       (np.concatenate(rows), np.concatenate(cols))),
                      shape=(3 * N, 3 * N)).tocsr()


def sherman_morrison(A0, b, u, v, lu=None):
    """Solve (A0 + u v^T) x = b.

    Returns (x, lu).  If u or v is zero, this is a plain sparse solve.
    """
    if not np.any(u) or not np.any(v):
        if lu is None:
            lu = splu(A0.tocsc())
        return lu.solve(b), lu
    if lu is None:
        lu = splu(A0.tocsc())
    y = lu.solve(b)
    z = lu.solve(u)
    den = 1.0 + float(np.dot(v, z))
    if abs(den) < 1e-14:
        raise np.linalg.LinAlgError("Sherman-Morrison denominator is zero")
    return y - z * (float(np.dot(v, y)) / den), lu


def area_gradient_average(X, Xp):
    """Ntil_i = 1/2 (N_i(X) + N_i(Xp))."""
    return 0.5 * (geo.area_gradient(X) + geo.area_gradient(Xp))


def power_weight(kbar, n, sign_preserving=False):
    """w = n * kbar^(n-1) (or n*|kbar|^(n-1)) and Lambda = kbar^n (or kbar|kbar|^(n-1))."""
    if sign_preserving:
        absk = np.abs(kbar)
        Lam = kbar * absk ** (n - 1)
        w = n * absk ** (n - 1)
    else:
        Lam = kbar ** n
        w = n * kbar ** (n - 1)
    return Lam, w
