# -*- coding: utf-8 -*-
"""Discrete geometry for planar polygonal curves.

Conventions
-----------
* Vertices X : (N,2), counter-clockwise.
* Edges e_i = X_{i+1} - X_i.
* Outward unit normal on edge i: n_i = (e_i^y, -e_i^x) / |e_i|.
* Area gradient N_i = 1/2 (X_{i+1} - X_{i-1})^perp,  (a)^perp = (a_y, -a_x).
  Then N_i = dA/dX_i for the signed area A = 1/2 sum_i X_i x X_{i+1},
  and sum_i N_i = 0 exactly (up to round-off).
* Lumped mass M_i = 1/2 (|e_{i-1}| + |e_i|); sum_i M_i = perimeter.
* Lumped inner product of a nodal vector v with a P1 test function phi:
      (v, phi)^h = sum_i M_i v_i phi_i.
  For the BGN normal pairing with an edge-wise normal n, the correct nodal
  weight is N_i = 1/2 (|e_i| n_i + |e_{i-1}| n_{i-1}) (NOT M_i n_i).

Area identity used by the SP-BGN2 scheme
----------------------------------------
For any two polygons Xm (time m-1) and Xp (time m+1), define

    Ntil_i = 1/2 ( N_i(Xp) + N_i(Xm) ).

Then, exactly,

    sum_i Ntil_i . (Xp_i - Xm_i) = A(Xp) - A(Xm).

This is the polarization identity for the quadratic area functional.
"""

import numpy as np
from scipy.spatial import cKDTree


def geometry(X):
    """Return (e, le, Nv, M) for a closed polygon X:(N,2)."""
    X = np.asarray(X, dtype=float)
    e = np.roll(X, -1, axis=0) - X
    le = np.linalg.norm(e, axis=1)
    s = 0.5 * (np.roll(e, 1, axis=0) + e)
    Nv = np.column_stack([s[:, 1], -s[:, 0]])
    M = 0.5 * (le + np.roll(le, 1))
    return e, le, Nv, M


def area_gradient(X):
    """N_i = dA/dX_i = 1/2 (X_{i+1} - X_{i-1})^perp."""
    return geometry(X)[2]


def signed_area(X):
    """Signed area 1/2 sum_i X_i x X_{i+1}; positive for CCW."""
    X = np.asarray(X, dtype=float)
    x, y = X[:, 0], X[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1)))


def polygon_area(X):
    """Unsigned enclosed area (kept for compatibility with earlier code)."""
    return abs(signed_area(X))


def polygon_perimeter(X):
    e = np.roll(X, -1, axis=0) - X
    return float(np.sum(np.linalg.norm(e, axis=1)))


def stiffness_action(X, le):
    """(S X)_i = (X_i - X_{i-1})/|e_{i-1}| - (X_{i+1} - X_i)/|e_i|."""
    e = np.roll(X, -1, axis=0) - X
    ep = np.roll(e, 1, axis=0)
    lp = np.roll(le, 1)
    return ep / lp[:, None] - e / le[:, None]


def initial_curvature(X):
    """Least-squares lumped curvature kappa_i = N_i.(S X)_i / |N_i|^2."""
    _, le, Nv, _ = geometry(X)
    SX = stiffness_action(X, le)
    return np.sum(Nv * SX, axis=1) / np.sum(Nv * Nv, axis=1)


def mean_lumped(v, M):
    """Lumped arc-length mean <v> = sum_i M_i v_i / sum_i M_i."""
    return float(np.dot(M, v) / np.sum(M))


def area_gradient_average(Xp, Xm):
    """Ntil_i = 1/2 (N_i(Xp) + N_i(Xm))."""
    return 0.5 * (area_gradient(Xp) + area_gradient(Xm))


def area_identity_error(Xp, Xm):
    """Check sum_i Ntil_i.(Xp_i-Xm_i) = A(Xp)-A(Xm); return absolute error."""
    Ntil = area_gradient_average(Xp, Xm)
    D = np.asarray(Xp) - np.asarray(Xm)
    lhs = float(np.sum(Ntil * D))
    rhs = signed_area(Xp) - signed_area(Xm)
    return abs(lhs - rhs), lhs, rhs


def edgewise_area_identity_error(Xp, Xm):
    """Same identity written with the edge-wise averaged normal.

    ntil_j = (h_j(Xp) + h_j(Xm))^perp / (2 |h_j(Xm)|), h_j = X_{j+1}-X_j.
    The lumped pairing over Gamma_m uses weights |h_j(Xm)|/2 at the two
    endpoints.  Returns (error, lhs, rhs).
    """
    Xp = np.asarray(Xp, dtype=float)
    Xm = np.asarray(Xm, dtype=float)
    hp = np.roll(Xp, -1, axis=0) - Xp
    hm = np.roll(Xm, -1, axis=0) - Xm
    lm = np.linalg.norm(hm, axis=1)
    ntil = np.column_stack([hp[:, 1] + hm[:, 1], -(hp[:, 0] + hm[:, 0])]) / (2.0 * lm[:, None])
    D = Xp - Xm
    lhs = 0.0
    N = len(Xm)
    for j in range(N):
        ip = (j + 1) % N
        lhs += 0.5 * lm[j] * (D[j] + D[ip]) @ ntil[j]
    rhs = signed_area(Xp) - signed_area(Xm)
    return abs(lhs - rhs), lhs, rhs


def mesh_ratio(X):
    e = np.roll(X, -1, axis=0) - X
    le = np.linalg.norm(e, axis=1)
    return float(le.max() / le.min())


# ---------------------------------------------------------------------------
# Simplicity monitor (D8)
# ---------------------------------------------------------------------------

def _segment_pair_distances(p1, p2, q1, q2):
    """Minimum distance for pairs of segments (p1,p2) and (q1,q2).

    All arguments are (m,2).  Returns (dist, proper_intersection) where
    dist[i] is the segment-segment distance and proper_intersection[i] is
    True when the two open segments cross.
    """
    def point_segment(p, a, b):
        ab = b - a
        l2 = np.sum(ab * ab, axis=1)
        l2 = np.where(l2 > 0.0, l2, 1.0)
        t = np.clip(np.sum((p - a) * ab, axis=1) / l2, 0.0, 1.0)
        proj = a + t[:, None] * ab
        return np.linalg.norm(p - proj, axis=1)

    d = np.minimum.reduce([
        point_segment(p1, q1, q2), point_segment(p2, q1, q2),
        point_segment(q1, p1, p2), point_segment(q2, p1, p2)])

    def orient(a, b, c):
        return ((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1])
                - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))

    o1 = orient(p1, p2, q1)
    o2 = orient(p1, p2, q2)
    o3 = orient(q1, q2, p1)
    o4 = orient(q1, q2, p2)
    crossing = (o1 * o2 < 0.0) & (o3 * o4 < 0.0)
    return np.where(crossing, 0.0, d), crossing


def min_nonadjacent_distance(X):
    """Minimum distance between non-adjacent edges; also detect crossings.

    Two edges are adjacent when they share a vertex (cyclic index distance
    <= 1); those pairs are excluded.  Candidate pairs are found with a
    KD-tree on edge midpoints (radius 2.5 * max edge length), so the cost is
    O(N log N + candidate pairs) instead of O(N^2).

    Returns (min_distance, self_intersection).  For a degenerate or badly
    tangled polygon the candidate set may be large; callers should skip the
    check when the mesh ratio is already far beyond the failure threshold.
    """
    X = np.asarray(X, dtype=float)
    N = len(X)
    if N < 4:
        return float('inf'), False
    B = np.roll(X, -1, axis=0)
    le = np.linalg.norm(B - X, axis=1)
    mids = 0.5 * (X + B)
    radius = 2.5 * float(np.max(le))
    tree = cKDTree(mids)
    pairs = tree.query_pairs(radius, output_type='ndarray')
    if len(pairs) == 0:
        return float('inf'), False
    d = np.abs(pairs[:, 0] - pairs[:, 1])
    d = np.minimum(d, N - d)
    pairs = pairs[d > 1]
    if len(pairs) == 0:
        return float('inf'), False
    i, j = pairs[:, 0], pairs[:, 1]
    dist, crossing = _segment_pair_distances(X[i], B[i], X[j], B[j])
    return float(np.min(dist)), bool(np.any(crossing))

