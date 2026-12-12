# -*- coding: utf-8 -*-
"""Numerical verification of the discrete area identity used by SP-BGN2.

Checks, for several polygons:
  (1) sum_i N_i = 0 (machine precision);
  (2) sum_i Ntil_i.(Xp_i-Xm_i) = A(Xp)-A(Xm)  (nodal form);
  (3) the same identity with the edge-wise averaged normal;
  (4) sum_i M_i (Lambda_i - <Lambda>) = 0 for arbitrary nodal Lambda.

Run:  python -I code/tests/test_area_identity.py
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import geometry as geo  # noqa: E402


def circle(N=97, R=2.0, shift=0.0):
    t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False) + shift
    return np.column_stack([R * np.cos(t), R * np.sin(t)])


def ellipse(N=103, a=2.0, b=1.0, shift=0.0):
    t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False) + shift
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


def flower(N=131, a=2.0, b=0.5, k=8):
    t = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)
    r = a + b * np.cos(k * t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def random_polygon(N=37, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0.0, 2.0 * np.pi, N))
    r = scale * (0.7 + 0.6 * rng.random(N))
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def main():
    cases = []
    cases.append(("circle R=2", circle(), circle(shift=0.031)))
    cases.append(("ellipse", ellipse(), ellipse(shift=0.017)))
    cases.append(("flower k=8", flower(), flower(k=8)))
    # Perturb the flower to get a genuinely different second polygon.
    Xf = flower()
    rng = np.random.default_rng(7)
    cases.append(("flower perturbed", Xf + 0.04 * rng.standard_normal(Xf.shape),
                  Xf - 0.03 * rng.standard_normal(Xf.shape)))
    for s in range(5):
        cases.append((f"random {s}", random_polygon(seed=s), random_polygon(seed=100 + s)))

    max_nodal = 0.0
    max_edge = 0.0
    max_sumN = 0.0
    max_mean = 0.0
    for name, Xp, Xm in cases:
        err_n, lhs_n, rhs_n = geo.area_identity_error(Xp, Xm)
        err_e, lhs_e, rhs_e = geo.edgewise_area_identity_error(Xp, Xm)
        max_nodal = max(max_nodal, err_n)
        max_edge = max(max_edge, err_e)

        _, _, Nv, M = geo.geometry(Xm)
        max_sumN = max(max_sumN, float(np.max(np.abs(np.sum(Nv, axis=0)))))

        rng = np.random.default_rng(3)
        lam = rng.standard_normal(len(M))
        ann = abs(float(np.dot(M, lam - geo.mean_lumped(lam, M))))
        max_mean = max(max_mean, ann)

        print(f"{name:18s} nodal={err_n:.3e} edge={err_e:.3e} "
              f"sumN={np.max(np.abs(np.sum(Nv, axis=0))):.3e} mean={ann:.3e}")

    print()
    print(f"max nodal area-identity error : {max_nodal:.3e}")
    print(f"max edgewise area-identity err: {max_edge:.3e}")
    print(f"max |sum_i N_i|               : {max_sumN:.3e}")
    print(f"max mean-annihilation residual : {max_mean:.3e}")

    tol = 1e-11
    ok = (max_nodal < tol and max_edge < tol and max_sumN < tol and max_mean < tol)
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
