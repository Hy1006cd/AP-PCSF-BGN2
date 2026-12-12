# -*- coding: utf-8 -*-
"""Time marching and diagnostics for SP-BGN2 / L-BGN2 / BE-AGA."""

import time

import numpy as np

import geometry as geo
import metrics
from schemes.bgn2_sp import step_sp
from schemes.bgn2_l import step_l
from schemes.bgn2_naive import step_naive
from schemes.bgn2_jst import step_jst
from schemes.reference_peili import step_be


def _one_step(scheme, Xm, Xp, kp, km, tau, n, startup,
              sign_preserving, newton_tol, newton_maxit, line_search=True,
              damping=0.0, theta_alpha=0.0, homotopy=False):
    if scheme == 'sp':
        return step_sp(Xm, Xp, kp, km, tau, n, startup=startup,
                       sign_preserving=sign_preserving,
                       tol=newton_tol, maxit=newton_maxit,
                       line_search=line_search, damping=damping,
                       theta=0.5 + theta_alpha * tau)
    if scheme == 'l':
        return step_l(Xm, Xp, kp, km, tau, n, startup=startup,
                      sign_preserving=sign_preserving)
    if scheme == 'naive':
        return step_naive(Xm, Xp, kp, km, tau, n, startup=startup,
                          sign_preserving=sign_preserving,
                          tol=newton_tol, maxit=newton_maxit,
                          line_search=line_search, damping=damping)
    if scheme == 'jst':
        return step_jst(Xm, Xp, kp, km, tau, n, startup=startup,
                        sign_preserving=sign_preserving,
                        tol=newton_tol, maxit=newton_maxit,
                        line_search=line_search, damping=damping)
    if scheme == 'be' and homotopy and n > 1:
        # one-level continuation: the n=1 solution is a good initial guess
        Xh, kh, _ = step_be(Xm, km, tau, 1,
                            sign_preserving=sign_preserving,
                            tol=newton_tol, maxit=max(newton_maxit, 50),
                            line_search=line_search)
        return step_be(Xm, km, tau, n, sign_preserving=sign_preserving,
                       tol=newton_tol, maxit=max(newton_maxit, 50),
                       X0=Xh, k0=kh, line_search=line_search)
    if scheme == 'be':
        return step_be(Xm, km, tau, n, sign_preserving=sign_preserving,
                       tol=newton_tol, maxit=newton_maxit,
                       line_search=line_search)
    raise ValueError(f"unknown scheme {scheme!r}")


def _project_area(X, k, target_area):
    """Uniform scaling about the centroid to enforce the target area."""
    A = geo.signed_area(X)
    if abs(A) < 1e-15:
        return X, k, 1.0
    scale = float(np.sqrt(target_area / A))
    c = metrics._centroid(X)
    Xp = c + scale * (X - c)
    return Xp, k / scale, scale


def _diag(m, t, X, k, Xprev, Xcur, info, A0_area, reg_calls=0,
          area_proj=False, kprev=None):
    _, le, Nv, M = geo.geometry(X)
    A = geo.signed_area(X)
    L = float(np.sum(le))
    mr = float(np.max(le) / np.min(le))
    # D8 simplicity monitor; skip the O(N^2)-worst-case check once the mesh
    # is already far beyond the failure threshold (F_MESH dominates).
    if mr <= 20.0:
        min_nd, self_int = geo.min_nonadjacent_distance(X)
    else:
        min_nd, self_int = float('nan'), True
    Eplus = Eminus = None
    if Xprev is not None and Xcur is not None:
        _, le_cur, _, _ = geo.geometry(Xcur)
        _, le_prev, _, _ = geo.geometry(Xprev)
        # E^k = sum_i |h_i^k|^2 / |h_i^cur|, both measured on Gamma^cur
        Eplus = float(np.sum(le ** 2 / le_cur))
        Eminus = float(np.sum(le_prev ** 2 / le_cur))
    kbar_min = float('nan')
    if kprev is not None:
        kbar_min = float(np.min(0.5 * (np.asarray(k) + np.asarray(kprev))))
    return dict(
        m=int(m), t=float(t),
        area=float(A), area_rel=float((A - A0_area) / A0_area),
        perimeter=L,
        mesh_ratio=mr,
        min_nonadjacent_distance=float(min_nd),
        self_intersection=bool(self_int),
        circularity=float(4.0 * np.pi * A / (L * L)),
        mean_curvature=float(np.dot(M, k) / np.sum(M)),
        newton_iters=int(info.get('iters', 0)),
        newton_residual=float(info.get('residual', 0.0)),
        newton_converged=bool(info.get('converged', True)),
        lu_count=int(info.get('lu_count', 0)),
        reg_calls=int(reg_calls),
        area_proj=bool(area_proj),
        Eplus=Eplus, Eminus=Eminus,
        kbar_min=kbar_min,
    )


def run(X0, k0, T, M, n, scheme='sp', snapshots=(), sign_preserving=False,
        regularization=False, mesh_threshold=2.0, newton_tol=1e-11,
        newton_maxit=20, startup_maxit=None, line_search=True, damping=0.0,
        theta_alpha=0.0, homotopy=False, area_projection=False, strict=True,
        progress=False, return_last_args=False, catch_errors=False):
    """March from t=0 to T with M uniform steps.

    Returns dict(X, k, diag, snaps, wall, tau, area0).  If
    return_last_args is True, the dict also contains the arguments of the
    last (non-startup) step, for post-hoc Jacobian diagnostics.  If
    catch_errors is True, an exception raised inside a step is recorded in
    the returned dict (``error``, ``failed_phase``, ``failed_step``) and
    the last good state is returned instead of propagating; the default
    False keeps the previous behavior.
    """
    X0 = np.asarray(X0, dtype=float)
    k0 = np.asarray(k0, dtype=float)
    tau = T / M
    A0 = geo.signed_area(X0)
    diag = []
    snaps = []
    snap_times = sorted(set([0.0] + [float(s) for s in snapshots]))

    def maybe_snap(t, X):
        if not snap_times:
            return
        # record the closest requested time once
        for st in snap_times:
            if st <= t + 1e-14 and abs(t - st) <= 0.5 * tau + 1e-14:
                if not any(abs(ss[0] - st) < 1e-14 for ss in snaps):
                    snaps.append((float(t), X.copy()))

    maybe_snap(0.0, X0)
    diag.append(_diag(0, 0.0, X0, k0, None, None,
                      dict(iters=0, residual=0.0, converged=True), A0))

    t0 = time.perf_counter()
    reg_calls = 0

    def _failure(exc, phase, step, Xlast, klast):
        """Partial result used when catch_errors=True."""
        return dict(X=Xlast, k=klast, diag=diag, snaps=snaps,
                    wall=time.perf_counter() - t0, tau=tau, area0=A0,
                    reg_calls=reg_calls,
                    error=f"{type(exc).__name__}: {exc}",
                    failed_phase=phase, failed_step=int(step))

    # startup: one BGN1-AGA step for every scheme (D2)
    try:
        X1, k1, info = _one_step('be', X0, X0, k0, k0, tau, n, True,
                                 sign_preserving, newton_tol,
                                 newton_maxit if startup_maxit is None else startup_maxit,
                                 line_search, damping, theta_alpha, homotopy)
    except Exception as exc:                           # noqa: BLE001
        if not catch_errors:
            raise
        return _failure(exc, 'startup', 0, X0, k0)
    if strict and not info.get('converged', True):
        raise RuntimeError(f"startup step did not converge: {info}")
    if area_projection and scheme == 'sp':
        X1, k1, _ = _project_area(X1, k1, A0)
    diag.append(_diag(1, tau, X1, k1, X0, X0, info, A0, reg_calls,
                      area_proj=(area_projection and scheme == 'sp')))
    maybe_snap(tau, X1)

    Xprev, kprev = X0, k0
    Xcur, kcur = X1, k1
    last_args = None
    for m in range(1, M):
        regularize_now = (regularization
                          and geo.mesh_ratio(Xcur) > mesh_threshold)
        try:
            if regularize_now:
                # D1: replace this step by one BGN1-AGA step (area exact)
                Xn, kn, info = _one_step('be', Xcur, Xprev, kprev, kcur,
                                         tau, n, False, sign_preserving,
                                         newton_tol, newton_maxit,
                                         line_search, damping, theta_alpha,
                                         homotopy)
                reg_calls += 1
                info['regularized'] = True
            else:
                Xn, kn, info = _one_step(scheme, Xcur, Xprev, kprev, kcur,
                                         tau, n, False, sign_preserving,
                                         newton_tol, newton_maxit,
                                         line_search, damping, theta_alpha,
                                         homotopy)
                info['regularized'] = False
        except Exception as exc:                       # noqa: BLE001
            if not catch_errors:
                raise
            return _failure(exc, 'step', m + 1, Xcur, kcur)
        if return_last_args and m == M - 1:
            last_args = dict(Xm=Xcur, Xp=Xprev, kp=kprev, km=kcur,
                             regularized=bool(info.get('regularized', False)))
        if strict and not info.get('converged', True):
            raise RuntimeError(f"step m={m+1} did not converge: {info}")
        if area_projection and scheme == 'sp':
            Xn, kn, _ = _project_area(Xn, kn, geo.signed_area(Xprev))
        diag.append(_diag(m + 1, (m + 1) * tau, Xn, kn, Xprev, Xcur, info, A0,
                          reg_calls,
                          area_proj=(area_projection and scheme == 'sp'),
                          kprev=kprev))
        maybe_snap((m + 1) * tau, Xn)
        Xprev, kprev = Xcur, kcur
        Xcur, kcur = Xn, kn
        if progress and (m + 1) % max(1, M // 10) == 0:
            print(f"    step {m+1}/{M}  area_rel={diag[-1]['area_rel']:.2e}",
                  flush=True)

    wall = time.perf_counter() - t0
    out = dict(X=Xcur, k=kcur, diag=diag, snaps=snaps, wall=wall,
               tau=tau, area0=A0, reg_calls=reg_calls)
    if return_last_args:
        out['last_args'] = last_args
    return out
