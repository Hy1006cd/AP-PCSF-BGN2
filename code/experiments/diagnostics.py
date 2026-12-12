# -*- coding: utf-8 -*-
"""Post-hoc diagnostics for the last time step of a run.

The diagnostics are assembled at the final state from the *arguments of the
last step* (returned by ``solver.run(..., return_last_args=True)``).  They do
not change the time marching; they only report

  * ``linear_residual``: infinity-norm residual of the linear solve at the
    final state (for L-BGN2 this is the residual of its single linear system);
  * ``cond_est``: dense 2-norm condition-number estimate of the final
    Jacobian ``A0 + u v^T`` (only for 3N <= DENSE_LIMIT).

If the run is not finite or the Jacobian is singular, the corresponding
entries are ``nan``/``inf``; the caller records them without aborting.
"""

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from schemes.assemble import sherman_morrison
from schemes.bgn2_sp import residual_jacobian as residual_jacobian_sp
from schemes.bgn2_l import assemble_l
from schemes.bgn2_naive import residual_jacobian_naive
from schemes.reference_peili import residual_jacobian_be

DENSE_LIMIT = 1536          # 3N; above this the dense condition estimate is skipped


def _assembled(scheme, X, k, last, tau, n, sign_preserving):
    """Return (F, A0, u, v) at the final state, or (None, ...) on failure."""
    Xm, Xp, kp, km = last['Xm'], last['Xp'], last['kp'], last['km']
    if last.get('regularized') and scheme != 'be':
        scheme = 'be'
    if scheme == 'sp':
        return residual_jacobian_sp(X, k, Xm, Xp, kp, tau, n,
                                    startup=False,
                                    sign_preserving=sign_preserving)
    if scheme == 'naive':
        return residual_jacobian_naive(X, k, Xm, Xp, kp, tau, n,
                                       startup=False,
                                       sign_preserving=sign_preserving)
    if scheme == 'be':
        return residual_jacobian_be(X, k, Xm, km, tau, n,
                                    sign_preserving=sign_preserving)
    if scheme == 'l':
        A0, u, v, rhs, _ = assemble_l(Xm, Xp, kp, km, tau, n,
                                      startup=False,
                                      sign_preserving=sign_preserving)
        U = np.concatenate([X[:, 0], X[:, 1], k])
        F = A0 @ U + u * float(np.dot(v, U)) - rhs
        return F, A0, u, v
    raise ValueError(f"unknown scheme {scheme!r}")


def final_step_diagnostics(scheme, X, k, last, tau, n, sign_preserving=False):
    """Return dict with ``linear_residual``, ``cond_est`` and ``status``."""
    out = dict(linear_residual=float('nan'),
               linear_residual_final=float('nan'),
               cond_est=float('nan'),
               diagnostics_status='unavailable')
    if last is None:
        return out
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(k))):
        out['diagnostics_status'] = 'nonfinite'
        return out
    try:
        F, A0, u, v = _assembled(scheme, X, k, last, tau, n,
                                 sign_preserving)
        F = np.asarray(F, dtype=float)
        n3 = A0.shape[0]
        if scheme == 'l':
            # No Newton solve: F is the residual of the single linear system.
            out['linear_residual'] = float(np.linalg.norm(F, np.inf))
            out['linear_residual_final'] = out['linear_residual']
            delta = np.zeros(n3)
        else:
            delta, _ = sherman_morrison(A0, -F, u, v)
            out['linear_residual'] = float(np.linalg.norm(
                A0 @ delta + u * float(np.dot(v, delta)) + F, np.inf))
            out['linear_residual_final'] = out['linear_residual']
        if n3 <= DENSE_LIMIT:
            J = A0.toarray() + np.outer(u, v)
            try:
                out['cond_est'] = float(np.linalg.cond(J))
            except np.linalg.LinAlgError:
                out['cond_est'] = float('inf')
        else:
            out['cond_est'] = float('nan')
        out['diagnostics_status'] = 'ok'
    except Exception as exc:                       # noqa: BLE001
        out['diagnostics_status'] = f"{type(exc).__name__}: {exc}"
    return out


if __name__ == '__main__':
    print('diagnostics module; import from experiments scripts')
