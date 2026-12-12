# -*- coding: utf-8 -*-
"""Shared infrastructure for the numerical experiments.

All runs are written to results/raw/*.npz with a JSON manifest in
results/logs/manifest_<experiment>.json.  Raw data are the source of truth;
tables and figures are generated from them.
"""

import hashlib
import io
import json
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)
ROOT = os.path.dirname(CODE)
RAW = os.path.join(ROOT, 'results', 'raw')
PROC = os.path.join(ROOT, 'results', 'processed')
FIG = os.path.join(ROOT, 'results', 'figures')
TAB = os.path.join(ROOT, 'results', 'tables')
LOG = os.path.join(ROOT, 'results', 'logs')

import sys
sys.path.insert(0, CODE)

import shapes
import geometry as geo
import metrics
import solver
import diagnostics as diagmod

QUICK = False

SHAPES = {
    'ellipse': lambda N: shapes.ellipse(N, 2.0, 1.0),
    'flower': lambda N: shapes.flower(N, 2.0, 0.5, 8),
    'circle': lambda N: shapes.circle(N, 2.0),
    'ellipse_distorted': lambda N: shapes.distorted_ellipse(N, 2.0, 1.0, 0.08),
}


def ensure_dirs():
    for d in (RAW, PROC, FIG, TAB, LOG):
        os.makedirs(d, exist_ok=True)


def code_version():
    h = hashlib.sha1()
    for fn in ('geometry.py', 'solver.py', 'metrics.py', 'shapes.py',
               os.path.join('schemes', 'assemble.py'),
               os.path.join('schemes', 'bgn2_l.py'),
               os.path.join('schemes', 'bgn2_naive.py'),
               os.path.join('schemes', 'bgn2_sp.py'),
               os.path.join('schemes', 'reference_peili.py')):
        p = os.path.join(CODE, fn)
        if os.path.exists(p):
            h.update(io.open(p, 'rb').read())
    return h.hexdigest()[:12]


def _qpath(path):
    if not QUICK:
        return path
    base, ext = os.path.splitext(path)
    return base + '_quick' + ext


def save_json(obj, path):
    path = _qpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, 'w', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with io.open(path, encoding='utf-8') as f:
        return json.load(f)


def init_curve(shape, N):
    X0 = SHAPES[shape](N)
    k0 = geo.initial_curvature(X0)
    return X0, k0


def metrics_pair(X, Y):
    """Manifold and Hausdorff; manifold falls back to nan if not star-shaped."""
    try:
        m = metrics.manifold_distance(X, Y)
    except Exception:
        m = float('nan')
    h = metrics.hausdorff_distance(X, Y)
    return m, h


def diag_to_arrays(diag):
    keys = ['m', 't', 'area', 'area_rel', 'perimeter', 'mesh_ratio',
            'min_nonadjacent_distance', 'self_intersection',
            'circularity', 'mean_curvature', 'newton_iters',
            'newton_residual', 'newton_converged', 'lu_count', 'reg_calls',
            'area_proj', 'Eplus', 'Eminus', 'kbar_min']
    out = {}
    for k in keys:
        vals = [d.get(k) for d in diag]
        if k in ('newton_converged', 'self_intersection', 'area_proj'):
            out[k] = np.array([bool(v) for v in vals])
        else:
            out[k] = np.array([np.nan if v is None else float(v) for v in vals])
    return out


def run_case(name, shape, N, T, M, n, scheme='sp', regularization=False,
             mesh_threshold=1.5, sign_preserving=False, snapshots=(),
             save=True, quiet=True, newton_maxit=20, startup_maxit=None,
             newton_tol=1e-8, line_search=True, damping=0.0, theta_alpha=0.0,
             homotopy=False, area_projection=False, strict=True, extra=None,
             diagnostics=False, catch_errors=False):
    """Run one case, save raw npz, and return (out, manifest)."""
    ensure_dirs()
    X0, k0 = init_curve(shape, N)
    t0 = time.perf_counter()
    out = solver.run(X0, k0, T, M, n, scheme=scheme,
                     snapshots=snapshots,
                     sign_preserving=sign_preserving,
                     regularization=regularization,
                     mesh_threshold=mesh_threshold,
                     newton_maxit=newton_maxit,
                     startup_maxit=startup_maxit,
                     newton_tol=newton_tol,
                     line_search=line_search,
                     damping=damping,
                     theta_alpha=theta_alpha,
                     homotopy=homotopy,
                     area_projection=area_projection,
                     strict=strict, progress=False,
                     return_last_args=diagnostics,
                     catch_errors=catch_errors)
    wall = time.perf_counter() - t0
    arr = diag_to_arrays(out['diag'])
    its = arr['newton_iters'][1:]
    res = arr['newton_residual'][1:]
    kb = arr.get('kbar_min', np.array([np.nan]))
    kbar_min = float(np.nanmin(kb)) if np.any(np.isfinite(kb)) else float('nan')
    manifest = dict(
        name=name, shape=shape, N=N, T=T, M=M, tau=T / M, n=n,
        scheme=scheme, regularization=bool(regularization),
        mesh_threshold=mesh_threshold,
        sign_preserving=bool(sign_preserving),
        damping=float(damping),
        theta_alpha=float(theta_alpha),
        newton_maxit=int(newton_maxit),
        newton_tol=float(newton_tol),
        area_projection=bool(area_projection),
        strict=bool(strict),
        homotopy=bool(homotopy),
        wall_s=round(wall, 4),
        area_rel_max=float(np.nanmax(np.abs(arr['area_rel']))),
        newton_mean=float(np.mean(its)) if len(its) else 0.0,
        newton_max=int(np.max(its)) if len(its) else 0,
        newton_fail=int(np.sum(~arr['newton_converged'][1:])),
        newton_residual_max=float(np.nanmax(res)) if len(res) else 0.0,
        lu_total=int(np.sum(arr['lu_count'])),
        reg_calls=int(out.get('reg_calls', 0)),
        perimeter_first=float(arr['perimeter'][0]),
        perimeter_last=float(arr['perimeter'][-1]),
        mesh_ratio_max=float(np.nanmax(arr['mesh_ratio'])),
        self_intersection_monitor=True,
        min_nonadjacent_distance_min=float(
            np.nanmin(arr['min_nonadjacent_distance'])),
        self_intersection_any=bool(np.any(arr['self_intersection'])),
        kbar_min=kbar_min,
        status='ok',
        code_version=code_version(),
        date=time.strftime('%Y-%m-%d %H:%M:%S'),
    )
    if out.get('error'):
        manifest['error'] = out['error']
        manifest['failed_phase'] = out.get('failed_phase')
        manifest['failed_step'] = out.get('failed_step')
        manifest['status'] = 'fail'
    manifest['solver_stagnation'] = bool(
        manifest['newton_fail'] > 0
        and np.isfinite(manifest['newton_residual_max'])
        and manifest['newton_residual_max'] <= 1e-8)
    if diagnostics:
        d = diagmod.final_step_diagnostics(
            scheme, out['X'], out['k'], out.get('last_args'),
            T / M, n, sign_preserving=sign_preserving)
        manifest.update(d)
    if extra:
        manifest.update(extra)
    if save and not QUICK:
        payload = dict(X=out['X'], k=out['k'],
                       snap_t=np.array([t for t, _ in out['snaps']], dtype=float),
                       snap_X=np.array([X for _, X in out['snaps']], dtype=float)
                       if out['snaps'] else np.zeros((0, N, 2)))
        for k in arr:
            payload['diag_' + k] = arr[k]
        np.savez(os.path.join(RAW, name + '.npz'), **payload)
    if not quiet:
        print(f"    {name}: wall={wall:.2f}s area_rel={manifest['area_rel_max']:.2e} "
              f"newton={manifest['newton_mean']:.1f}/{manifest['newton_max']}")
    return out, manifest


def run_reference(name, shape, N_ref, M_ref, n, T, scheme='sp',
                  reference_of='E1', reference_level='R1', **kwargs):
    """Run a reference solution and tag its manifest (D9).

    Returns (out, manifest).  Reference levels: R1 = production reference,
    R2 = finer reference used for the e_ref self-check.
    """
    extra = dict(reference_of=reference_of, reference_level=reference_level)
    extra.update(kwargs.pop('extra', None) or {})
    return run_case(name, shape, N_ref, T, M_ref, n, scheme=scheme,
                    extra=extra, **kwargs)


def failure_flags(manifest):
    """Boolean failure flags from the Stage A criteria (失败判据.md)."""
    flags = []
    if int(manifest.get('newton_fail', 0)) > 0:
        flags.append('F_NEWTON')
    if float(manifest.get('mesh_ratio_max', 0.0)) > 10.0:
        flags.append('F_MESH')
    dmin = manifest.get('min_nonadjacent_distance_min')
    if manifest.get('self_intersection_any', False) or (
            dmin is not None and np.isfinite(dmin) and dmin < 1e-10):
        flags.append('F_SELF')
    for key in ('area_rel_max', 'newton_residual_max'):
        val = manifest.get(key)
        if val is not None and not np.isfinite(val):
            flags.append('F_NAN')
            break
    return flags


def append_manifest(exp, entries):
    ensure_dirs()
    path = os.path.join(LOG, f'manifest_{exp}.json')
    path = _qpath(path)
    save_json(dict(experiment=exp, code_version=code_version(),
                   date=time.strftime('%Y-%m-%d %H:%M:%S'),
                   entries=entries), path)
    return path


def csv_table(path, header, rows):
    path = _qpath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with io.open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(','.join(header) + '\n')
        for row in rows:
            f.write(','.join(str(x) for x in row) + '\n')
