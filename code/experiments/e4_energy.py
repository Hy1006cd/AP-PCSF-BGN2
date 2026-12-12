# -*- coding: utf-8 -*-
"""E4: staggered energy and perimeter dissipation.

36 configurations = 3 shapes x 4 n x 3 meshes with (N,M) =
(64,80), (128,160), (256,320) so that tau/h is fixed; schemes APB (sp),
L (l) and BGN1-AGA (be).  T=0.2.

Violation criteria (relative):
  * APB/L: |E^{m+1}-E^{m-1}| > 1e-12 * max(1,|E^m|);
  * BGN1-AGA: L^{m+1}-L^m > 1e-12 * max(1,L^m).
The interlaced perimeter difference is reported as a diagnostic.  The
nonconvex flower uses the sign-preserving g for even n (for odd n g equals
the plain power); failures are classified as expected_fail / scheme_fail.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common

CONFIG = dict(
    shapes=['ellipse', 'flower', 'circle'],
    ns=[1, 2, 3, 4],
    meshes=[(64, 80), (128, 160), (256, 320)],
    T=0.2,
    schemes=['sp', 'l', 'be'],
    newton_tol=1e-10, newton_maxit=20, be_maxit=50,
    tol_rel=1e-12,
)
NAMES = {'sp': 'APB', 'l': 'L', 'be': 'BGN1AGA'}


def _nan():
    return float('nan')


def _violations(diag, scheme, tol_rel):
    E = np.array([x['Eplus'] if x['Eplus'] is not None else np.nan
                  for x in diag], dtype=float)
    Em = np.array([x['Eminus'] if x['Eminus'] is not None else np.nan
                   for x in diag], dtype=float)
    per = np.array([x['perimeter'] for x in diag], dtype=float)

    dE = E[1:] - Em[1:]
    mE = np.isfinite(dE)
    relE = (dE[mE] / np.maximum(1.0, np.abs(E[1:][mE]))
            if np.any(mE) else np.array([]))
    viol_E = int(np.sum(relE > tol_rel))
    max_dE = float(np.max(dE[mE])) if np.any(mE) else 0.0
    min_dE = float(np.min(dE[mE])) if np.any(mE) else 0.0

    dL = per[1:] - per[:-1]
    relL = dL / np.maximum(1.0, per[:-1])
    viol_L_seq = int(np.sum(relL > tol_rel))
    max_dL_seq = float(np.max(dL)) if len(dL) else 0.0
    min_dL_seq = float(np.min(dL)) if len(dL) else 0.0

    dLi = per[2:] - per[:-2]
    relLi = (dLi / np.maximum(1.0, per[1:-1])
             if len(dLi) else np.array([]))
    viol_L_int = int(np.sum(relLi > tol_rel))
    max_dL_int = float(np.max(dLi)) if len(dLi) else 0.0

    relevant = viol_E if scheme in ('sp', 'l') else viol_L_seq
    max_relevant = (max_dE if scheme in ('sp', 'l') else max_dL_seq)
    return dict(viol_E=viol_E, max_dE=max_dE, min_dE=min_dE,
                viol_L_seq=viol_L_seq, max_dL_seq=max_dL_seq,
                min_dL_seq=min_dL_seq,
                viol_L_int=viol_L_int, max_dL_int=max_dL_int,
                relevant_viol=relevant, max_relevant=max_relevant)


def _classify(rec, shape, scheme, n):
    area = rec['area_rel_max']
    psi = rec['mesh_ratio_max']
    bounded = (np.isfinite(area) and np.isfinite(psi)
               and psi <= 20.0 and area <= 1e-2)
    if rec.get('exception') or not bounded:
        if shape == 'flower':
            return 'expected_fail'
        if scheme == 'l' and n >= 3:
            return 'scheme_fail'
        return 'fail'
    if rec['relevant_viol'] == 0:
        if rec['newton_fail'] > 0:
            return 'ok_stagnation' if rec['solver_stagnation'] else 'fail'
        return 'ok'
    solver_level = max(rec['newton_residual_max'], 1e-12)
    if rec['max_relevant'] <= 10.0 * solver_level:
        return 'ok_solver_violation'
    if scheme == 'l' and n >= 3:
        return 'scheme_fail'
    return 'violation_fail'


def _run(name, shape, N, T, M, n, scheme, variant=False, maxit=20):
    rec = dict(name=name, shape=shape, N=N, M=M, tau=T / M, T=T, n=n,
               scheme=scheme, variant='g' if variant else 'plain',
               area_rel_max=_nan(), mesh_ratio_max=_nan(),
               mesh_ratio_final=_nan(), newton_fail=0,
               newton_residual_max=_nan(), solver_stagnation=False,
               wall_s=_nan(), status='fail', failure_flags=[], reason='',
               viol_E=0, max_dE=_nan(), min_dE=_nan(),
               viol_L_seq=0, max_dL_seq=_nan(), min_dL_seq=_nan(),
               viol_L_int=0, max_dL_int=_nan(), relevant_viol=0,
               max_relevant=_nan())
    try:
        out, man = common.run_case(
            name, shape, N, T, M, n, scheme=scheme, regularization=False,
            sign_preserving=variant, newton_tol=CONFIG['newton_tol'],
            newton_maxit=maxit, strict=False,
            homotopy=(scheme == 'be' and shape == 'flower'))
    except Exception as exc:                       # noqa: BLE001
        rec['reason'] = f"{type(exc).__name__}: {exc}"[:300]
        rec['failure_flags'] = ['F_NEWTON']
        rec['exception'] = True
        return None, None, rec
    v = _violations(out['diag'], scheme, CONFIG['tol_rel'])
    rec.update(v)
    rec.update(
        area_rel_max=float(man.get('area_rel_max', _nan())),
        mesh_ratio_max=float(man.get('mesh_ratio_max', _nan())),
        mesh_ratio_final=float(out['diag'][-1]['mesh_ratio']),
        newton_fail=int(man.get('newton_fail', 0)),
        newton_residual_max=float(man.get('newton_residual_max', _nan())),
        solver_stagnation=bool(man.get('solver_stagnation', False)),
        wall_s=float(man.get('wall_s', _nan())),
        failure_flags=common.failure_flags(man),
    )
    return out, man, rec


def _aggregate(rows):
    out = []
    keys = []
    for r in rows:
        k = (r['scheme'], r['n'])
        if k not in keys:
            keys.append(k)
    for scheme, n in keys:
        sub = [r for r in rows if r['scheme'] == scheme and r['n'] == n]
        good = [r for r in sub
                if r['status'] in ('ok', 'ok_stagnation',
                                   'ok_solver_violation')]
        out.append(dict(
            scheme=scheme, n=n, total=len(sub),
            ok=sum(1 for r in sub if r['status'] == 'ok'),
            stagnation=sum(1 for r in sub
                           if r['status'] == 'ok_stagnation'),
            solver=sum(1 for r in sub
                       if r['status'] == 'ok_solver_violation'),
            expected=sum(1 for r in sub if r['status'] == 'expected_fail'),
            scheme_fail=sum(1 for r in sub if r['status'] == 'scheme_fail'),
            fail=sum(1 for r in sub if r['status'] == 'violation_fail'
                     or r['status'] == 'fail'),
            viol_E=int(np.nansum([r['viol_E'] for r in good
                                  if r['scheme'] in ('sp', 'l')])),
            viol_L_seq=int(np.nansum([r['viol_L_seq'] for r in good
                                      if r['scheme'] == 'be'])),
            max_psi=(float(np.nanmax([r['mesh_ratio_max'] for r in good]))
                     if good else _nan()),
            max_area=(float(np.nanmax([r['area_rel_max'] for r in good]))
                      if good else _nan()),
        ))
    return out


def main():
    common.ensure_dirs()
    entries, rows = [], []
    for shape in CONFIG['shapes']:
        for N, M in CONFIG['meshes']:
            for n in CONFIG['ns']:
                for scheme in CONFIG['schemes']:
                    variant = (shape == 'flower' and n % 2 == 0)
                    tag = '_g' if variant else ''
                    name = f"e4_{shape}_n{n}_N{N}_M{M}_{scheme}{tag}"
                    out, man, rec = _run(
                        name, shape, N, CONFIG['T'], M, n, scheme,
                        variant=variant,
                        maxit=(CONFIG['be_maxit'] if scheme == 'be'
                               else CONFIG['newton_maxit']))
                    rec['status'] = _classify(rec, shape, scheme, n)
                    rows.append(rec)
                    if man is not None:
                        man['status'] = rec['status']
                        man['failure_flags'] = rec['failure_flags']
                        entries.append(man)
                    print(f"[E4] {shape:7s} N={N:3d} n={n} "
                          f"{scheme:3s}: {rec['status']:20s} "
                          f"vE={rec['viol_E']:3d} vL={rec['viol_L_seq']:3d} "
                          f"Psi={rec['mesh_ratio_final']:.2f}")
    summary = _aggregate(rows)
    common.append_manifest('e4_energy', entries)
    common.save_json(dict(experiment='E4_energy', config=CONFIG, rows=rows,
                          aggregate=summary),
                     os.path.join(common.PROC, 'e4_energy.json'))

    hdr = ['shape', 'scheme', 'n', 'N', 'M', 'tau', 'variant', 'status',
           'viol_E', 'max_dE', 'min_dE', 'viol_L_seq', 'max_dL_seq',
           'min_dL_seq', 'viol_L_int', 'max_dL_int', 'Psi_max', 'Psi_final',
           'area_rel_max', 'newton_fail', 'newton_res_max']
    common.csv_table(
        os.path.join(common.PROC, 'e4_energy.csv'), hdr,
        [[r['shape'], NAMES.get(r['scheme'], r['scheme']), r['n'], r['N'],
          r['M'], f"{r['tau']:.3e}", r['variant'], r['status'],
          r['viol_E'], f"{r['max_dE']:.3e}", f"{r['min_dE']:.3e}",
          r['viol_L_seq'], f"{r['max_dL_seq']:.3e}", f"{r['min_dL_seq']:.3e}",
          r['viol_L_int'], f"{r['max_dL_int']:.3e}",
          f"{r['mesh_ratio_max']:.3f}", f"{r['mesh_ratio_final']:.3f}",
          f"{r['area_rel_max']:.3e}", r['newton_fail'],
          f"{r['newton_residual_max']:.3e}"] for r in rows])

    ahdr = ['scheme', 'n', 'total', 'ok', 'stagnation', 'solver', 'expected',
            'scheme_fail', 'fail', 'viol_E', 'viol_L_seq', 'max_Psi',
            'max_area']
    common.csv_table(
        os.path.join(common.PROC, 'e4_summary.csv'), ahdr,
        [[NAMES.get(r['scheme'], r['scheme']), r['n'], r['total'], r['ok'],
          r['stagnation'], r['solver'], r['expected'], r['scheme_fail'],
          r['fail'], r['viol_E'], r['viol_L_seq'], f"{r['max_psi']:.3f}",
          f"{r['max_area']:.3e}"] for r in summary])
    print("[E4] done -> results/processed/e4_energy.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
