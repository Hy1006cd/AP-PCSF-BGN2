# -*- coding: utf-8 -*-
"""E1: temporal convergence of APB-BGN2, L-BGN2 and naive BGN2.

Configuration (Step 9, after the N=512 floor check):

* ellipse, n = 1,2,3,4, T = 0.2, N = 2048,
  M = 5,10,20,40,80,160, tau = T/M.
* One APB reference per n: N = 2048, M_ref = 1280 (D4: APB/L/naive share it).
* A second APB reference at M = 640 gives the same-grid metric floor
  d_M(ref640, ref1280) and the Richardson estimate e_ref ~ d/3.
* Floor check at N = 512 and 1024 (reference at the same N, M_ref = 640;
  M_ref = 1280 develops Newton failures at N = 512).
* L/naive are compared with the same APB reference (D4).  Because the
  pairings differ (N^m vs Nbar^m), their fixed-N errors contain an O(h^2)
  scheme difference; this is reported, not hidden.
* Diagnostic same-scheme references (report only, not Table 3):
  L n=2 vs an L reference at M=320; naive n=3,4 vs naive references at M=640.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import metrics
import shapes
import geometry as geo


CONFIG = dict(
    N=2048, T=0.2, Ms=[5, 10, 20, 40, 80, 160], M_ref=1280, M_ref2=640,
    ns=[1, 2, 3, 4], schemes=['sp', 'l', 'naive'],
    floor_check_Ns=[512, 1024], floor_check_Ms=[5, 10, 20, 40, 80, 160],
    floor_check_M_ref=640,
    diagnostics=True,
    newton_tol=1e-12, newton_maxit=20,
)


def safe_metrics(X, Xref):
    """Manifold distance (nan if not star-shaped) and Hausdorff."""
    try:
        m = metrics.manifold_distance(X, Xref)
    except Exception:
        m = float('nan')
    try:
        h = metrics.hausdorff_distance(X, Xref)
    except Exception:
        h = float('nan')
    return m, h


def _tau_over_h(N, M, T):
    X0 = shapes.ellipse(N)
    L0 = geo.polygon_perimeter(X0)
    return (T / M) / (L0 / N)


def run_series(shape, n, cfg, scheme, refs, save=True):
    """One (shape, n, scheme) series over cfg['Ms']."""
    N, T = cfg['N'], cfg['T']
    rows = []
    for M in cfg['Ms']:
        name = f"e1_{shape}_n{n}_N{N}_M{M}_{scheme}"
        row = dict(name=name, shape=shape, n=n, scheme=scheme, N=N, M=M,
                   tau=T / M, tau_over_h=_tau_over_h(N, M, T))
        try:
            out, man = common.run_case(
                name, shape, N, T, M, n, scheme=scheme,
                regularization=False, sign_preserving=False,
                homotopy=False, newton_maxit=cfg['newton_maxit'],
                newton_tol=cfg['newton_tol'], area_projection=False,
                strict=False, save=save)
            man = dict(man)
            flags = common.failure_flags(man)
            man['failure_flags'] = flags
            if flags:
                man['status'] = 'fail'
            m, h = safe_metrics(out['X'], refs['R1']['X'])
            if not np.all(np.isfinite(out['X'])):
                flags = flags + ['F_NAN']
                man['failure_flags'] = flags
                man['status'] = 'fail'
            row.update(manifold=m, hausdorff=h,
                       area_rel_max=man.get('area_rel_max'),
                       newton_mean=man.get('newton_mean'),
                       newton_max=man.get('newton_max'),
                       newton_fail=man.get('newton_fail'),
                       mesh_ratio_max=man.get('mesh_ratio_max'),
                       min_nonadjacent_distance_min=man.get(
                           'min_nonadjacent_distance_min'),
                       self_intersection_any=man.get('self_intersection_any'),
                       wall_s=man.get('wall_s'),
                       status=man['status'], failure_flags=flags,
                       manifest=man)
        except Exception as exc:
            row.update(manifold=float('nan'), hausdorff=float('nan'),
                       status='fail', failure_flags=['F_MESH'],
                       reason=f"{type(exc).__name__}: {exc}",
                       manifest=None)
        rows.append(row)
    return rows


def add_ratios_and_fit(rows, key='manifold', suffix=''):
    """Adjacent ratios/orders and log-log fits over non-floor points.

    Returns fits over (i) all non-floor points (``all``) and (ii) the
    non-floor points with M >= 10 (``M10``, the asymptotic range; M=5 can be
    pre-asymptotic when the temporal error is large).
    """
    vals = [r[key] for r in rows]
    for i, r in enumerate(rows):
        if i == 0:
            r['ratio' + suffix] = None
            r['order' + suffix] = None
        else:
            a, b = vals[i - 1], vals[i]
            if (a is not None and b is not None
                    and np.isfinite(a) and np.isfinite(b)
                    and a > 0 and b > 0):
                r['ratio' + suffix] = float(a / b)
                r['order' + suffix] = float(np.log(a / b) / np.log(2.0))
            else:
                r['ratio' + suffix] = None
                r['order' + suffix] = None

    def fit(points):
        if len(points) < 3:
            return None
        x = np.array([np.log(r['tau']) for r in points])
        y = np.array([np.log(r[key]) for r in points])
        return float(np.polyfit(x, y, 1)[0])

    nonfloor = [r for r in rows if (not r.get('floor', False)
                                    and r.get('status') == 'ok'
                                    and r.get(key) is not None
                                    and np.isfinite(r[key]) and r[key] > 0)]
    m10 = [r for r in nonfloor if r['M'] >= 10]
    return dict(fit_all=fit(nonfloor), fit_M10=fit(m10),
                n_points_all=len(nonfloor), n_points_M10=len(m10))


def run_references(n, cfg):
    N, T, M_ref = cfg['N'], cfg['T'], cfg['M_ref']
    name = f"e1_ref_ellipse_n{n}_N{N}_M{M_ref}_sp"
    out, man = common.run_reference(
        name, 'ellipse', N, M_ref, n, T, scheme='sp',
        reference_of='E1', reference_level='R1',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    name2 = f"e1_ref2_ellipse_n{n}_N{N}_M{cfg['M_ref2']}_sp"
    out2, man2 = common.run_reference(
        name2, 'ellipse', N, cfg['M_ref2'], n, T, scheme='sp',
        reference_of='E1', reference_level='R2',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    floor = safe_metrics(out2['X'], out['X'])[0]
    e_ref = floor / 3.0 if np.isfinite(floor) else float('nan')
    return dict(R1=out, R2=out2, R1_man=man, R2_man=man2,
                floor=floor, e_ref=e_ref)


def run_floor_check(cfg):
    """Floor check at N=512/1024 with a same-N APB reference."""
    T = cfg['T']
    out = dict(config=dict(Ns=cfg['floor_check_Ns'],
                           Ms=cfg['floor_check_Ms'],
                           M_ref=cfg['floor_check_M_ref']), results=[])
    for N in cfg['floor_check_Ns']:
        ref_name = f"e1_floor_ref_N{N}_M{cfg['floor_check_M_ref']}_sp"
        ref, ref_man = common.run_reference(
            ref_name, 'ellipse', N, cfg['floor_check_M_ref'], 2, T,
            scheme='sp', reference_of='E1_floor', reference_level='R1',
            regularization=False, newton_maxit=cfg['newton_maxit'],
            newton_tol=cfg['newton_tol'], strict=False)
        rows = []
        for M in cfg['floor_check_Ms']:
            name = f"e1_floor_N{N}_M{M}_sp"
            try:
                case, man = common.run_case(
                    name, 'ellipse', N, T, M, 2, scheme='sp',
                    regularization=False, newton_maxit=cfg['newton_maxit'],
                    newton_tol=cfg['newton_tol'], strict=False)
                m, h = safe_metrics(case['X'], ref['X'])
                rows.append(dict(name=name, N=N, M=M, tau=T / M,
                                 manifold=m, hausdorff=h,
                                 status='ok' if not common.failure_flags(man)
                                 else 'fail',
                                 failure_flags=common.failure_flags(man)))
            except Exception as exc:
                rows.append(dict(name=name, N=N, M=M, tau=T / M,
                                 manifold=float('nan'),
                                 hausdorff=float('nan'), status='fail',
                                 failure_flags=['F_MESH'],
                                 reason=f"{type(exc).__name__}: {exc}"))
        # plateau estimate: smallest error at M >= 40
        plateau = [r['manifold'] for r in rows
                   if r['M'] >= 40 and np.isfinite(r['manifold'])]
        out['results'].append(dict(
            N=N, ref=ref_man, rows=rows,
            orders=metrics.convergence_order(
                [r['manifold'] for r in rows]),
            plateau=float(min(plateau)) if plateau else float('nan')))
    return out


def run_diagnostics(cfg):
    """Same-scheme reference checks for L and naive (report only)."""
    if not cfg['diagnostics']:
        return {}
    T, N = cfg['T'], cfg['N']
    out = {}

    # L, n=2: L reference at M=320 (M>=640 is contaminated by the L
    # instability, see the experiment report).
    ref_name = f"e1_diag_lref_n2_N{N}_M320_l"
    ref, ref_man = common.run_reference(
        ref_name, 'ellipse', N, 320, 2, T, scheme='l',
        reference_of='E1_diag', reference_level='R1',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    rows = []
    for M in [20, 40, 80, 160]:
        name = f"e1_diag_l_n2_N{N}_M{M}_l"
        case, man = common.run_case(
            name, 'ellipse', N, T, M, 2, scheme='l',
            regularization=False, newton_maxit=cfg['newton_maxit'],
            newton_tol=cfg['newton_tol'], strict=False)
        rows.append(dict(M=M, tau=T / M,
                         manifold=safe_metrics(case['X'], ref['X'])[0]))
    out['L_n2'] = dict(ref=ref_man, rows=rows,
                       orders=metrics.convergence_order(
                           [r['manifold'] for r in rows]))

    # naive, n=3,4: naive reference at M=640.
    out['naive'] = {}
    for n in (3, 4):
        ref_name = f"e1_diag_naiveref_n{n}_N{N}_M640_naive"
        ref, ref_man = common.run_reference(
            ref_name, 'ellipse', N, 640, n, T, scheme='naive',
            reference_of='E1_diag', reference_level='R1',
            regularization=False, newton_maxit=cfg['newton_maxit'],
            newton_tol=cfg['newton_tol'], strict=False)
        rows = []
        for M in [20, 40, 80, 160]:
            name = f"e1_diag_naive_n{n}_N{N}_M{M}_naive"
            case, man = common.run_case(
                name, 'ellipse', N, T, M, n, scheme='naive',
                regularization=False, newton_maxit=cfg['newton_maxit'],
                newton_tol=cfg['newton_tol'], strict=False)
            rows.append(dict(M=M, tau=T / M,
                             manifold=safe_metrics(case['X'], ref['X'])[0]))
        out['naive'][f'n{n}'] = dict(
            ref=ref_man, rows=rows,
            orders=metrics.convergence_order(
                [r['manifold'] for r in rows]))
    return out


def main(quick=False):
    cfg = dict(CONFIG)
    if quick:
        cfg.update(N=512, Ms=[10, 20], M_ref=40, M_ref2=20, ns=[1, 2],
                   schemes=['sp', 'l', 'naive'], floor_check_Ns=[],
                   diagnostics=False)
    common.ensure_dirs()
    cases = []
    entries = []
    refs_by_n = {}
    self_checks = {}

    for n in cfg['ns']:
        print(f"\n[E1] n={n}: references")
        refs = run_references(n, cfg)
        refs_by_n[n] = refs
        entries.extend([refs['R1_man'], refs['R2_man']])
        for scheme in cfg['schemes']:
            print(f"  n={n} scheme={scheme}")
            rows = run_series('ellipse', n, cfg, scheme, refs)
            # floor decision and orders
            floor = refs['floor']
            e_ref = refs['e_ref']
            if np.isfinite(floor) and e_ref is not None and np.isfinite(e_ref):
                # reference_solution.md: fit only e >= max(3 e_sp, 5 e_ref);
                # e_sp is estimated by the same-grid floor d(ref640, ref1280).
                threshold = max(3.0 * floor, 5.0 * e_ref)
            elif np.isfinite(floor):
                threshold = 3.0 * floor
            else:
                threshold = float('nan')
            for r in rows:
                r['floor'] = bool(
                    np.isfinite(threshold)
                    and np.isfinite(r.get('manifold', np.nan))
                    and r['manifold'] <= threshold)
                r['e_ref_ratio'] = (
                    float(e_ref / r['manifold'])
                    if (e_ref is not None and np.isfinite(e_ref)
                        and np.isfinite(r.get('manifold', np.nan))
                        and r['manifold'] > 0) else None)
            fit_m = add_ratios_and_fit(rows, 'manifold', '')
            fit_h = add_ratios_and_fit(rows, 'hausdorff', '_h')
            nonfloor = [r for r in rows
                        if not r['floor'] and r.get('status') == 'ok'
                        and np.isfinite(r.get('manifold', np.nan))]
            e_min = min((r['manifold'] for r in nonfloor), default=float('nan'))
            n_failed = sum(1 for r in rows if r.get('status') != 'ok')
            case = dict(shape='ellipse', n=n, scheme=scheme, N=cfg['N'],
                        T=cfg['T'], Ms=cfg['Ms'], M_ref=cfg['M_ref'],
                        rows=rows, fit_manifold=fit_m, fit_hausdorff=fit_h,
                        floor_threshold=float(threshold)
                        if np.isfinite(threshold) else None,
                        n_nonfloor=len(nonfloor),
                        n_failed=n_failed,
                        status='fail' if n_failed else 'ok',
                        e_min_nonfloor=float(e_min),
                        e_ref=float(e_ref) if e_ref is not None else None,
                        e_ref_ratio=(float(e_ref / e_min)
                                     if (e_ref is not None and np.isfinite(e_ref)
                                         and np.isfinite(e_min) and e_min > 0)
                                     else None),
                        reference=dict(name=refs['R1_man']['name'],
                                       N=cfg['N'], M=cfg['M_ref']))
            cases.append(case)
            entries.extend([r['manifest'] for r in rows if r.get('manifest')])
            print(f"    fit_all={fit_m['fit_all'] if fit_m['fit_all'] is None else round(fit_m['fit_all'], 3)}"
                  f"  fit_M10={fit_m['fit_M10'] if fit_m['fit_M10'] is None else round(fit_m['fit_M10'], 3)}"
                  f"  nonfloor={len(nonfloor)}"
                  f"  e_ref/e_min={case['e_ref_ratio']}")
        self_checks[n] = dict(
            floor=refs['floor'], e_ref=refs['e_ref'],
            R1=refs['R1_man'], R2=refs['R2_man'])

    floor_check = run_floor_check(cfg) if cfg['floor_check_Ns'] else {}
    diagnostics = run_diagnostics(cfg)

    summary = dict(experiment='E1_temporal', config=cfg, cases=cases,
                   reference_self_checks=self_checks,
                   floor_check=floor_check, diagnostics=diagnostics)
    common.save_json(summary, os.path.join(common.PROC, 'e1_temporal.json'))
    if floor_check:
        common.save_json(floor_check,
                         os.path.join(common.PROC, 'e1_floor_check.json'))
    common.append_manifest('e1_temporal', entries)

    header = ['scheme', 'n', 'M', 'tau', 'tau_over_h', 'manifold',
              'ratio', 'order', 'hausdorff', 'order_h', 'floor',
              'e_ref_ratio', 'status', 'flags', 'area_rel_max',
              'newton_mean', 'newton_max', 'mesh_ratio_max', 'wall_s']
    rows = []
    for c in cases:
        for r in c['rows']:
            rows.append([
                c['scheme'], c['n'], r['M'], f"{r['tau']:.6e}",
                f"{r['tau_over_h']:.3e}",
                '' if not np.isfinite(r.get('manifold', np.nan))
                else f"{r['manifold']:.6e}",
                '' if r.get('ratio') is None else f"{r['ratio']:.4f}",
                '' if r.get('order') is None else f"{r['order']:.4f}",
                '' if not np.isfinite(r.get('hausdorff', np.nan))
                else f"{r['hausdorff']:.6e}",
                '' if r.get('order_h') is None else f"{r['order_h']:.4f}",
                'floor' if r.get('floor') else '',
                '' if r.get('e_ref_ratio') is None else f"{r['e_ref_ratio']:.4f}",
                r.get('status', 'fail'),
                ';'.join(r.get('failure_flags', [])),
                f"{r.get('area_rel_max', float('nan')):.3e}",
                f"{r.get('newton_mean', float('nan')):.2f}",
                r.get('newton_max', ''),
                f"{r.get('mesh_ratio_max', float('nan')):.3f}",
                f"{r.get('wall_s', float('nan')):.3f}"])
    common.csv_table(os.path.join(common.PROC, 'e1_temporal.csv'), header, rows)
    print("\n[E1] done -> results/processed/e1_temporal.json")
    return 0


if __name__ == '__main__':
    sys.exit(main(quick='--quick' in sys.argv))
