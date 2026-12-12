# -*- coding: utf-8 -*-
"""E2: spatial convergence of APB-BGN2 (ellipse, n=2,3).

Configuration (Step 9; D5-rev1):

* N = 64,128,256,512, M = 320, T = 0.2, tau = T/M.
* R1 reference: N_ref = 2048, M = 320 (same M as the tests).
* R2 reference: N_ref2 = 4096, M = 320, used for the e_ref self-check.
* Stability scan (D5-rev1 evidence): M in {2560,512,320,256} at
  N in {64,256,512}, n=2; failures are recorded, not hidden.
* Temporal floor: e_t = d_M(APB N=2048 M=320, APB N=2048 M=1280) must be
  below e_space(N=512)/3.
"""
import json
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
    T=0.2, M=320, Ns=[64, 128, 256, 512], N_ref=2048, N_ref2=4096,
    ns=[2, 3], scheme='sp', newton_tol=1e-12, newton_maxit=20,
    stability_Ms=[2560, 512, 448, 384, 320, 256],
    stability_Ns=[64, 256, 512],
    stability_n=2,
    time_ref_M=1280,
)


def safe_metrics(X, Xref):
    try:
        m = metrics.manifold_distance(X, Xref)
    except Exception:
        m = float('nan')
    try:
        h = metrics.hausdorff_distance(X, Xref)
    except Exception:
        h = float('nan')
    return m, h


def tau_over_h(N, M, T):
    L0 = geo.polygon_perimeter(shapes.ellipse(N))
    return (T / M) / (L0 / N)


def run_family(n, cfg):
    T, M = cfg['T'], cfg['M']
    N_ref = cfg['N_ref']
    ref_name = f"e2_ref_ellipse_n{n}_N{N_ref}_M{M}_sp"
    ref, ref_man = common.run_reference(
        ref_name, 'ellipse', N_ref, M, n, T, scheme='sp',
        reference_of='E2', reference_level='R1',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    ref2_name = f"e2_ref2_ellipse_n{n}_N{cfg['N_ref2']}_M{M}_sp"
    ref2, ref2_man = common.run_reference(
        ref2_name, 'ellipse', cfg['N_ref2'], M, n, T, scheme='sp',
        reference_of='E2', reference_level='R2',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    e_ref = safe_metrics(ref['X'], ref2['X'])[0]

    rows = []
    for N in cfg['Ns']:
        name = f"e2_ellipse_n{n}_N{N}_M{M}_sp"
        row = dict(name=name, n=n, N=N, M=M, tau=T / M,
                   tau_over_h=tau_over_h(N, M, T), h=geo.polygon_perimeter(
                       shapes.ellipse(N)) / N)
        try:
            out, man = common.run_case(
                name, 'ellipse', N, T, M, n, scheme='sp',
                regularization=False, newton_maxit=cfg['newton_maxit'],
                newton_tol=cfg['newton_tol'], strict=False)
            flags = common.failure_flags(man)
            if flags:
                man['status'] = 'fail'
            man['failure_flags'] = flags
            m, h = safe_metrics(out['X'], ref['X'])
            l2, h1 = metrics.l2_h1_arclength(out['X'], ref['X'],
                                             Nout=min(N, 512))
            row.update(manifold=m, hausdorff=h, L2=l2, H1=h1,
                       area_rel_max=man.get('area_rel_max'),
                       newton_mean=man.get('newton_mean'),
                       newton_max=man.get('newton_max'),
                       newton_fail=man.get('newton_fail'),
                       mesh_ratio_max=man.get('mesh_ratio_max'),
                       min_nonadjacent_distance_min=man.get(
                           'min_nonadjacent_distance_min'),
                       wall_s=man.get('wall_s'), status=man['status'],
                       failure_flags=flags, manifest=man)
        except Exception as exc:
            row.update(manifold=float('nan'), hausdorff=float('nan'),
                       L2=float('nan'), H1=float('nan'), status='fail',
                       failure_flags=['F_MESH'],
                       reason=f"{type(exc).__name__}: {exc}")
        rows.append(row)

    ratios = np.array(cfg['Ns'][1:]) / np.array(cfg['Ns'][:-1])
    orders = {}
    for key in ('manifold', 'hausdorff', 'L2', 'H1'):
        errs = [r[key] for r in rows]
        for i, r in enumerate(rows):
            r['order_' + key] = (
                None if i == 0 else
                (float(np.log(errs[i - 1] / errs[i]) / np.log(ratios[i - 1]))
                 if (np.isfinite(errs[i - 1]) and np.isfinite(errs[i])
                     and errs[i - 1] > 0 and errs[i] > 0) else None))
        orders[key] = metrics.convergence_order(errs, ratios=ratios)

    nonfloor = [r for r in rows if r.get('status') == 'ok']
    e_min = min((r['manifold'] for r in nonfloor
                 if np.isfinite(r['manifold'])), default=float('nan'))
    return dict(n=n, Ns=cfg['Ns'], M=M, N_ref=N_ref, N_ref2=cfg['N_ref2'],
                scheme='sp', T=T, ref=ref_man, ref2=ref2_man,
                e_ref=float(e_ref), e_min=float(e_min),
                e_ref_ratio=(float(e_ref / e_min)
                             if np.isfinite(e_ref) and np.isfinite(e_min)
                             and e_min > 0 else None),
                rows=rows, orders=orders)


def run_stability_scan(cfg):
    """D5-rev1 evidence: record which (M,N) combinations are stable."""
    T = cfg['T']
    rows = []
    for M in cfg['stability_Ms']:
        for N in cfg['stability_Ns']:
            name = f"e2_scan_n{cfg['stability_n']}_N{N}_M{M}_sp"
            row = dict(name=name, N=N, M=M, n=cfg['stability_n'], tau=T / M)
            try:
                out, man = common.run_case(
                    name, 'ellipse', N, T, M, cfg['stability_n'],
                    scheme='sp', regularization=False,
                    newton_maxit=cfg['newton_maxit'],
                    newton_tol=cfg['newton_tol'], strict=False)
                flags = common.failure_flags(man)
                row.update(status='ok' if not flags else 'fail',
                           failure_flags=flags,
                           area_rel_max=man.get('area_rel_max'),
                           newton_fail=man.get('newton_fail'),
                           mesh_ratio_max=man.get('mesh_ratio_max'))
            except Exception as exc:
                row.update(status='fail', failure_flags=['F_MESH'],
                           reason=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    return dict(config=dict(Ms=cfg['stability_Ms'], Ns=cfg['stability_Ns'],
                            n=cfg['stability_n']), rows=rows)


def run_time_floor(cfg):
    """e_t = d_M(M=320, M=1280) at N=2048, n=2, and the space/3 check."""
    T = cfg['T']
    n = 2
    N = cfg['N_ref']
    name = f"e2_floor_ref_n{n}_N{N}_M{cfg['time_ref_M']}_sp"
    ref, man = common.run_reference(
        name, 'ellipse', N, cfg['time_ref_M'], n, T, scheme='sp',
        reference_of='E2_floor', reference_level='R1',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    name320 = f"e2_floor_n{n}_N{N}_M{cfg['M']}_sp"
    out, man320 = common.run_case(
        name320, 'ellipse', N, T, cfg['M'], n, scheme='sp',
        regularization=False, newton_maxit=cfg['newton_maxit'],
        newton_tol=cfg['newton_tol'], strict=False)
    e_t = safe_metrics(out['X'], ref['X'])[0]
    return dict(name=name320, e_t=float(e_t), ref=man)


def main(quick=False):
    cfg = dict(CONFIG)
    if quick:
        cfg.update(M=32, Ns=[32, 64], N_ref=128, N_ref2=256,
                   ns=[2], stability_Ms=[32], stability_Ns=[32],
                   time_ref_M=64)
    common.ensure_dirs()
    cases = []
    entries = []
    for n in cfg['ns']:
        print(f"\n[E2] n={n}")
        family = run_family(n, cfg)
        cases.append(family)
        entries.extend([family['ref'], family['ref2']])
        entries.extend([r['manifest'] for r in family['rows']
                        if r.get('manifest')])
        print("  orders manifold:",
              " ".join(f"{o:.2f}" for o in family['orders']['manifold']),
              " e_ref/e_min:", family['e_ref_ratio'])
        for r in family['rows']:
            print(f"    N={r['N']:4d}  dM={r['manifold']:.3e}"
                  f"  dH={r['hausdorff']:.3e}  status={r['status']}")

    scan = run_stability_scan(cfg)
    time_floor = run_time_floor(cfg)
    # space floor: e_space at N=512 from the n=2 family
    fam2 = next((c for c in cases if c['n'] == 2), None)
    e_space_512 = float('nan')
    if fam2 is not None:
        row512 = next((r for r in fam2['rows'] if r['N'] == 512), None)
        if row512 is not None:
            e_space_512 = row512['manifold']
    floor_check = dict(
        e_t=time_floor['e_t'], e_space_N512=float(e_space_512),
        ratio=(float(time_floor['e_t'] / e_space_512)
               if (np.isfinite(time_floor['e_t']) and np.isfinite(e_space_512)
                   and e_space_512 > 0) else None),
        passed=(bool(np.isfinite(time_floor['e_t'])
                     and np.isfinite(e_space_512)
                     and time_floor['e_t'] < e_space_512 / 3.0)),
        M_fallback=cfg['M'])

    summary = dict(experiment='E2_spatial', config=cfg, cases=cases,
                   stability_scan=scan, floor_check=floor_check)
    common.save_json(summary, os.path.join(common.PROC, 'e2_spatial.json'))
    common.save_json(scan, os.path.join(common.PROC, 'e2_stability_scan.json'))
    common.append_manifest('e2_spatial', entries)

    header = ['n', 'N', 'h', 'tau', 'tau_over_h', 'manifold', 'ratio',
              'order', 'hausdorff', 'order_H', 'L2', 'order_L2', 'H1',
              'order_H1', 'status', 'flags', 'area_rel_max', 'newton_mean',
              'newton_max', 'wall_s']
    rows = []
    for c in cases:
        prev_m = None
        for r in c['rows']:
            ratio = '' if prev_m is None or not np.isfinite(r['manifold']) \
                else f"{prev_m / r['manifold']:.4f}"
            rows.append([
                c['n'], r['N'], f"{r['h']:.6e}", f"{r['tau']:.6e}",
                f"{r['tau_over_h']:.3e}",
                '' if not np.isfinite(r['manifold']) else f"{r['manifold']:.6e}",
                ratio,
                '' if r.get('order_manifold') is None else f"{r['order_manifold']:.4f}",
                '' if not np.isfinite(r['hausdorff']) else f"{r['hausdorff']:.6e}",
                '' if r.get('order_hausdorff') is None else f"{r['order_hausdorff']:.4f}",
                '' if not np.isfinite(r['L2']) else f"{r['L2']:.6e}",
                '' if r.get('order_L2') is None else f"{r['order_L2']:.4f}",
                '' if not np.isfinite(r['H1']) else f"{r['H1']:.6e}",
                '' if r.get('order_H1') is None else f"{r['order_H1']:.4f}",
                r.get('status', 'fail'), ';'.join(r.get('failure_flags', [])),
                f"{r.get('area_rel_max', float('nan')):.3e}",
                f"{r.get('newton_mean', float('nan')):.2f}",
                r.get('newton_max', ''),
                f"{r.get('wall_s', float('nan')):.3f}"])
            if np.isfinite(r['manifold']):
                prev_m = r['manifold']
    common.csv_table(os.path.join(common.PROC, 'e2_spatial.csv'), header, rows)
    print("\n[E2] floor check:", json.dumps(floor_check, indent=2))
    print("[E2] done -> results/processed/e2_spatial.json")
    return 0


if __name__ == '__main__':
    sys.exit(main(quick='--quick' in sys.argv))
