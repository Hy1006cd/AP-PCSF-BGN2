# -*- coding: utf-8 -*-
"""E7: mesh quality and the effect of the BGN1-AGA safety net.

Main case: ellipse, APB-BGN2, n=2, N=512, M=80, T=0.2, with and without
regularization.  D1-rev1 (2026-11-07) sets the E7 threshold to
Psi_max = 2.0, i.e. the initial mesh ratio; the frozen value 1.5 is kept as
a control.  A T=2 stress run shows where the safety net matters.

Order test: N=2048 (the N=512 manifold-distance floor is about 1e-4),
M=20,40,80,160, same-N reference M=1280 and R2c M=640; reg off,
reg on (2.0) and the control (1.5).
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import metrics

CONFIG = dict(
    N=512, T=0.2, M=80, n=2, scheme='sp', shape='ellipse',
    mesh_threshold=2.0,
    threshold_scan=[1.5, 1.7, 1.9, 1.99, 2.0, 2.2],
    stress=dict(T=2.0, M=200),
    order=dict(N=2048, T=0.2, Ms=[20, 40, 80, 160], M_ref=1280,
               M_r2=640, threshold=2.0, control_threshold=1.5),
    newton_tol=1e-12, newton_maxit=20,
)


def _nan():
    return float('nan')


def _run(name, N, T, M, n=2, reg=False, thr=2.0, extra=None):
    rec = dict(name=name, N=N, M=M, T=T, tau=T / M, n=n,
               regularization=bool(reg), mesh_threshold=float(thr),
               mesh_ratio_initial=_nan(), mesh_ratio_final=_nan(),
               mesh_ratio_max=_nan(), reg_calls=0, area_rel_max=_nan(),
               newton_fail=0, newton_residual_max=_nan(), wall_s=_nan(),
               status='fail', reason='')
    try:
        out, man = common.run_case(
            name, CONFIG['shape'], N, T, M, n, scheme=CONFIG['scheme'],
            regularization=reg, mesh_threshold=thr,
            newton_tol=CONFIG['newton_tol'],
            newton_maxit=CONFIG['newton_maxit'], strict=False, extra=extra)
    except Exception as exc:                       # noqa: BLE001
        rec['reason'] = f"{type(exc).__name__}: {exc}"[:300]
        return None, None, rec
    mr = np.array([d['mesh_ratio'] for d in out['diag']], dtype=float)
    rec.update(
        mesh_ratio_initial=float(mr[0]),
        mesh_ratio_final=float(mr[-1]),
        mesh_ratio_max=float(np.nanmax(mr)),
        reg_calls=int(out.get('reg_calls', 0)),
        area_rel_max=float(man.get('area_rel_max', _nan())),
        newton_fail=int(man.get('newton_fail', 0)),
        newton_residual_max=float(man.get('newton_residual_max', _nan())),
        wall_s=float(man.get('wall_s', _nan())),
        status='ok' if np.isfinite(mr[-1]) and mr[-1] <= 20.0 else 'fail',
        failure_flags=common.failure_flags(man),
    )
    return out, man, rec


def run_main(entries):
    rows = {}
    for tag, T, M in (('main', CONFIG['T'], CONFIG['M']),
                      ('stress', CONFIG['stress']['T'],
                       CONFIG['stress']['M'])):
        cases = [('off', False, 0.0),
                 ('on20', True, CONFIG['mesh_threshold']),
                 ('on15', True, 1.5)]
        for label, reg, thr in cases:
            name = (f"e7_{tag}_ellipse_n2_N{CONFIG['N']}_M{M}_APB_"
                    f"{label}" + (f"_thr{thr:g}" if reg else ''))
            out, man, rec = _run(name, CONFIG['N'], T, M,
                                 reg=reg, thr=thr)
            rows[f"{tag}_{label}"] = rec
            if man is not None:
                entries.append(man)
            print(f"[E7] {tag:6s} {label:5s}: {rec['status']:4s} "
                  f"Psi={rec['mesh_ratio_final']:.3f} "
                  f"calls={rec['reg_calls']}")
    return rows


def run_scan(entries):
    rows = []
    for thr in CONFIG['threshold_scan']:
        for tag, T, M in (('main', CONFIG['T'], CONFIG['M']),
                          ('stress', CONFIG['stress']['T'],
                           CONFIG['stress']['M'])):
            name = f"e7_scan_{tag}_thr{thr:g}_N{CONFIG['N']}_M{M}"
            out, man, rec = _run(name, CONFIG['N'], T, M, reg=True, thr=thr)
            rec['case'] = tag
            rows.append(rec)
            if man is not None:
                entries.append(man)
    return rows


def _order_series(entries, label, reg, thr):
    cfg = CONFIG['order']
    N = cfg['N']
    T = cfg['T']
    out_r1, man_r1, _ = _run(
        f"e7_order_{label}_refM{cfg['M_ref']}_N{N}", N, T, cfg['M_ref'],
        reg=reg, thr=thr)
    out_r2, man_r2, _ = _run(
        f"e7_order_{label}_refM{cfg['M_r2']}_N{N}", N, T, cfg['M_r2'],
        reg=reg, thr=thr)
    if man_r1 is not None:
        entries.append(man_r1)
    if man_r2 is not None:
        entries.append(man_r2)
    if out_r1 is None or out_r2 is None:
        return []
    e_floor = metrics.manifold_distance(out_r2['X'], out_r1['X'])
    e_ref = e_floor / 3.0
    rows = []
    for M in cfg['Ms']:
        name = f"e7_order_{label}_M{M}_N{N}"
        out, man, rec = _run(name, N, T, M, reg=reg, thr=thr)
        if man is not None:
            entries.append(man)
        if out is None:
            continue
        e = metrics.manifold_distance(out['X'], out_r1['X'])
        floor = bool(e < 3.0 * e_floor)
        rows.append(dict(name=name, shape=CONFIG['shape'],
                         scheme=CONFIG['scheme'], n=CONFIG['n'],
                         N=N, M=M, T=T, tau=T / M, variant='plain',
                         status='ok', failure_flags=[],
                         label=label, threshold=float(thr),
                         regularization=bool(reg),
                         dM=float(e), e_ref=float(e_ref),
                         e_floor=float(e_floor), floor=floor,
                         reg_calls=rec['reg_calls']))
    return rows


def _orders(rows):
    rows = sorted(rows, key=lambda r: r['M'])
    for i in range(len(rows) - 1):
        a, b = rows[i], rows[i + 1]
        if a['dM'] > 0 and b['dM'] > 0:
            b['order'] = float(np.log(a['dM'] / b['dM'])
                               / np.log(b['M'] / a['M']))
        else:
            b['order'] = _nan()
    if rows:
        rows[0]['order'] = _nan()
    good = [r for r in rows if not r['floor']]
    if len(good) >= 2:
        slope = float(np.polyfit(np.log([r['M'] for r in good]),
                                 np.log([r['dM'] for r in good]), 1)[0])
    else:
        slope = _nan()
    for r in rows:
        r['fit_slope'] = slope
    return rows


def run_order(entries):
    cfg = CONFIG['order']
    series = []
    series += _order_series(entries, 'off', False, cfg['threshold'])
    series += _order_series(entries, 'on20', True, cfg['threshold'])
    series += _order_series(entries, 'on15', True,
                            cfg['control_threshold'])
    by_label = {}
    for r in series:
        by_label.setdefault(r['label'], []).append(r)
    out = []
    for label in ('off', 'on20', 'on15'):
        rr = _orders(by_label.get(label, []))
        out += rr
        print(f"[E7 order] {label}: "
              + " ".join(f"M{r['M']}={r['dM']:.2e}" for r in rr)
              + f" fit={rr[0]['fit_slope']:.2f}" if rr else "[E7 order] none")
    return out


def main():
    common.ensure_dirs()
    entries = []
    main_rows = run_main(entries)
    scan_rows = run_scan(entries)
    order_rows = run_order(entries)
    summary = dict(experiment='E7_mesh', config=CONFIG,
                   main=main_rows, scan=scan_rows, order=order_rows)
    common.append_manifest('e7_mesh', entries)
    common.save_json(summary, os.path.join(common.PROC, 'e7_mesh.json'))

    hdr = ['case', 'N', 'M', 'tau', 'regularization', 'mesh_threshold',
           'Psi_initial', 'Psi_final', 'Psi_max', 'reg_calls',
           'area_rel_max', 'newton_fail', 'status']
    rows = []
    for k, r in main_rows.items():
        rows.append([k, r['N'], r['M'], f"{r['tau']:.3e}",
                     r['regularization'], f"{r['mesh_threshold']:g}",
                     f"{r['mesh_ratio_initial']:.4f}",
                     f"{r['mesh_ratio_final']:.4f}",
                     f"{r['mesh_ratio_max']:.4f}", r['reg_calls'],
                     f"{r['area_rel_max']:.3e}", r['newton_fail'],
                     r['status']])
    for r in scan_rows:
        rows.append([f"scan_{r['case']}_thr{r['mesh_threshold']:g}", r['N'],
                     r['M'], f"{r['tau']:.3e}", r['regularization'],
                     f"{r['mesh_threshold']:g}",
                     f"{r['mesh_ratio_initial']:.4f}",
                     f"{r['mesh_ratio_final']:.4f}",
                     f"{r['mesh_ratio_max']:.4f}", r['reg_calls'],
                     f"{r['area_rel_max']:.3e}", r['newton_fail'],
                     r['status']])
    common.csv_table(os.path.join(common.PROC, 'e7_mesh.csv'), hdr, rows)

    ohdr = ['label', 'threshold', 'N', 'M', 'tau', 'dM', 'order',
            'floor', 'reg_calls', 'fit_slope']
    common.csv_table(
        os.path.join(common.PROC, 'e7_order.csv'), ohdr,
        [[r['label'], f"{r['threshold']:g}", r['N'], r['M'],
          f"{r['tau']:.3e}", f"{r['dM']:.6e}",
          f"{r['order']:.3f}" if np.isfinite(r['order']) else '',
          r['floor'], r['reg_calls'],
          f"{r['fit_slope']:.3f}" if np.isfinite(r['fit_slope']) else '']
         for r in order_rows])

    shdr = ['case', 'threshold', 'Psi_initial', 'Psi_final', 'Psi_max',
            'reg_calls']
    common.csv_table(
        os.path.join(common.PROC, 'e7_threshold_scan.csv'), shdr,
        [[r['case'], f"{r['mesh_threshold']:g}",
          f"{r['mesh_ratio_initial']:.4f}",
          f"{r['mesh_ratio_final']:.4f}",
          f"{r['mesh_ratio_max']:.4f}", r['reg_calls']] for r in scan_rows])
    print("[E7] done -> results/processed/e7_mesh.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
