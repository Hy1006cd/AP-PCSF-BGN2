# -*- coding: utf-8 -*-
"""E8: regression and unit tests.

Runs all tests/test_*.py (12 files), writes results/logs/tests.txt, and
extracts the observed values used in Table C.1.  The n=1 SP-vs-L
regression is run on the ellipse (N=2048, T=0.25, M=20/40/80); both the
manifold distance and the relative area difference are reported.  The
latter is the ~1e-7 quantity explained by the time-average O(tau^2) and
the spatial-pairing O(h^2) difference (P1-1).
"""
import io
import os
import re
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import geometry as geo
import metrics


def run_tests():
    tests_dir = os.path.join(common.CODE, 'tests')
    names = sorted(f for f in os.listdir(tests_dir)
                   if f.startswith('test_') and f.endswith('.py'))
    lines = []
    results = []
    outputs = {}
    for fn in names:
        path = os.path.join(tests_dir, fn)
        proc = subprocess.run([sys.executable, '-I', path],
                              capture_output=True, text=True,
                              errors='replace')
        out = (proc.stdout or '') + (proc.stderr or '')
        outputs[fn] = out
        ok = (proc.returncode == 0) and ('RESULT: PASS' in out)
        results.append(dict(test=fn, exit=proc.returncode, pass_=bool(ok)))
        lines.append(f"===== {fn} (exit {proc.returncode}, "
                     f"{'PASS' if ok else 'FAIL'}) =====")
        lines.append(out.rstrip())
        lines.append('')
        print(f"[E8] {fn}: {'PASS' if ok else 'FAIL'}")
    with io.open(os.path.join(common.LOG, 'tests.txt'), 'w',
                 encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines))
    return results, outputs


def _max(pat, text):
    vals = [float(x) for x in re.findall(pat, text)]
    return max(vals) if vals else float('nan')


def parse_observations(outputs):
    """Extract the Table C.1 observed values from the test outputs."""
    t = outputs.get('test_area_identity.py', '')
    area = max(_max(r'max nodal area-identity error\s*:\s*([0-9.eE+-]+)', t),
               _max(r'max edgewise area-identity err:\s*([0-9.eE+-]+)', t),
               _max(r'max \|sum_i N_i\|\s*:\s*([0-9.eE+-]+)', t),
               _max(r'max mean-annihilation residual\s*:\s*([0-9.eE+-]+)', t))
    return dict(
        area_identity=area,
        energy_identity=_max(r'diff=([0-9.eE+-]+)',
                             outputs.get('test_energy_identity.py', '')),
        jacobian=_max(r'rel_jac=([0-9.eE+-]+)',
                      outputs.get('test_jacobian.py', '')),
        multiplier=_max(r'residual=([0-9.eE+-]+)',
                        outputs.get('test_mean_annihilation.py', '')),
        n1_jst=_max(r'dX=([0-9.eE+-]+)',
                    outputs.get('test_n1_regression.py', '')),
        startup=_max(r'SP=([0-9.eE+-]+)',
                     outputs.get('test_startup_area.py', '')),
        regularization=_max(r'area_err=([0-9.eE+-]+)',
                            outputs.get('test_regularization_area.py', '')),
    )


def main():
    common.ensure_dirs()
    tests, outputs = run_tests()
    obs = parse_observations(outputs)
    N = 2048
    T = 0.25
    Ms = [20, 40, 80]
    n = 1
    entries = []
    rows = []
    X0, _ = common.init_curve('ellipse', N)
    A0 = geo.signed_area(X0)
    for M in Ms:
        sp, man_sp = common.run_case(
            f"e8_sp_n1_N{N}_M{M}", 'ellipse', N, T, M, n, scheme='sp',
            regularization=False, area_projection=False,
            newton_tol=1e-12, strict=False)
        lo, man_l = common.run_case(
            f"e8_l_n1_N{N}_M{M}", 'ellipse', N, T, M, n, scheme='l',
            regularization=False, strict=False)
        entries.extend([man_sp, man_l])
        d = metrics.manifold_distance(sp['X'], lo['X'])
        da = abs(geo.signed_area(sp['X']) - geo.signed_area(lo['X'])) / A0
        rows.append(dict(name=f"E8_ellipse_n1_N{N}_M{M}", M=M, tau=T / M,
                         sp_l_distance=float(d), area_diff=float(da),
                         sp_area=man_sp['area_rel_max'],
                         l_area=man_l['area_rel_max'],
                         sp_wall=man_sp['wall_s'],
                         l_wall=man_l['wall_s']))
    orders = metrics.convergence_order([r['sp_l_distance'] for r in rows])
    area_orders = metrics.convergence_order([r['area_diff'] for r in rows])
    for i, r in enumerate(rows):
        r['order'] = None if i == 0 else orders[i - 1]
        r['area_order'] = None if i == 0 else area_orders[i - 1]
    summary = dict(experiment='E8_regression', tests=tests,
                   observations=obs, N=N, T=T, Ms=Ms, rows=rows,
                   orders=orders, area_orders=area_orders)
    common.save_json(summary, os.path.join(common.PROC, 'e8_regression.json'))
    common.append_manifest('e8_regression', entries)
    common.csv_table(
        os.path.join(common.PROC, 'e8_regression.csv'),
        ['M', 'tau', 'sp_l_distance', 'order', 'area_diff', 'area_order',
         'sp_area', 'l_area', 'sp_wall', 'l_wall'],
        [[r['M'], f"{r['tau']:.6e}", f"{r['sp_l_distance']:.3e}",
          '' if r['order'] is None else f"{r['order']:.3f}",
          f"{r['area_diff']:.3e}",
          '' if r['area_order'] is None else f"{r['area_order']:.3f}",
          f"{r['sp_area']:.3e}", f"{r['l_area']:.3e}",
          f"{r['sp_wall']:.3f}", f"{r['l_wall']:.3f}"] for r in rows])
    all_tests = all(t['pass_'] for t in tests)
    print(f"[E8] tests: {sum(t['pass_'] for t in tests)}/{len(tests)} pass; "
          f"SP-L orders: " + " ".join(f"{o:.2f}" for o in orders))
    print("[E8] observed: " + ", ".join(f"{k}={v:.3e}"
                                        for k, v in obs.items()))
    print("[E8] done -> results/processed/e8_regression.json")
    return 0 if all_tests else 1


if __name__ == '__main__':
    sys.exit(main())
