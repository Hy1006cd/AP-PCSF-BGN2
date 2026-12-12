# -*- coding: utf-8 -*-
"""E6: cost and work-precision of APB, L and BGN1-AGA.

Ellipse, n=2, N=2048, M=80, T=0.2, same tolerance (1e-12) and startup.
The accuracy reference is the E1 R1 solution (APB, N=2048, M=1280); if the
archived final.npz is missing, one is generated.  cond(L) is reported for
N=128,256,512 (dense 2-norm of A0+u v^T).
"""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import metrics
from schemes.bgn2_l import assemble_l

CONFIG = dict(
    N=2048, M=80, T=0.2, n=2, schemes=['sp', 'l', 'be'],
    newton_tol=1e-12, maxit=20,
    cond_Ns=[128, 256, 512],
)
NAMES = {'sp': 'APB', 'l': 'L', 'be': 'BGN1-AGA'}


def _ref_path():
    paper = os.path.join(os.path.dirname(common.ROOT),
                         '保面积幂次曲率流的二阶保结构 BGN 格式写作')
    return os.path.join(paper, '素材', 'data', 'ref',
                        'E1_ellipse_n2_N2048_M1280_APB', 'final.npz')


def _load_ref(entries):
    p = _ref_path()
    if os.path.exists(p):
        d = np.load(p)
        print(f"[E6] reference loaded from {p}")
        return d['X']
    name = 'e6_ref_ellipse_n2_N2048_M1280_APB'
    out, man = common.run_case(
        name, 'ellipse', 2048, 0.2, 1280, 2, scheme='sp',
        regularization=False, newton_tol=1e-12, newton_maxit=20,
        strict=False, extra=dict(reference_of='E6', reference_level='R1'))
    entries.append(man)
    print(f"[E6] reference generated: {name}")
    return out['X']


def cond_L(N, n=2, tau=0.2 / 80):
    X0, k0 = common.init_curve('ellipse', N)
    A0, u, v, rhs, _ = assemble_l(X0, X0, k0, k0, tau, n, startup=False)
    J = A0.toarray() + np.outer(u, v)
    return float(np.linalg.cond(J))


def main():
    common.ensure_dirs()
    N, M, T, n = CONFIG['N'], CONFIG['M'], CONFIG['T'], CONFIG['n']
    entries = []
    refX = _load_ref(entries)
    rows = []
    outs = {}
    for scheme in CONFIG['schemes']:
        name = f"e6_ellipse_n{n}_N{N}_M{M}_{NAMES[scheme]}"
        out, man = common.run_case(
            name, 'ellipse', N, T, M, n, scheme=scheme,
            regularization=False, newton_tol=CONFIG['newton_tol'],
            newton_maxit=CONFIG['maxit'], strict=False)
        outs[scheme] = out
        entries.append(man)
        rows.append(dict(name=name, scheme=scheme, shape='ellipse', n=n,
                         N=N, T=T, M=M, wall_s=man['wall_s'],
                         newton_mean=man['newton_mean'],
                         newton_max=man['newton_max'],
                         newton_fail=man['newton_fail'],
                         lu_total=man['lu_total'],
                         area_rel_max=man['area_rel_max']))
    ref_apb = outs['sp']['X']
    for r in rows:
        X = outs[r['scheme']]['X']
        r['error_vs_APB'] = float(metrics.manifold_distance(X, ref_apb)) \
            if r['scheme'] != 'sp' else 0.0
        r['error_vs_ref'] = float(metrics.manifold_distance(X, refX))
        print(f"[E6] {r['scheme']}: wall={r['wall_s']:.2f}s "
              f"newton={r['newton_mean']:.1f}/{r['newton_max']} "
              f"LU={r['lu_total']} area={r['area_rel_max']:.2e} "
              f"err(ref)={r['error_vs_ref']:.3e}")

    conds = []
    for Nc in CONFIG['cond_Ns']:
        c = cond_L(Nc, n=n)
        conds.append(dict(N=Nc, cond=c))
        print(f"[E6] cond L N={Nc}: {c:.3e}")

    summary = dict(experiment='E6_newton', config=CONFIG, rows=rows,
                   cond=conds)
    common.save_json(summary, os.path.join(common.PROC, 'e6_newton.json'))
    common.append_manifest('e6_newton', entries)
    common.csv_table(
        os.path.join(common.PROC, 'e6_newton.csv'),
        ['name', 'scheme', 'shape', 'n', 'N', 'T', 'M', 'wall_s',
         'newton_mean', 'newton_max', 'newton_fail', 'lu_total',
         'area_rel_max', 'error_vs_APB', 'error_vs_ref'],
        [[r['name'], NAMES.get(r['scheme'], r['scheme']), r['shape'], r['n'],
          r['N'], r['T'], r['M'], f"{r['wall_s']:.3f}",
          f"{r['newton_mean']:.2f}", r['newton_max'], r['newton_fail'],
          r['lu_total'], f"{r['area_rel_max']:.3e}",
          f"{r['error_vs_APB']:.3e}", f"{r['error_vs_ref']:.3e}"]
         for r in rows])
    common.csv_table(os.path.join(common.PROC, 'e6_cond.csv'),
                     ['N', 'cond'], [[c['N'], f"{c['cond']:.6e}"]
                                     for c in conds])
    print("[E6] done -> results/processed/e6_newton.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
