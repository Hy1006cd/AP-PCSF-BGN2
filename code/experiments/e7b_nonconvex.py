# -*- coding: utf-8 -*-
"""E7b: nonconvex flower, plain power vs. sign-preserving variant.

Main matrix (reg-off, to isolate model and format effects):
  flower r = 2 + 0.5 cos(8 theta), n = 2,3,4, N = 512, M = 80, T = 0.2
  schemes APB (sp) and BGN1-AGA (be); variants plain (kappa^n) and
  g (kappa|kappa|^{n-1}).  For odd n the two variants coincide exactly.

Remedy block:
  APB with the D1-rev1 safety net (Psi_max = 2.0) and the sign-preserving
  variant, n = 2,3,4.

Also reported:
  * initial tip curvature kappa_min and tip normal velocity
    V_tip = -g(kappa_min) + <g> (discrete N=512 and a fine-grid estimate);
  * a numerical check of the staggered energy identity (5.4) on the
    ellipse and on the flower (three-step manual loop reusing
    solver._one_step).  This is a verification, not an E8 test.
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common
import geometry as geo
import shapes
import solver

CONFIG = dict(
    shape='flower', N=512, T=0.2, M=80, ns=[2, 3, 4],
    schemes=['sp', 'be'], variants=['plain', 'g'],
    newton_tol=1e-10, newton_maxit=50,
    snapshots=(0.0, 0.01, 0.02, 0.05, 0.1, 0.2),
    fine_N=32768,
    remedy=dict(scheme='sp', regularization=True, mesh_threshold=2.0,
                variants=['g'], ns=[2, 3, 4]),
    bounded_psi=20.0, area_tol=1e-8,
)
NAME = {'sp': 'APB', 'be': 'BGN1AGA'}


def _nan():
    return float('nan')


def _tip_data(N):
    """Initial kappa_min and V_tip for both variants on the flower."""
    X = shapes.flower(N, 2.0, 0.5, 8)
    k = geo.initial_curvature(X)
    _, le, _, M = geo.geometry(X)
    L = float(np.sum(M))
    itip = int(np.argmin(k))
    out = dict(N=N, kappa_min=float(k[itip]),
               kappa_max=float(np.max(k)),
               x_tip=float(X[itip, 0]), y_tip=float(X[itip, 1]))
    for n in CONFIG['ns']:
        gp = k ** n
        gs = k * np.abs(k) ** (n - 1)
        for tag, g in (('plain', gp), ('g', gs)):
            mean = float(np.dot(M, g) / L)
            out[f'Vtip_{tag}_n{n}'] = float(-g[itip] + mean)
            out[f'g_tip_{tag}_n{n}'] = float(g[itip])
    return out


def _first(diag, key, pred):
    for i, d in enumerate(diag):
        if i == 0:
            continue
        v = d.get(key)
        if v is not None and pred(v):
            return int(i)
    return None


def _run(name, n, variant, scheme, regularization=False, threshold=2.0):
    rec = dict(
        name=name, shape=CONFIG['shape'], scheme=scheme, n=n,
        N=CONFIG['N'], M=CONFIG['M'], tau=CONFIG['T'] / CONFIG['M'],
        T=CONFIG['T'], variant=variant,
        regularization=bool(regularization),
        mesh_threshold=float(threshold) if regularization else None,
        status='fail', failure_class='', failure_mode='',
        failure_onset='', failure_flags=[], reason='', error='',
        block='matrix', failed_phase='', failed_step=None,
        first_fail_step=None, first_mesh_step=None, first_self_step=None,
        psi_initial=_nan(), psi_final=_nan(),
        psi_max=_nan(), area_rel_max=_nan(), newton_fail=0,
        newton_residual_max=_nan(), kmin_final=_nan(), reg_calls=0,
        wall_s=_nan(), snapped=False)
    try:
        out, man = common.run_case(
            name, CONFIG['shape'], CONFIG['N'], CONFIG['T'], CONFIG['M'], n,
            scheme=scheme, regularization=regularization,
            mesh_threshold=threshold, sign_preserving=(variant == 'g'),
            snapshots=CONFIG['snapshots'], save=True, quiet=True,
            newton_tol=CONFIG['newton_tol'],
            newton_maxit=CONFIG['newton_maxit'],
            strict=False, homotopy=(scheme == 'be' and n > 1),
            catch_errors=True)
    except Exception as exc:                       # noqa: BLE001
        rec['error'] = f"{type(exc).__name__}: {exc}"[:300]
        rec['reason'] = rec['error']
        rec['failure_flags'] = ['F_LINALG']
        rec['failure_mode'] = 'lin_singular'
        rec['failure_onset'] = 'lin_singular'
        return None, None, rec

    diag = out['diag']
    psi = np.array([d['mesh_ratio'] for d in diag], dtype=float)
    rec.update(
        psi_initial=float(psi[0]),
        psi_final=float(psi[-1]),
        psi_max=float(np.nanmax(psi)),
        area_rel_max=float(man.get('area_rel_max', _nan())),
        newton_fail=int(man.get('newton_fail', 0)),
        newton_residual_max=float(man.get('newton_residual_max', _nan())),
        kmin_final=float(np.nanmin(out['k'])),
        reg_calls=int(out.get('reg_calls', 0)),
        wall_s=float(man.get('wall_s', _nan())),
        error=str(out.get('error', '') or ''),
        failed_phase=str(out.get('failed_phase', '') or ''),
        failed_step=out.get('failed_step'),
        snapped=bool(len(out.get('snaps', [])) > 0))
    rec['first_fail_step'] = _first(diag, 'newton_converged',
                                    lambda v: not bool(v))
    rec['first_mesh_step'] = _first(diag, 'mesh_ratio',
                                    lambda v: float(v) > 10.0)
    rec['first_self_step'] = _first(diag, 'self_intersection',
                                    lambda v: bool(v))
    events = [(s, m) for s, m in
              ((rec['first_mesh_step'], 'mesh_blowup'),
               (rec['first_fail_step'], 'newton_divergence'),
               (rec['first_self_step'], 'self_intersection'))
              if s is not None]
    rec['failure_onset'] = min(events)[1] if events else ''
    flags = common.failure_flags(man)
    if rec['error']:
        flags.append('F_LINALG')
    rec['failure_flags'] = sorted(set(flags))

    bounded = (np.isfinite(rec['psi_max'])
               and rec['psi_max'] <= CONFIG['bounded_psi']
               and np.isfinite(rec['area_rel_max'])
               and rec['area_rel_max'] <= CONFIG['area_tol'])
    if not rec['error'] and bounded and rec['newton_fail'] == 0:
        rec['status'] = 'ok'
    else:
        rec['status'] = 'expected_fail'

    # Fatal mode: exception > Newton blow-up > mesh blow-up > area loss.
    if rec['error']:
        mode = 'lin_singular'
    elif rec['newton_fail'] > 0 and (not bounded):
        mode = 'newton_divergence'
    elif not bounded and np.isfinite(rec['psi_max']) \
            and rec['psi_max'] > CONFIG['bounded_psi']:
        mode = 'mesh_blowup'
    elif not bounded:
        mode = 'area_loss'
    else:
        mode = ''
    rec['failure_mode'] = mode

    if scheme == 'be' and variant == 'plain' and n % 2 == 0:
        cls = 'model'
    elif scheme == 'sp' and variant == 'plain' and n % 2 == 0:
        cls = 'model+format'
    elif scheme == 'sp':
        cls = 'format'
    else:
        cls = 'model'
    rec['failure_class'] = cls if rec['status'] != 'ok' else ''

    if rec['status'] != 'ok':
        bits = [f"mode={rec['failure_mode'] or 'unclassified'}"]
        if rec['error']:
            bits.append(rec['error'])
        bits.append(f"first_newton_fail={rec['first_fail_step']}")
        bits.append(f"first_mesh>10={rec['first_mesh_step']}")
        bits.append(f"Psi_max={rec['psi_max']:.3g}")
        bits.append(f"area_rel={rec['area_rel_max']:.3g}")
        rec['reason'] = '; '.join(bits)
    if man is not None:
        man['status'] = rec['status']
        man['failure_flags'] = rec['failure_flags']
        man['failure_class'] = rec['failure_class']
        man['failure_mode'] = rec['failure_mode']
        man['variant'] = variant
        if rec['error']:
            man['error'] = rec['error']
            man['failed_phase'] = rec['failed_phase']
            man['failed_step'] = rec['failed_step']
    return out, man, rec


def _layers(shape, N, n, M, sign_preserving, scheme='sp'):
    """Manual three-step loop reusing solver._one_step (for the identity)."""
    X0, k0 = common.init_curve(shape, N)
    tau = CONFIG['T'] / M
    tol = 1e-12
    maxit = 20
    X1, k1, i1 = solver._one_step('be', X0, X0, k0, k0, tau, n, True,
                                  sign_preserving, tol, maxit)
    X2, k2, i2 = solver._one_step(scheme, X1, X0, k0, k1, tau, n, False,
                                  sign_preserving, tol, maxit)
    X3, k3, i3 = solver._one_step(scheme, X2, X1, k1, k2, tau, n, False,
                                  sign_preserving, tol, maxit)
    return (X0, k0), (X1, k1), (X2, k2), (X3, k3), dict(i1=i1, i2=i2, i3=i3)


def _energy_identity(shape, N, n, M, sign_preserving):
    tau = CONFIG['T'] / M
    try:
        (X0, k0), (X1, k1), (X2, k2), (X3, k3), info = _layers(
            shape, N, n, M, sign_preserving)
    except Exception as exc:                       # noqa: BLE001
        return dict(case=f"{shape}_n{n}", N=N, M=M, status='error',
                    error=f"{type(exc).__name__}: {exc}"[:200])
    _, le2, _, M2 = geo.geometry(X2)
    L2 = float(np.sum(M2))
    kbar = 0.5 * (k3 + k1)                     # bar(kappa)^2
    Lam = kbar ** n if not sign_preserving else kbar * np.abs(kbar) ** (n - 1)
    mean_k = float(np.dot(M2, kbar) / L2)
    mean_g = float(np.dot(M2, Lam) / L2)
    mean_gk = float(np.dot(M2, Lam * kbar) / L2)
    rhs = L2 * (mean_k * mean_g - mean_gk)
    h1 = np.roll(X1, -1, axis=0) - X1
    h2 = np.roll(X2, -1, axis=0) - X2
    h3 = np.roll(X3, -1, axis=0) - X3
    l2 = np.linalg.norm(h2, axis=1)
    E3 = float(np.sum(np.sum(h3 * h3, axis=1) / l2))
    E1 = float(np.sum(np.sum(h1 * h1, axis=1) / l2))
    lhs = (E3 - E1) / (4.0 * tau)
    res = lhs - rhs
    scale = max(abs(lhs), abs(rhs), 1e-30)
    finite = bool(np.all(np.isfinite([E3, E1, lhs, rhs])))
    conv = [bool(info[k].get('converged')) for k in ('i1', 'i2', 'i3')]
    if not finite:
        st = 'nonfinite'
    elif not all(conv):
        st = 'not_converged'
    else:
        st = 'ok'
    return dict(case=f"{shape}_n{n}", N=N, M=M, status=st,
                E3=E3, E1=E1, lhs=float(lhs), rhs=float(rhs),
                residual=float(res), rel_residual=float(abs(res) / scale),
                mean_kappa=mean_k, mean_g=mean_g,
                newton_iters=[info['i1'].get('iters'),
                              info['i2'].get('iters'),
                              info['i3'].get('iters')],
                converged=conv)


def main():
    common.ensure_dirs()
    t0 = time.perf_counter()
    entries, rows = [], []

    tip512 = _tip_data(CONFIG['N'])
    tipfine = _tip_data(CONFIG['fine_N'])

    print("[E7b] main matrix (reg-off)")
    for n in CONFIG['ns']:
        for variant in CONFIG['variants']:
            for scheme in CONFIG['schemes']:
                tag = NAME[scheme]
                name = f"E7b_{tag}_n{n}_{variant}"
                out, man, rec = _run(name, n, variant, scheme)
                rows.append(rec)
                if man is not None:
                    entries.append(man)
                print(f"  {name:28s} {rec['status']:14s} "
                      f"{rec['failure_mode']:18s} Psi={rec['psi_max']:.3g}")

    print("[E7b] remedy block (APB + D1 safety net 2.0, g)")
    rem = []
    for n in CONFIG['remedy']['ns']:
        name = f"E7b_APB_n{n}_g_reg20"
        out, man, rec = _run(name, n, 'g', CONFIG['remedy']['scheme'],
                             regularization=True,
                             threshold=CONFIG['remedy']['mesh_threshold'])
        rec['block'] = 'remedy'
        rows.append(rec)
        rem.append(rec)
        if man is not None:
            entries.append(man)
        print(f"  {name:28s} {rec['status']:14s} calls={rec['reg_calls']} "
              f"Psi={rec['psi_max']:.3f}")

    # Internal consistency: for odd n, plain and g are the same power.
    # (a) the two formulas differ by a few ulp; (b) final states coincide
    # at round-off for a stable run, while an unstable run amplifies the
    # ulp difference -- both are reported, not hidden.
    from schemes.assemble import power_weight
    odd_check = []
    X0 = shapes.flower(CONFIG['N'], 2.0, 0.5, 8)
    k0 = geo.initial_curvature(X0)
    for n in CONFIG['ns']:
        Lp, wp = power_weight(k0, n, False)
        Lg, wg = power_weight(k0, n, True)
        odd_check.append(dict(kind='power_weight', n=n,
                              max_abs_dLam=float(np.max(np.abs(Lp - Lg))),
                              max_abs_dw=float(np.max(np.abs(wp - wg)))))
    for n in CONFIG['ns']:
        if n % 2 == 0:
            continue
        for scheme in CONFIG['schemes']:
            tag = NAME[scheme]
            a = next((r for r in rows
                      if r['name'] == f"E7b_{tag}_n{n}_plain"), None)
            b = next((r for r in rows
                      if r['name'] == f"E7b_{tag}_n{n}_g"), None)
            ra = os.path.join(common.RAW, a['name'] + '.npz') if a else None
            rb = os.path.join(common.RAW, b['name'] + '.npz') if b else None
            d = None
            if ra and rb and os.path.exists(ra) and os.path.exists(rb):
                A, B = np.load(ra), np.load(rb)
                d = float(np.max(np.abs(A['X'] - B['X'])))
            odd_check.append(dict(kind='final_state', n=n, scheme=tag,
                                  max_abs_dX=d,
                                  status_a=a['status'] if a else None,
                                  status_b=b['status'] if b else None))

    print("[E7b] energy identity check")
    ident = []
    for shape, N, n, M, sp in (('ellipse', 256, 2, 3, False),
                               ('flower', 256, 2, 3, False),
                               ('flower', 256, 2, 3, True)):
        r = _energy_identity(shape, N, n, M, sp)
        r['variant'] = 'g' if sp else 'plain'
        ident.append(r)
        if r.get('status') == 'ok':
            print(f"  {r['case']:12s} {r['variant']:5s} "
                  f"rel_res={r['rel_residual']:.3e} rhs={r['rhs']:+.3e}")
        else:
            print(f"  {r['case']:12s} {r['variant']:5s} {r['status']} "
                  f"rel_res={r.get('rel_residual', float('nan')):.3e} "
                  f"rhs={r.get('rhs', float('nan')):+.3e} "
                  f"{r.get('error', '')[:40]}")

    summary = dict(
        experiment='E7b_nonconvex', config=CONFIG,
        code_version=common.code_version(),
        date=time.strftime('%Y-%m-%d %H:%M:%S'),
        tip=dict(discrete=tip512, fine=tipfine),
        runs=rows, remedy_names=[r['name'] for r in rem],
        odd_n_check=odd_check,
        energy_identity=ident,
        wall_s=round(time.perf_counter() - t0, 2))
    common.append_manifest('e7b_nonconvex', entries)
    common.save_json(summary, os.path.join(common.PROC, 'e7b_nonconvex.json'))

    hdr = ['name', 'block', 'scheme', 'n', 'variant', 'regularization',
           'threshold', 'status', 'failure_class', 'failure_mode',
           'failure_onset', 'failure_flags', 'first_fail_step',
           'first_mesh_step', 'first_self_step', 'Psi_initial', 'Psi_final',
           'Psi_max', 'area_rel_max', 'newton_fail', 'kmin_final',
           'reg_calls', 'wall_s', 'reason']
    def _f(x, fmt):
        return '' if x is None or (isinstance(x, float) and not np.isfinite(x)) \
            else fmt.format(x)
    common.csv_table(
        os.path.join(common.PROC, 'e7b_nonconvex.csv'), hdr,
        [[r['name'], r['block'], NAME.get(r['scheme'], r['scheme']), r['n'],
          r['variant'], r['regularization'],
          '' if r['mesh_threshold'] is None else f"{r['mesh_threshold']:g}",
          r['status'], r['failure_class'], r['failure_mode'],
          r['failure_onset'], ';'.join(r['failure_flags']),
          r['first_fail_step'], r['first_mesh_step'], r['first_self_step'],
          _f(r['psi_initial'], '{:.4f}'), _f(r['psi_final'], '{:.4g}'),
          _f(r['psi_max'], '{:.4g}'), _f(r['area_rel_max'], '{:.3e}'),
          r['newton_fail'], _f(r['kmin_final'], '{:.4g}'), r['reg_calls'],
          _f(r['wall_s'], '{:.3f}'), r['reason']] for r in rows])

    thdr = ['n', 'kappa_min', 'Vtip_plain', 'Vtip_g', 'source']
    trows = []
    for n in CONFIG['ns']:
        trows.append([n, f"{tip512['kappa_min']:.4f}",
                      f"{tip512[f'Vtip_plain_n{n}']:.4e}",
                      f"{tip512[f'Vtip_g_n{n}']:.4e}", f"N={CONFIG['N']}"])
    for n in CONFIG['ns']:
        trows.append([n, f"{tipfine['kappa_min']:.4f}",
                      f"{tipfine[f'Vtip_plain_n{n}']:.4e}",
                      f"{tipfine[f'Vtip_g_n{n}']:.4e}",
                      f"N={CONFIG['fine_N']}"])
    common.csv_table(os.path.join(common.PROC, 'e7b_tip.csv'), thdr, trows)
    common.save_json(ident, os.path.join(common.PROC, 'energy_identity.json'))

    print(f"[E7b] done in {summary['wall_s']} s -> "
          f"results/processed/e7b_nonconvex.json")
    return 0


if __name__ == '__main__':
    sys.exit(main())
