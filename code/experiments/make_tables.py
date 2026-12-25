# -*- coding: utf-8 -*-
"""Generate Markdown/LaTeX tables from the experiment JSON summaries."""
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common

NAMES = {'sp': 'APB', 'l': 'L', 'naive': 'naive', 'be': 'BGN1-AGA'}


def load(name):
    p = os.path.join(common.PROC, name)
    if not os.path.exists(p):
        return None
    return json.load(io.open(p, encoding='utf-8'))


def md_table(header, rows):
    out = ['| ' + ' | '.join(header) + ' |',
           '|' + '|'.join(['---'] * len(header)) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(str(x) for x in r) + ' |')
    return '\n'.join(out)


def tex_table(path, caption, header, rows, label):
    lines = [r'\begin{table}[t]', r'\centering',
             r'\caption{' + caption + '}', r'\label{' + label + '}',
             r'\begin{tabular}{' + 'l' * 1 + 'r' * (len(header) - 1) + '}',
             r'\toprule', ' & '.join(header) + r' \\', r'\midrule']
    for r in rows:
        lines.append(' & '.join(str(x) for x in r) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    os.makedirs(os.path.dirname(path), exist_ok=True)
    io.open(path, 'w', encoding='utf-8', newline='\n').write(
        '\n'.join(lines) + '\n')


def fmt(x, nd=3):
    if x is None:
        return '--'
    if isinstance(x, float):
        if x != x:
            return '--'
        return f"{x:.{nd}f}" if abs(x) < 1e3 else f"{x:.3e}"
    return str(x)


def main():
    common.ensure_dirs()
    sections = []

    d = load('e1_temporal.json')
    if d:
        names = {'sp': 'APB', 'l': 'L', 'naive': 'naive'}
        rows = []
        for c in d['cases']:
            case_fail = c.get('status') != 'ok'
            for r in c['rows']:
                ok = r.get('status') == 'ok'
                flag = ''
                if not ok:
                    flag = ';'.join(r.get('failure_flags', [])) or 'fail'
                elif r.get('floor'):
                    flag = 'floor'
                if case_fail:
                    flag = (flag + ';series_fail') if flag else 'series_fail'
                rows.append([
                    names.get(c['scheme'], c['scheme']), c['n'], r['M'],
                    f"{r['tau']:.2e}",
                    '' if not np.isfinite(r.get('manifold', np.nan))
                    else f"{r['manifold']:.3e}",
                    '' if r.get('ratio') is None else f"{r['ratio']:.2f}",
                    '' if r.get('order') is None else f"{r['order']:.2f}",
                    '' if (not ok or not np.isfinite(r.get('hausdorff', np.nan)))
                    else f"{r['hausdorff']:.3e}",
                    '' if (not ok or r.get('order_h') is None)
                    else f"{r['order_h']:.2f}",
                    flag])
        hdr = ['scheme', 'n', 'M', 'tau', 'd_M', 'ratio', 'order',
               'd_H', 'order_H', 'flag']
        summary = []
        for c in d['cases']:
            fm = c['fit_manifold']
            summary.append([
                names.get(c['scheme'], c['scheme']), c['n'], c['status'],
                '--' if fm['fit_all'] is None else f"{fm['fit_all']:.2f}",
                '--' if fm['fit_M10'] is None else f"{fm['fit_M10']:.2f}",
                fm['n_points_all'], fm['n_points_M10'],
                '--' if c.get('e_ref_ratio') is None or c['status'] != 'ok'
                else f"{c['e_ref_ratio']:.3f}"])
        shdr = ['scheme', 'n', 'status', 'fit_all', 'fit_M10',
                'points_all', 'points_M10', 'e_ref/e_min']
        md = ['**Table 3.** E1: raw errors, adjacent ratios and fitted '
              'temporal order for APB-BGN2, L-BGN2 and naive BGN2 '
              '($n=1$–$4$; $n=1$ is the AP-CSF regression; $N=2048$, '
              '$M=5,10,20,40,80,160$, $T=0.2$). Floor-limited points and '
              'failed runs (L-BGN2 at $n=3,4$) are marked.',
              '', md_table(hdr, rows), '',
              '**Fit summary**', '', md_table(shdr, summary),
              '', '> floor: marked by the same-grid metric floor; '
              'fail: F_* flag; series_fail: the (scheme,n) series contains '
              'a failed run. M=5 is pre-asymptotic when the '
              'M=5->10 ratio is below 1.8.']
        sections.append('### E1 Temporal convergence\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table3.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e1_temporal.tex'),
                  'E1: temporal convergence (manifold distance).',
                  hdr, rows, 'tab:e1')

    d = load('e2_spatial.json')
    if d:
        rows = []
        for c in d['cases']:
            for r in c['rows']:
                rows.append([c['n'], r['N'], f"{r['h']:.3e}",
                             '' if not np.isfinite(r['manifold'])
                             else f"{r['manifold']:.3e}",
                             '' if r.get('order_manifold') is None
                             else f"{r['order_manifold']:.2f}",
                             '' if not np.isfinite(r['hausdorff'])
                             else f"{r['hausdorff']:.3e}",
                             '' if r.get('order_hausdorff') is None
                             else f"{r['order_hausdorff']:.2f}",
                             r.get('status', 'fail')])
        hdr = ['n', 'N', 'h', 'd_M', 'order', 'd_H', 'order_H', 'status']
        notes = []
        for c in d['cases']:
            notes.append(f"n={c['n']}: e_ref={c['e_ref']:.2e}, "
                         f"e_ref/e_min={c['e_ref_ratio']:.3f}, "
                         f"orders(d_M)="
                         + " ".join(f"{o:.2f}" for o in c['orders']['manifold']))
        fc = d.get('floor_check', {})
        notes.append(
            f"M={d['config']['M']}: e_t={fc.get('e_t', float('nan')):.2e}, "
            f"e_space(N=512)={fc.get('e_space_N512', float('nan')):.2e}, "
            f"ratio={fc.get('ratio'):.3f}, "
            f"floor check passed={fc.get('passed')}")
        scan = d.get('stability_scan', {}).get('rows', [])
        bad = [r for r in scan if r.get('status') != 'ok']
        notes.append(
            f"stability scan (n=2, N=64/256/512): "
            f"{len(scan) - len(bad)}/{len(scan)} ok; failed M values: "
            + ", ".join(sorted(set(str(r['M']) for r in bad))))
        md = ['**Table 4.** E2: raw errors, adjacent ratios and fitted '
              'spatial order for APB-BGN2 ($n=2,3$; $N=64,128,256,512$; '
              '$M=320$; $T=0.2$; $N_{\\rm ref}=2048$).',
              '', md_table(hdr, rows), '', '> ' + '; '.join(notes)]
        sections.append('### E2 Spatial convergence\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table4.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e2_spatial.tex'),
                  'E2: spatial convergence (ellipse).', hdr, rows, 'tab:e2')

    d = load('e3_area.json')
    if d:
        cases = d['cases']

        def get(shape, n, scheme):
            return next((r for r in cases if r['shape'] == shape
                         and r['n'] == n and r['scheme'] == scheme), None)

        def val(r):
            if r is None or r['status'] not in ('ok', 'ok_stagnation'):
                return '--'
            star = '*' if r['status'] == 'ok_stagnation' else ''
            return f"{r['area_rel_max']:.2e}{star}"

        rowsA = []
        for shape in ('ellipse', 'flower', 'circle'):
            for n in (1, 2, 3, 4):
                recs = {s: get(shape, n, s) for s in ('sp', 'l', 'naive')}
                flags = []
                for s, r in recs.items():
                    if r is None:
                        continue
                    if r['status'] == 'ok_stagnation':
                        flags.append(f"{NAMES[s]}:stag")
                    elif r['status'] != 'ok':
                        flags.append(f"{NAMES[s]}:{r['status']}")
                rowsA.append([shape, n, val(recs['sp']), val(recs['l']),
                              val(recs['naive']), '; '.join(flags)])
        hdrA = ['shape', 'n', 'e_A APB', 'e_A L', 'e_A naive', 'flag']

        rowsB = []
        for shape in ('ellipse', 'flower', 'circle'):
            for n in (1, 2, 3, 4):
                r = get(shape, n, 'sp')
                if r is None:
                    continue
                rowsB.append([shape, n, f"{r['newton_residual_max']:.2e}",
                              f"{r['linear_residual_final']:.2e}",
                              f"{r['cond_est']:.2e}",
                              f"{r['area_rel_max']:.2e}", r['status']])
        hdrB = ['shape', 'n', 'Newton res', 'linear res', 'cond_2(J)',
                'e_A', 'status']

        rowsC = [[r['N'], r['M'], f"{r['dM']:.2e}",
                  f"{r['area_diff']:.2e}"] for r in d['regression']]
        hdrC = ['N', 'M', 'd_M(APB,L)', 'relative area difference']

        rowsD = [[r['n'], f"{r['area_rel_max']:.2e}",
                  f"{r['mesh_ratio_final']:.3f}", r['newton_fail']]
                 for r in cases
                 if r['scheme'] == 'be' and r['shape'] == 'flower']
        hdrD = ['n', 'e_A', 'Psi^M', 'Newton fail']

        md = ['**Table 5.** E3: relative area error, Newton and linear '
              'residuals, and condition-number estimate (ellipse, flower and '
              'circle; $n=1$–$4$; $N=256$, $M=320$, $T=1$). Panels: area '
              'error by scheme; APB final-step residuals; $n=1$ regression; '
              'flower BGN1-AGA baseline.',
              '', '**A. Area error**', '', md_table(hdrA, rowsA),
              '', '> `*` = bounded run with Newton stagnation at the '
              'tolerance; `--` = failed run (see flag).',
              '', '**B. APB solver residuals (final step)**', '',
              md_table(hdrB, rowsB),
              '', '**C. $n=1$ regression (ellipse, $T=0.25$)**', '',
              md_table(hdrC, rowsC),
              '', '**D. Flower baseline (BGN1-AGA)**', '',
              md_table(hdrD, rowsD)]
        sections.append('### E3 Area conservation\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table5.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e3_area.tex'),
                  'E3: area error and solver residuals.', hdrA, rowsA,
                  'tab:e3')

    d = load('e5_longtime.json')
    if d:
        rows = []
        for c in d['cases']:
            rows.append([c['shape'], NAMES.get(c['scheme'], c['scheme']),
                         c['variant'], c['n'],
                         f"{c['circularity']:.6f}", f"{c['R_inf']:.6f}",
                         f"{c['R_inf_rel']:.2e}", f"{c['rdev']:.2e}",
                         f"{c['area_rel_max']:.2e}", c['reg_calls'],
                         c['status']])
        hdr = ['shape', 'scheme', 'variant', 'n', 'roundness', 'R_inf',
               'R_inf rel', 'rdev', 'e_A', 'reg calls', 'status']
        md = ['**Table 7.** E5: final roundness, equilibrium radius, relative '
              'area error, and regularization calls (ellipse: $M=200$, '
              '$T=2$; flower: $M=500$, $T=5$; $N=512$). The ellipse uses '
              'the D1-rev2 safety net $\\Psi_{\\max}=2.0$ and is a mixed '
              'APB-BGN2/D1 format (APB steps 129/77/53 for $n=2/3/4$); '
              '$n=1$ is marginal. The largest ellipse $e_A$ is '
              '$3.17\\times10^{-14}$.',
              '', md_table(hdr, rows),
              '', '> Ellipse uses APB-BGN2 with the D1-rev2 safety net '
              '$\\Psi_{\\max}=2.0$; $n=1$ is the AP-CSF regression and is '
              'reported as `marginal` (roundness $0.999493<0.9995$, '
              '$R_{\\rm inf}$ deviation $2.85\\times10^{-3}>10^{-3}$). '
              'Of the 199 regularizable steps, the APB step counts are '
              '129/77/53 (64.8%/38.7%/26.6%) for $n=2/3/4$, so $n=2$ is '
              'APB-dominated while $n=3,4$ are BGN1-AGA-dominated mixed runs. '
              'Flower uses BGN1-AGA (sign-preserving $g$ for even $n$), '
              'first order.']
        sections.append('### E5 Long-time behavior\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table7.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e5_longtime.tex'),
                  'E5: long-time behavior.', hdr, rows, 'tab:e5')

    d = load('e7b_nonconvex.json')
    if d:
        tip = d['tip']['discrete']
        by_key = {(r['n'], r['variant'], r['scheme']): r for r in d['runs']
                  if not r['regularization']}

        def _mode_cell(r):
            if r['status'] == 'ok':
                return f"ok ($\\Psi^M$={r['psi_final']:.2f})"
            label = {'lin_singular': 'sing.',
                     'newton_divergence': 'Newton div.',
                     'mesh_blowup': 'mesh blow-up',
                     'area_loss': 'area loss'}.get(r['failure_mode'],
                                                   r['failure_mode'])
            bits = [label]
            if r['failure_mode'] == 'lin_singular' and r['failed_step'] is not None:
                bits.append(f"@{r['failed_step']}")
            elif r['failure_mode'] == 'newton_divergence' \
                    and r['first_fail_step'] is not None:
                bits.append(f"@{r['first_fail_step']}")
            if r['failure_mode'] == 'newton_divergence':
                bits.append(f"({r['newton_fail']}/{r['M']})")
            if r['first_mesh_step'] is not None:
                bits.append(f"$\\Psi$>10@{r['first_mesh_step']}")
            return ' '.join(bits)

        rows = []
        for n in d['config']['ns']:
            for v in d['config']['variants']:
                ra = by_key.get((n, v, 'sp'))
                rb = by_key.get((n, v, 'be'))
                rows.append([
                    n, v if v == 'plain' else '$g$',
                    f"{tip['kappa_min']:.2f}",
                    f"{tip['Vtip_%s_n%d' % (v, n)]:+.4g}",
                    _mode_cell(ra) if ra else '--',
                    _mode_cell(rb) if rb else '--'])
        hdr = ['n', 'variant', r'$\kappa_{\min}$', r'$V_{\mathrm{tip}}(0)$',
               'APB (reg-off)', 'BGN1-AGA']
        rem = [[r['n'], f"{r['reg_calls']}/{r['M']}",
                f"{r['psi_max']:.3f}", f"{r['area_rel_max']:.2e}",
                r['status']] for r in d['runs']
               if r.get('block') == 'remedy']
        rhdr = ['n', 'reg calls / M', r'$\Psi_{\max}$', r'$e_A$', 'status']
        md = ['**Table 8.** E7b: flower comparison of the plain power '
              '$\\kappa^n$ and the sign-preserving '
              '$g(\\kappa)=\\kappa|\\kappa|^{n-1}$ at $n=2,3,4$ ($N=512$, '
              '$M=80$, $T=0.2$). $V_{\\mathrm{tip}}=-g(\\kappa_{\\min})+'
              '\\langle g\\rangle$ is the initial tip normal velocity; the '
              'continuum value is $\\kappa_{\\min}=-13.55$ and the discrete '
              '$N=512$ value is $-12.87$; the tabulated $V_{\\mathrm{tip}}$ uses '
              'the discrete $N=512$ data. APB-BGN2 uses no regularization; '
              'BGN1-AGA is the first-order fallback. Panel B reports the '
              'APB run with the D1-rev1 safety net ($\\Psi_{\\max}=2.0$). '
              'Failures are reported, not hidden.',
              '', '**A. Plain power vs. sign-preserving $g$ (reg-off)**', '',
              md_table(hdr, rows),
              '', '> `sing.` = singular linear system at the terminal step '
              '(the mesh had already degraded); `Newton div.` = Newton '
              'non-convergence over the run; `@k` = the terminal step '
              '(singular) or the first failing step (Newton); '
              '`$\\Psi$>10@k` = first step with mesh ratio above 10. For odd '
              '$n$ the two powers coincide mathematically; the tabulated '
              'runs differ only by round-off before the instability, which '
              'is then amplified (see the E7b report).',
              '', '**B. APB + D1-rev1 safety net ($\\Psi_{\\max}=2.0$, $g$)**',
              '', md_table(rhdr, rem),
              '', '> 74–77 of 80 steps are replaced by BGN1-AGA, so the '
              'regularized run is effectively first order; it is reported '
              'as a stability remedy, not as a second-order result.']
        sections.append('### E7b Nonconvex flower\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table8.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e7b_nonconvex.tex'),
                  'E7b: nonconvex flower.', hdr, rows, 'tab:e7b')

    d = load('e6_newton.json')
    if d:
        rows = []
        for r in d['rows']:
            rows.append([NAMES.get(r['scheme'], r['scheme']),
                         f"{r['wall_s']:.3f}", f"{r['newton_mean']:.1f}",
                         r['newton_max'], r['lu_total'],
                         f"{r['area_rel_max']:.2e}",
                         f"{r['error_vs_APB']:.3e}",
                         f"{r['error_vs_ref']:.3e}"])
        hdr = ['scheme', 'wall(s)', 'Newton(mean)', 'Newton(max)', 'LU',
               'area', 'err vs APB', 'err vs E1 ref']
        sections.append('### E6 Newton and cost\n\n' + md_table(hdr, rows))
        tex_table(os.path.join(common.TAB, 'e6_newton.tex'),
                  'E6: Newton and cost.', hdr, rows, 'tab:e6')

    d4 = load('e4_energy.json')
    d7 = load('e7_mesh.json')
    if d4 or d7:
        md = ['**Table 6.** E4/E7: energy and perimeter violations, mesh '
              'ratio, and regularization summary (E4: 36 configurations; '
              'E7: ellipse, $n=2$, $N=512$, $M=80$, $T=0.2$, with the '
              '$T=2$ stress run and the order test). D1-rev1 sets '
              '$\\Psi_{\\max}=2.0$; the $\\Psi_{\\max}=1.5$ control is '
              'reported.']
        if d4:
            rows = []
            for a in d4['aggregate']:
                ok = a['ok'] + a['stagnation'] + a['solver']
                flags = (f"exp {a['expected']}; sfail {a['scheme_fail']}; "
                         f"fail {a['fail']}")
                rows.append([
                    NAMES[a['scheme']], a['n'], f"{ok}/{a['total']}",
                    a['viol_E'] if a['scheme'] in ('sp', 'l') else '--',
                    a['viol_L_seq'] if a['scheme'] == 'be' else '--',
                    f"{a['max_psi']:.2f}", flags])
            hdr = ['scheme', 'n', 'bounded/total', 'viol E',
                   'viol L (seq)', 'max Psi', 'flags']
            md += ['', '**A. E4 (36 configurations x 3 schemes)**', '',
                   md_table(hdr, rows),
                   '', '> `bounded` = ok + stagnation + solver-level; '
                   '`exp` = expected_fail (nonconvex flower); '
                   '`sfail` = scheme_fail (L at n>=3); `fail` = unexpected.']
            full = [[r['shape'], NAMES[r['scheme']], r['n'], r['N'], r['M'],
                     r['variant'], r['status'], r['viol_E'],
                     r['viol_L_seq'], f"{r['mesh_ratio_final']:.3f}",
                     f"{r['area_rel_max']:.2e}"] for r in d4['rows']]
            fhdr = ['shape', 'scheme', 'n', 'N', 'M', 'variant', 'status',
                    'viol_E', 'viol_L_seq', 'Psi_final', 'area_rel_max']
            io.open(os.path.join(common.PROC, 'table6_E4_full.txt'), 'w',
                    encoding='utf-8', newline='\n').write(
                        '**Table 6 (full E4).**\n\n' + md_table(fhdr, full)
                        + '\n')
        if d7:
            order = {}
            for r in d7['order']:
                order.setdefault(r['label'], -r['fit_slope'])
            rows = []
            for key in ('main_off', 'main_on20', 'main_on15',
                        'stress_off', 'stress_on20', 'stress_on15'):
                r = d7['main'].get(key)
                if r is None:
                    continue
                lab = key.split('_', 1)[1]
                fit = order.get(lab) if key.startswith('main') else None
                rows.append([
                    key, f"{r['mesh_ratio_initial']:.3f}",
                    f"{r['mesh_ratio_final']:.3f}",
                    f"{r['mesh_ratio_max']:.3f}", r['reg_calls'],
                    '--' if fit is None or not np.isfinite(fit)
                    else f"{fit:.2f}"])
            hdr = ['case', 'Psi^0', 'Psi^M', 'Psi_max', 'reg calls',
                   'order fit']
            md += ['', '**B. E7 (ellipse, n=2, N=512)**', '',
                   md_table(hdr, rows),
                   '', '> `main`: T=0.2, M=80; `stress`: T=2, M=200. '
                   '`on20` = D1-rev1 threshold 2.0; `on15` = frozen control. '
                   'Order fit at N=2048, M=20/40 (the M=80/160 points are '
                   'floor-limited). The reg-off/on20 sequence is bitwise '
                   'identical to the E1 APB n=2 runs, so 2.07 is the E1 fit, '
                   'not an independent E7 measurement; the independent E7 '
                   'order evidence is the on15 control (1.05).']
        sections.append('### E4/E7 energy and mesh\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'table6.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e7_mesh.tex'),
                  'E7: mesh quality and regularization.', hdr, rows,
                  'tab:e7')

    d = load('e8_regression.json')
    if d:
        obs = d.get('observations', {})

        def _f(x):
            return '--' if x is None or not np.isfinite(x) else f"{x:.2e}"

        def _p(x, thr):
            return 'PASS' if x is not None and np.isfinite(x) and x <= thr \
                else 'FAIL'

        last = d['rows'][-1] if d.get('rows') else {}
        rows = [
            ['nodal area identity (absolute)', _f(obs.get('area_identity')),
             '$10^{-11}$', _p(obs.get('area_identity'), 1e-11)],
            ['energy identity (absolute)', _f(obs.get('energy_identity')),
             '$10^{-10}$', _p(obs.get('energy_identity'), 1e-10)],
            ['Jacobian finite difference (relative)',
             _f(obs.get('jacobian')), '$10^{-6}$',
             _p(obs.get('jacobian'), 1e-6)],
            ['multiplier (mean annihilation)', _f(obs.get('multiplier')),
             '$10^{-12}$', _p(obs.get('multiplier'), 1e-12)],
            ['$n=1$ JST single-step ($dX$, max nodal)',
             _f(obs.get('n1_jst')), '$10^{-6}$', _p(obs.get('n1_jst'), 1e-6)],
            ['$n=1$ SP--L area difference ($M=80$)',
             _f(last.get('area_diff')), '$10^{-6}$',
             _p(last.get('area_diff'), 1e-6)],
            ['startup area (BGN1-AGA, absolute)', _f(obs.get('startup')),
             '$10^{-11}$', _p(obs.get('startup'), 1e-11)],
            ['regularization area (BGN1-AGA, absolute)',
             _f(obs.get('regularization')), '$10^{-11}$',
             _p(obs.get('regularization'), 1e-11)],
            ['test suite', f"{sum(t['pass_'] for t in d['tests'])}"
             f"/{len(d['tests'])}", '12/12',
             'PASS' if all(t['pass_'] for t in d['tests']) else 'FAIL'],
        ]
        hdr = ['quantity', 'observed', 'threshold', 'result']
        md = ['**Table C.1.** Verification of the implementation (E8): area '
              'and energy identities, Jacobian finite differences, '
              'multiplier, $n=1$ regression, startup area, and '
              'regularization area (BGN1-AGA). Acceptance thresholds: '
              'area $10^{-11}$, energy $10^{-10}$, Jacobian $10^{-6}$ '
              '(relative), multiplier $10^{-12}$, $n=1$ regression '
              '$10^{-6}$, startup $10^{-11}$, regularization $10^{-11}$. '
              'The $n=1$ block has two rows: the JST single-step regression '
              'and the SP--L area difference; all 12 tests are run.',
              '', md_table(hdr, rows),
              '', '> Observed values are from `results/logs/tests.txt` and '
              '`e8_regression.json`; they are not thresholds. E8 verifies '
              'the implementation, not convergence.']
        sections.append('### E8 Verification (Table C.1)\n\n' + '\n'.join(md))
        io.open(os.path.join(common.PROC, 'tableC1.txt'), 'w',
                encoding='utf-8', newline='\n').write('\n'.join(md) + '\n')
        tex_table(os.path.join(common.TAB, 'e8_regression.tex'),
                  'E8: verification.', hdr, rows, 'tab:verification')

    path = os.path.join(common.PROC, 'tables.txt')
    io.open(path, 'w', encoding='utf-8', newline='\n').write(
        '\n\n'.join(sections) + '\n')
    print("tables ->", path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
