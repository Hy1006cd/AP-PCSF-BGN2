# -*- coding: utf-8 -*-
"""Collect key numbers from the experiment JSONs into one file.

Writes:
  results/processed/key_numbers.json
  results/processed/data_appendix.md
"""
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common


def load(name):
    p = os.path.join(common.PROC, name)
    if not os.path.exists(p):
        return None
    return json.load(io.open(p, encoding='utf-8'))


def main():
    common.ensure_dirs()
    out = {}
    lines = ['# 数据附录（自动生成）', '']

    d = load('e1_temporal.json')
    if d:
        cases = []
        for c in d['cases']:
            cases.append(dict(
                shape=c['shape'], n=c['n'], scheme=c['scheme'],
                variant=c['variant'], clean_order=c.get('clean_order'),
                orders=c['orders_manifold'],
                last_error=c['rows'][-1]['manifold'] if c['rows'] else None,
                area_max=max(r['area_rel_max'] for r in c['rows']),
                newton_mean=max(r['newton_mean'] for r in c['rows']),
                newton_max=max(r['newton_max'] for r in c['rows']),
                wall=sum(r['wall_s'] for r in c['rows']),
            ))
        out['E1'] = dict(cases=cases, probes=d.get('sp_probes', []))
        lines.append('## E1')
        lines.append('')
        lines.append('| shape | n | scheme | variant | clean order | all orders | last err | area max | Newton |')
        lines.append('|---|---|---|---|---|---|---|---|---|')
        for c in cases:
            lines.append(f"| {c['shape']} | {c['n']} | {c['scheme']} | "
                         f"{c['variant']} | {c['clean_order']:.3f} | "
                         f"{' '.join(f'{o:.2f}' for o in c['orders'])} | "
                         f"{c['last_error']:.2e} | {c['area_max']:.2e} | "
                         f"{c['newton_mean']:.1f}/{c['newton_max']} |")
        if d.get('sp_probes'):
            lines.append('')
            lines.append('SP probes on the flower:')
            for p in d['sp_probes']:
                lines.append(f"- n={p['n']}: {p['status']} — {p['message'][:120]}")
        lines.append('')

    d = load('e2_spatial.json')
    if d:
        rows = []
        for c in d['cases']:
            for i, r in enumerate(c['rows']):
                rows.append(dict(
                    n=c['n'], N=r['N'], manifold=r['manifold'],
                    hausdorff=r['hausdorff'],
                    order_manifold=(None if i == 0 else
                                    c['orders']['manifold'][i - 1]),
                    order_hausdorff=(None if i == 0 else
                                     c['orders']['hausdorff'][i - 1]),
                    L2=r['L2'], H1=r['H1']))
        out['E2'] = dict(rows=rows)
        lines.append('## E2')
        lines.append('')
        lines.append('| n | N | manifold | ord | Hausdorff | ord | L2 | H1 |')
        lines.append('|---|---|---|---|---|---|---|---|')
        for r in rows:
            om = '--' if r['order_manifold'] is None else f"{r['order_manifold']:.2f}"
            oh = '--' if r['order_hausdorff'] is None else f"{r['order_hausdorff']:.2f}"
            lines.append(f"| {r['n']} | {r['N']} | {r['manifold']:.2e} | {om} | "
                         f"{r['hausdorff']:.2e} | {oh} | {r['L2']:.2e} | {r['H1']:.2e} |")
        lines.append('')

    d = load('e3_area.json')
    if d:
        sp = [c for c in d['cases'] if c['scheme'] == 'sp' and c['shape'] == 'ellipse']
        be = [c for c in d['cases'] if c['scheme'] == 'be' and c['shape'] == 'flower']
        l = [c for c in d['cases'] if c['scheme'] == 'l' and 'fit_slope' in c]
        out['E3'] = dict(
            sp_ellipse_max=max((c['area_rel_max'] for c in sp), default=None),
            be_flower_max=max((c['area_rel_max'] for c in be), default=None),
            l_slope=l[0]['fit_slope'] if l else None)
        lines.append('## E3')
        lines.append('')
        lines.append(f"- SP ellipse area max: {out['E3']['sp_ellipse_max']:.2e}")
        lines.append(f"- BE flower area max: {out['E3']['be_flower_max']:.2e}")
        lines.append(f"- L ellipse area-error slope: {out['E3']['l_slope']:.2f}")
        lines.append('')

    d = load('e4_energy.json')
    if d:
        out['E4'] = d['rows']
        lines.append('## E4')
        lines.append('')
        lines.append('| case | scheme | variant | status | max dE | viol E | max dL(int) | viol L(int) | max dL(seq) | viol L(seq) |')
        lines.append('|---|---|---|---|---|---|---|---|---|---|')
        for r in d['rows']:
            lines.append(f"| {r['case']} | {r['scheme']} | {r['variant']} | "
                         f"{r.get('status', 'ok')} | {r['max_dE']:.2e} | "
                         f"{r['viol_E']} | {r['max_dL_int']:.2e} | "
                         f"{r['viol_L_int']} | {r['max_dL_seq']:.2e} | "
                         f"{r['viol_L_seq']} |")
        lines.append('')

    d = load('e5_longtime.json')
    if d:
        out['E5'] = d['cases']
        lines.append('## E5')
        lines.append('')
        lines.append('| case | scheme | area | circularity | r-dev | R_inf | wall |')
        lines.append('|---|---|---|---|---|---|---|')
        for c in d['cases']:
            lines.append(f"| {c['name']} | {c['scheme']} | {c['area_rel_max']:.2e} | "
                         f"{c['circularity_last']:.4f} | {c['radial_deviation']:.2e} | "
                         f"{c['R_inf']:.4f} | {c['wall_s']:.1f} |")
        lines.append('')

    d = load('e6_newton.json')
    if d:
        out['E6'] = d['rows']
        out['E6_cond'] = d.get('cond', [])
        lines.append('## E6')
        lines.append('')
        lines.append('| scheme | shape | err vs SP | wall | Newton | max | LU | area |')
        lines.append('|---|---|---|---|---|---|---|---|')
        for r in d['rows']:
            ev = '--' if r['error_vs_sp'] != r['error_vs_sp'] else f"{r['error_vs_sp']:.2e}"
            lines.append(f"| {r['scheme']} | {r['shape']} | {ev} | {r['wall_s']:.3f} | "
                         f"{r['newton_mean']:.1f} | {r['newton_max']} | {r['lu_total']} | "
                         f"{r['area_rel_max']:.2e} |")
        if d.get('cond'):
            lines.append('')
            lines.append('Condition numbers of the L system: ' +
                         ', '.join(f"N={c['N']}: {c['cond']:.2e}"
                                   for c in d['cond']))
        lines.append('')

    d = load('e7_mesh.json')
    if d:
        out['E7'] = d['rows']
        lines.append('## E7')
        lines.append('')
        lines.append('| N | reg | status | mesh after | mesh final | reg calls | area |')
        lines.append('|---|---|---|---|---|---|---|')
        for r in d['rows']:
            lines.append(f"| {r['N']} | {r['reg']} | {r['status']} | "
                         f"{r.get('mesh_ratio_after', float('nan')):.3f} | "
                         f"{r.get('mesh_ratio_final', float('nan')):.3f} | "
                         f"{r['reg_calls']} | {r['area_rel_max']:.2e} |")
        lines.append('')

    d = load('e8_regression.json')
    if d:
        out['E8'] = dict(tests=d['tests'], rows=d['rows'],
                         orders=d['orders'])
        lines.append('## E8')
        lines.append('')
        lines.append('Tests: ' + ', '.join(
            f"{t['test']}={'PASS' if t['pass_'] else 'FAIL'}"
            for t in d['tests']))
        lines.append('')
        lines.append('| M | tau | SP-L distance | order | SP area | L area |')
        lines.append('|---|---|---|---|---|---|')
        for r in d['rows']:
            o = '--' if r['order'] is None else f"{r['order']:.2f}"
            lines.append(f"| {r['M']} | {r['tau']:.2e} | {r['sp_l_distance']:.2e} | "
                         f"{o} | {r['sp_area']:.2e} | {r['l_area']:.2e} |")
        lines.append('')

    common.save_json(out, os.path.join(common.PROC, 'key_numbers.json'))
    io.open(os.path.join(common.PROC, 'data_appendix.md'), 'w',
            encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')
    print('key numbers -> results/processed/key_numbers.json')
    return 0


if __name__ == '__main__':
    sys.exit(main())
