# -*- coding: utf-8 -*-
"""Generate all figures from results/processed and results/raw."""
import io
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common


plt.rcParams.update({
    'font.size': 10, 'axes.labelsize': 10, 'legend.fontsize': 8,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
})
COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color']
SCHEME_NAMES = {'sp': 'APB', 'l': 'L', 'naive': 'naive', 'be': 'BGN1-AGA'}


def load_json(name):
    p = os.path.join(common.PROC, name)
    if not os.path.exists(p):
        print("missing", p)
        return None
    return json.load(io.open(p, encoding='utf-8'))


def save(fig, name):
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(common.FIG, f"{name}.{ext}"))
    docfig = os.path.join(common.ROOT, 'docs', 'figures')
    os.makedirs(docfig, exist_ok=True)
    shutil.copyfile(os.path.join(common.FIG, f"{name}.png"),
                    os.path.join(docfig, f"{name}.png"))
    plt.close(fig)
    print("saved", name)


# ---------------------------------------------------------------------------
def _plot_series(ax, case, style, label, color):
    rows = [r for r in case['rows']
            if r.get('status') == 'ok' and r.get('manifold') is not None
            and np.isfinite(r['manifold']) and r['manifold'] > 0]
    if not rows:
        return None
    tau = np.array([r['tau'] for r in rows])
    err = np.array([r['manifold'] for r in rows])
    floor = np.array([bool(r.get('floor')) for r in rows])
    ax.loglog(tau[~floor], err[~floor], style, color=color, label=label)
    if np.any(floor):
        ax.loglog(tau[floor], err[floor], 'o', mfc='none', mec=color,
                  label=None)
    return rows


def fig_e1():
    d = load_json('e1_temporal.json')
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    panels = [(axes[0], ['sp'], 'APB-BGN2'),
              (axes[1], ['l', 'naive'], 'L-BGN2 and naive BGN2')]
    styles = {'sp': 'o-', 'l': 's-', 'naive': '^--'}
    for ax, schemes, title in panels:
        handles = {}
        for scheme in schemes:
            for n in [1, 2, 3, 4]:
                case = next((c for c in d['cases']
                             if c['scheme'] == scheme and c['n'] == n), None)
                if case is None:
                    continue
                # a case with any failed run is not shown as a series
                if case.get('n_failed', 0) > 0:
                    continue
                lab = f"{SCHEME_NAMES[scheme]} n={n}"
                handles[(scheme, n)] = _plot_series(
                    ax, case, styles[scheme], lab,
                    COLORS[(n - 1) % len(COLORS)])
        # second-order guide anchored at the APB n=2 series
        apb2 = next((c for c in d['cases']
                     if c['scheme'] == 'sp' and c['n'] == 2), None)
        if apb2 is not None:
            pts = [r for r in apb2['rows']
                   if r.get('status') == 'ok' and not r.get('floor')
                   and np.isfinite(r.get('manifold', np.nan))]
            if pts:
                t0, e0 = pts[0]['tau'], pts[0]['manifold']
                tt = np.array([t0, max(r['tau'] for r in apb2['rows'])])
                ax.loglog(tt, e0 * (tt / t0) ** 2, 'k--', lw=0.8,
                          label=r'$\tau^2$')
        ax.set_xlabel(r'$\tau$')
        ax.set_ylabel('manifold distance $d_M$')
        ax.set_title(title)
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=6, ncol=2)
    axes[1].text(0.03, 0.62,
                 'L-BGN2 n=3,4: F_MESH (not shown)',
                 transform=axes[1].transAxes, fontsize=7.5)
    fig.tight_layout()
    save(fig, 'fig_e1_temporal')


def fig_e2():
    d = load_json('e2_spatial.json')
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    for j, c in enumerate(d['cases']):
        rows = [r for r in c['rows'] if r.get('status') == 'ok']
        Ns = np.array([r['N'] for r in rows])
        for key, style in (('manifold', 'o-'), ('hausdorff', 's--')):
            ax.loglog(Ns, [r[key] for r in rows], style,
                      color=COLORS[j % len(COLORS)],
                      label=f"n={c['n']} {key}")
    rows = [r for c in d['cases'] for r in c['rows']
            if r.get('status') == 'ok']
    if rows:
        N0 = min(r['N'] for r in rows)
        e0 = next(r['manifold'] for r in rows if r['N'] == N0)
        NN = np.array([N0, max(r['N'] for r in rows)])
        ax.loglog(NN, e0 * (NN / N0) ** -2, 'k--', lw=0.8, label=r'$N^{-2}$')
    ax.set_xlabel('N')
    ax.set_ylabel('distance $d_M$, $d_H$')
    ax.set_xticks([64, 128, 256, 512])
    ax.set_xticklabels(['64', '128', '256', '512'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title('Spatial convergence (ellipse, APB-BGN2, $n=2,3$)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(ncol=2, fontsize=7)

    ax = axes[1]
    d6 = load_json('e6_newton.json')
    if d6 is not None:
        rows6 = d6['rows']
        labels = [SCHEME_NAMES.get(r['scheme'], r['scheme'])
                  for r in rows6]
        walls = [r['wall_s'] for r in rows6]
        errs = [r['error_vs_ref'] for r in rows6]
        x = np.arange(len(rows6))
        ax.bar(x, walls, color=COLORS[:len(rows6)], alpha=0.75)
        ax.set_ylabel('wall time (s)')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title('E6 cost (ellipse, $n=2$, $N=2048$, $M=80$)')
        ax.grid(True, axis='y', alpha=0.3)
        ax2 = ax.twinx()
        ax2.semilogy(x, errs, 'ko', ms=5, label='error vs E1 ref')
        for xi, e in zip(x, errs):
            ax2.annotate(f"{e:.1e}", (xi, e), textcoords='offset points',
                         xytext=(0, 5), ha='center', fontsize=7)
        ax2.set_ylabel('$d_M$ vs E1 reference (N=2048, M=1280)')
        ax2.set_ylim(min(errs) / 3.0, max(errs) * 5.0)
        ax2.legend(fontsize=7, loc='lower right')
    fig.tight_layout()
    save(fig, 'fig_e2_spatial')


def fig_e3():
    d = load_json('e3_area.json')
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ax = axes[0]
    styles = {'sp': ('-', 'APB'), 'l': ('--', 'L'), 'naive': (':', 'naive')}
    res_level = None
    for scheme, (ls, lab) in styles.items():
        name = f"e3_ellipse_n2_N256_M320_{scheme}"
        p = os.path.join(common.RAW, name + '.npz')
        if not os.path.exists(p):
            continue
        dd = np.load(p)
        t = dd['diag_t']
        e = np.abs(dd['diag_area_rel'])
        ax.semilogy(t, np.maximum(e, 1e-18), ls, lw=1.2,
                    label=f"{lab} (n=2)")
        if scheme == 'sp':
            r = np.abs(dd['diag_newton_residual'][1:])
            res_level = float(np.nanmax(r)) if len(r) else None
    if res_level is not None and res_level > 0:
        ax.axhline(res_level, color='k', ls=':', lw=0.8,
                   label='APB Newton residual')
    ax.set_xlabel('t')
    ax.set_ylabel(r'$|A_h(X^m)-A_h(X^0)|/A_h(X^0)$')
    ax.set_title('ellipse, $n=2$ ($N=256$, $M=320$, $T=1$)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=7)

    ax = axes[1]
    rows = d['scaling']
    for scheme, n, ls, mk in (('l', 2, '-', 'o'), ('naive', 2, '--', 's'),
                              ('naive', 3, ':', '^')):
        for N, col in ((256, COLORS[0]), (512, COLORS[1])):
            sub = sorted([r for r in rows
                          if r['scheme'] == scheme and r['n'] == n
                          and r['N'] == N], key=lambda r: r['M'])
            if not sub:
                continue
            Ms = np.array([r['M'] for r in sub], dtype=float)
            es = np.array([r['area_rel_max'] for r in sub], dtype=float)
            keep = np.isfinite(es) & (es > 0)
            ax.loglog(Ms[keep], es[keep], ls + mk, color=col, ms=4,
                      label=f"{scheme} n={n}, N={N}")
            floor = sub[0].get('floor')
            if floor is not None and np.isfinite(floor):
                ax.axhline(floor, color=col, ls=':', lw=0.7)
    allM = [r['M'] for r in rows]
    if allM:
        M0 = min(allM)
        e0 = max(r['area_rel_max'] for r in rows if r['M'] == M0
                 and np.isfinite(r['area_rel_max']))
        MM = np.array([M0, max(allM)], dtype=float)
        ax.loglog(MM, e0 * (MM / M0) ** -2, 'k--', lw=0.8,
                  label=r'$M^{-2}$')
    ax.set_xlabel('M')
    ax.set_ylabel(r'$\max_m |A_h(X^m)-A_h(X^0)|/A_h(X^0)$')
    ax.set_title('area-error scaling (ellipse, $T=0.2$)')
    ax.set_xticks([160, 320, 640, 1280])
    ax.set_xticklabels(['160', '320', '640', '1280'])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    save(fig, 'fig_e3_area')


def fig_e4():
    d = load_json('e7_mesh.json')
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    reps = [('e4_ellipse_n2_N256_M320_sp', 'ellipse APB n=2', COLORS[0], '-'),
            ('e4_ellipse_n2_N256_M320_l', 'ellipse L n=2', COLORS[1], '--'),
            ('e4_flower_n2_N256_M320_be_g', 'flower BGN1-AGA n=2 (g)',
             COLORS[2], '-.')]
    for name, lab, col, ls in reps:
        p = os.path.join(common.RAW, name + '.npz')
        if not os.path.exists(p):
            continue
        dd = np.load(p)
        t = dd['diag_t']
        Ep = dd['diag_Eplus']
        Em = dd['diag_Eminus']
        m = np.isfinite(Ep) & np.isfinite(Em)
        dE = (Ep - Em)[m]
        neg = dE < 0
        if np.any(neg):
            axes[0].semilogy(t[m][neg], -dE[neg], ls, color=col, label=lab)
        per = dd['diag_perimeter']
        axes[1].plot(t, per / per[0], ls, color=col, label=lab)
    axes[0].set_xlabel('t')
    axes[0].set_ylabel(r'$-(E^{m+1}-E^{m-1})$')
    axes[0].set_title('staggered energy dissipation')
    axes[1].set_xlabel('t')
    axes[1].set_ylabel(r'$L(t)/L(0)$')
    axes[1].set_title('normalized perimeter')
    for ax in axes[:2]:
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6)

    ax = axes[2]
    if d is not None:
        cases = [('main', 'off', 1.0, '-', COLORS[0]),
                 ('main', 'on20', 1.0, '--', COLORS[0]),
                 ('main', 'on15', 1.0, ':', COLORS[0]),
                 ('stress', 'off', 2.0, '-', COLORS[1]),
                 ('stress', 'on20', 2.0, '--', COLORS[1]),
                 ('stress', 'on15', 2.0, ':', COLORS[1])]
        labels = {'off': 'reg off', 'on20': r'reg on $\Psi_{\max}=2.0$',
                  'on15': r'reg on $\Psi_{\max}=1.5$'}
        for tag, label, T, ls, col in cases:
            M = 200 if tag == 'stress' else 80
            thrs = '' if label == 'off' else (
                f"_thr{(2 if label == 'on20' else 1.5):g}")
            name = f"e7_{tag}_ellipse_n2_N512_M{M}_APB_{label}{thrs}"
            p = os.path.join(common.RAW, name + '.npz')
            if not os.path.exists(p):
                continue
            dd = np.load(p)
            ax.plot(dd['diag_t'] / T, dd['diag_mesh_ratio'], ls,
                    color=col, lw=1.0,
                    label=f"T={T:g}: {labels[label]}")
    ax.set_xlabel('t/T')
    ax.set_ylabel(r'$\Psi$')
    ax.set_title('mesh ratio (E7)')
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    save(fig, 'fig_e4_energy_mesh')


def _evolution_panel(ax, path, title):
    if not os.path.exists(path):
        ax.set_title(title + " (missing)")
        return
    d = np.load(path)
    st, sX = d['snap_t'], d['snap_X']
    A0 = 0.5 * abs(np.sum(sX[0, :, 0] * np.roll(sX[0, :, 1], -1)
                          - sX[0, :, 1] * np.roll(sX[0, :, 0], -1)))
    R = np.sqrt(A0 / np.pi)
    th = np.linspace(0, 2 * np.pi, 400)
    ax.plot(R * np.cos(th), R * np.sin(th), 'k--', lw=0.8,
            label='equal-area circle')
    cmap = plt.get_cmap('viridis')
    for i in range(len(st)):
        c = cmap(i / max(1, len(st) - 1))
        ax.plot(sX[i, :, 0], sX[i, :, 1], '-', color=c, lw=1.0)
    # legend proxies for times
    for i in range(0, len(st), max(1, len(st) // 4)):
        ax.plot([], [], color=cmap(i / max(1, len(st) - 1)),
                label=f"t={st[i]:.2f}")
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.legend(fontsize=6, loc='upper right')


def fig_e5():
    d = load_json('e5_longtime.json')
    if d is None:
        return
    cases = {(c['shape'], c['n']): c for c in d['cases']}
    names = {'sp': 'APB', 'be': 'BGN1-AGA'}
    fig, axes = plt.subplots(4, 2, figsize=(8.5, 13))
    cmap = plt.get_cmap('viridis')
    for row, n in enumerate((1, 2, 3, 4)):
        for col, shape in enumerate(('ellipse', 'flower')):
            ax = axes[row, col]
            c = cases.get((shape, n))
            if c is None:
                ax.set_title(f"{shape} n={n} (missing)", fontsize=8)
                continue
            p = os.path.join(common.RAW, c['name'] + '.npz')
            if not os.path.exists(p):
                ax.set_title(f"{shape} n={n} (missing raw)", fontsize=8)
                continue
            dd = np.load(p)
            st, sX = dd['snap_t'], dd['snap_X']
            A0 = 0.5 * abs(np.sum(sX[0, :, 0] * np.roll(sX[0, :, 1], -1)
                                  - sX[0, :, 1] * np.roll(sX[0, :, 0], -1)))
            R = np.sqrt(A0 / np.pi)
            th = np.linspace(0, 2 * np.pi, 400)
            ax.plot(R * np.cos(th), R * np.sin(th), 'k--', lw=0.8,
                    label='equal-area circle')
            idx = sorted(set([0, len(st) // 3, 2 * len(st) // 3,
                              len(st) - 1]))
            for k, i in enumerate(idx):
                cc = cmap(k / max(1, len(idx) - 1))
                ax.plot(sX[i, :, 0], sX[i, :, 1], '-', color=cc, lw=1.1,
                        label=f"t={st[i]:.2g}")
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            lab = names.get(c['scheme'], c['scheme'])
            var = ', g' if c.get('variant') == 'g' else ''
            ax.set_title(f"{shape} n={n} ({lab}{var})", fontsize=8)
            if row == 0 and col == 0:
                ax.legend(fontsize=6, loc='upper right')
    fig.tight_layout()
    save(fig, 'fig_e5_longtime')


def fig_e7b():
    """E7b: nonconvex flower, plain power vs. sign-preserving variant."""
    d = load_json('e7b_nonconvex.json')
    if d is None:
        return
    import shapes
    import geometry as geo
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    ns = d['config']['ns']
    tip = d['tip']['discrete']

    # (a) initial curve, concave arcs in red
    ax = axes[0]
    X = shapes.flower(512, 2.0, 0.5, 8)
    k = geo.initial_curvature(X)
    B = np.roll(X, -1, axis=0)
    segs = np.stack([X, B], axis=1)
    kk = 0.5 * (k + np.roll(k, -1))
    cols = ['tab:red' if v < 0 else 'tab:blue' for v in kk]
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=1.5))
    it = int(np.argmin(k))
    ax.plot([X[it, 0]], [X[it, 1]], 'ko', ms=5)
    ax.annotate(r"$\kappa_{\min}=%.2f$" % tip['kappa_min'],
                xy=(X[it, 0], X[it, 1]), xycoords='data',
                xytext=(0.02, 0.06), textcoords='axes fraction',
                fontsize=8, ha='left',
                arrowprops=dict(arrowstyle='->', lw=0.8))
    ax.set_xlim(-2.9, 2.9)
    ax.set_ylim(-2.9, 2.9)
    ax.set_aspect('equal')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title('(a) initial curve', fontsize=9)
    ax.legend([Line2D([], [], color='tab:red'),
               Line2D([], [], color='tab:blue')],
              [r'$\kappa<0$', r'$\kappa\geq0$'], fontsize=7,
              loc='lower right', frameon=False)

    # (b) initial tip velocity (signed, symlog)
    ax = axes[1]
    for tag, color, filled in (('plain', 'tab:orange', False),
                               ('g', 'tab:blue', True)):
        for n in ns:
            V = tip[f'Vtip_{tag}_n{n}']
            ax.plot([n], [V], marker='s',
                    color=color, mfc=color if filled else 'white',
                    mec=color, ms=8, ls='none', mew=1.4)
    ax.set_yscale('symlog', linthresh=100.0)
    ax.axhline(0.0, color='k', lw=0.6)
    ax.set_ylim(-1.0e5, 1.0e5)
    ax.set_xticks(ns)
    ax.set_xlabel('$n$')
    ax.set_ylabel(r'$V_{\mathrm{tip}}(0)$')
    ax.grid(True, axis='y', alpha=0.3, which='both')
    ax.text(3, 2.0e4, 'plain = $g$', fontsize=7, ha='center')
    ax.legend([Line2D([], [], marker='s', ls='none', color='tab:orange',
                      mfc='white', mec='tab:orange'),
               Line2D([], [], marker='s', ls='none', color='tab:blue')],
              ['plain $\\kappa^n$', r'$g=\kappa|\kappa|^{n-1}$'],
              fontsize=7, loc='upper left', frameon=False)
    ax.set_title('(b) tip normal velocity', fontsize=9)

    # (c) snapshots of the representative surviving run
    ax = axes[2]
    run = next((r for r in d['runs'] if r['name'] == 'E7b_BGN1AGA_n2_g'), None)
    if run is not None:
        p = os.path.join(common.RAW, run['name'] + '.npz')
        if os.path.exists(p):
            dd = np.load(p)
            st, sX = dd['snap_t'], dd['snap_X']
            cmap = plt.get_cmap('viridis')
            for i, t in enumerate(st):
                c = cmap(i / max(1, len(st) - 1))
                ax.plot(sX[i, :, 0], sX[i, :, 1], '-', color=c,
                        lw=1.9 if i == 0 else 1.2,
                        label=f"t={t:g}")
            ax.legend(fontsize=6.5, loc='upper right', frameon=False)
            ax.set_aspect('equal')
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title('(c) BGN1-AGA, n=2, $g$', fontsize=9)
            ax.text(0.02, 0.03,
                    'APB-BGN2 (reg-off):\n6/6 fail; modes in Table 8',
                    transform=ax.transAxes, fontsize=6.5, va='bottom')
        else:
            ax.set_title('(c) snapshots missing', fontsize=9)
    fig.tight_layout()
    save(fig, 'fig_e7b_nonconvex')


def fig_e6():
    d = load_json('e6_newton.json')
    if d is None or 'n' not in d:
        # The Step 11 E6 result is plotted in fig_e2 panel (b); the legacy
        # standalone figure is no longer produced from the new JSON format.
        return
    rows = [r for r in d['rows'] if r['shape'] == 'ellipse']
    fig, ax = plt.subplots(figsize=(6, 4))
    labels = [r['scheme'] for r in rows]
    vals = [r['wall_s'] for r in rows]
    ax.bar(range(len(labels)), vals)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylabel('wall time (s)')
    ax.set_title(f"E6 cost (ellipse, n={d['n']}, N={d['N']}, M={d['M']})")
    for i, r in enumerate(rows):
        ax.text(i, vals[i], f"{r['newton_mean']:.1f}", ha='center',
                va='bottom', fontsize=8)
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    save(fig, 'fig_e6_cost')


def fig_e7():
    d = load_json('e7_mesh.json')
    if d is None or 'rows' not in d:
        # The Step 10 E7 result is plotted in fig_e4 panel (c); the legacy
        # N/reg bar chart is no longer produced from the new JSON format.
        return
    fig, ax = plt.subplots(figsize=(6, 4))
    for reg in (False, True):
        rows = [r for r in d['rows'] if r['reg'] == reg
                and r['status'] == 'ok']
        if rows:
            ax.plot([r['N'] for r in rows],
                    [r['mesh_ratio_after'] for r in rows], 'o-',
                    label='with regularization' if reg else 'no regularization')
    ax.set_xscale('log')
    ax.set_xlabel('N')
    ax.set_ylabel(r'$\max$ mesh ratio')
    ax.set_title('E7 mesh quality (ellipse, BE-AGA)')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save(fig, 'fig_e7_mesh')


def main():
    common.ensure_dirs()
    fig_e1()
    fig_e2()
    fig_e3()
    fig_e4()
    fig_e5()
    fig_e7b()
    fig_e7()
    print("all figures ->", common.FIG)
    return 0


if __name__ == '__main__':
    sys.exit(main())
