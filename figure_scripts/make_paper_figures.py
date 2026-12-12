"""Regenerate the six manuscript figures from the included NPZ data.

The script reads selected runs in ``results/raw`` and the pentagon/triangle
runs in ``data/archive``, and writes PDF/PNG files to
``results/figures_paper``.  The plotting code is unchanged from the version
used for the manuscript.
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8,
    "axes.labelsize": 8,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
})

HERE = Path(__file__).resolve()
ROOT = HERE.parents[1]                 # 05_Code
RAW = ROOT / "results" / "raw"
PROC = ROOT / "results" / "processed"
OUT = ROOT / "results" / "figures_paper"
DATA = ROOT / "data" / "archive"
OUT.mkdir(parents=True, exist_ok=True)

COLORS = {2: "#1f4e79", 3: "#c55a11", 4: "#548235"}
STYLES = {2: "-", 3: "--", 4: "-."}


def pent_file(n):
    return DATA / f"pent_n{n}_N2048_M300_APB_off.npz"


def tri_file(n):
    return DATA / f"tri_n{n}_N2048_M400_APB_off.npz"


def load(name):
    return np.load(RAW / name, allow_pickle=True)


def fig_area_energy():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))
    ax = axes[0]
    for n in (2, 3, 4):
        d = load(f"e3_ellipse_n{n}_N256_M320_sp.npz")
        t = np.asarray(d["diag_t"], dtype=float)
        e = np.abs(np.asarray(d["diag_area_rel"], dtype=float))
        run = np.maximum.accumulate(e)
        run = np.maximum(run, 1e-18)
        ax.semilogy(t, run, color=COLORS[n], ls=STYLES[n], lw=1.1,
                    label=rf"$n={n}$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"running max of $|e_A|$")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-16, 5e-14)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, loc="lower right")
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", ha="left")

    ax = axes[1]
    for n in (2, 3, 4):
        d = load(f"e4_ellipse_n{n}_N256_M320_sp.npz")
        t = np.asarray(d["diag_t"], dtype=float)
        e = np.asarray(d["diag_Eplus"], dtype=float)
        good = np.isfinite(e)
        i0 = int(np.flatnonzero(good)[0])
        ax.plot(t[good], e[good] / e[i0], color=COLORS[n], ls=STYLES[n],
                lw=1.1, label=rf"$n={n}$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$E^{m+1;m}/E^{1;0}$")
    ax.set_xlim(0, 0.2)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top", ha="left")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig1_area_energy.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_convergence():
    import pandas as pd

    e1 = pd.read_csv(PROC / "e1_temporal.csv")
    e2 = pd.read_csv(PROC / "e2_spatial.csv")
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))

    ax = axes[0]
    for n in (2, 3, 4):
        d = e1[(e1["scheme"] == "sp") & (e1["n"] == n) &
               (e1["M"].isin([10, 20, 40]))].sort_values("M")
        ax.loglog(d["tau"], d["manifold"], marker="o", ms=3.2, lw=1.0,
                  color=COLORS[n], ls=STYLES[n], label=rf"$n={n}$")
    tau = np.array([1.0e-2, 2.0e-2])
    ax.loglog(tau, 2.7e-4 * (tau / 1.0e-2) ** 2, "k--", lw=0.8,
              label="slope 2")
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(r"$d_M$")
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", ha="left")

    ax = axes[1]
    for n in (2, 3):
        d = e2[e2["n"] == n].sort_values("N")
        ax.loglog(d["h"], d["manifold"], marker="s", ms=3.2, lw=1.0,
                  color=COLORS[n], ls=STYLES[n], label=rf"$n={n}$")
    h = np.array([3.8e-2, 1.5e-1])
    ax.loglog(h, 6.6e-4 * (h / 3.8e-2) ** 2, "k--", lw=0.8, label="slope 2")
    ax.set_xlabel(r"$h$")
    ax.set_ylabel(r"$d_M$")
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, fontsize=6, loc="lower right")
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top", ha="left")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig3_convergence.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_shape_mesh():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))
    ax = axes[0]
    d0 = load("e3_ellipse_n2_N256_M320_sp.npz")
    x0 = np.asarray(d0["snap_X"][0], dtype=float)
    ax.plot(np.r_[x0[:, 0], x0[0, 0]], np.r_[x0[:, 1], x0[0, 1]],
            color="0.55", ls="--", lw=1.0, label="initial")
    d = load("e3_ellipse_n2_N256_M320_sp.npz")
    x = np.asarray(d["X"], dtype=float)
    ax.plot(np.r_[x[:, 0], x[0, 0]], np.r_[x[:, 1], x[0, 1]],
            color=COLORS[2], ls="-", lw=1.1, label=r"$n=2$, $T=1$")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$y$")
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.5)
    ax.legend(frameon=False, fontsize=6, loc="upper right")
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", ha="left")

    ax = axes[1]
    for n in (2, 3, 4):
        d = load(f"e3_ellipse_n{n}_N256_M320_sp.npz")
        t = np.asarray(d["diag_t"], dtype=float)
        psi = np.asarray(d["diag_mesh_ratio"], dtype=float)
        ax.plot(t, psi, color=COLORS[n], ls=STYLES[n], lw=1.1,
                label=rf"$n={n}$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\Psi^m$")
    ax.set_xlim(0, 1)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(frameon=False, loc="upper right")
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top", ha="left")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig2_shape_mesh.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_longtime():
    # Uniform 3x3 grid.  Each row uses its own (equal-aspect) view so that
    # the ellipse, pentagon and triangle all fill their panels; the three
    # panels within a row share one scale.
    fig, axes = plt.subplots(3, 3, figsize=(6.6, 5.4))
    cmap = plt.get_cmap("viridis")

    def circle(ax, sX):
        A0 = 0.5 * abs(np.sum(sX[0, :, 0] * np.roll(sX[0, :, 1], -1)
                              - sX[0, :, 1] * np.roll(sX[0, :, 0], -1)))
        R = np.sqrt(A0 / np.pi)
        th = np.linspace(0, 2 * np.pi, 400)
        ax.plot(R * np.cos(th), R * np.sin(th), color="0.35", ls="--",
                lw=0.6, zorder=5, alpha=0.85)

    def closed(X):
        return np.r_[X[:, 0], X[0, 0]], np.r_[X[:, 1], X[0, 1]]

    idx = [0, 2, 4, 5]                      # t = 0, 0.25, 1, 2

    def draw(ax, sX, st, title, xlim, ylim):
        circle(ax, sX)
        for j, i in enumerate(idx):
            x, y = closed(sX[i])
            ax.plot(x, y, "-", color=cmap(j / (len(idx) - 1)), lw=1.0,
                    label=rf"$t={st[i]:.2g}$")
        ax.set_xlim(-xlim, xlim)
        ax.set_ylim(-ylim, ylim)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=7)

    # ellipse, n=2,3,4 (pure APB, regularization off)
    for ax, n in zip(axes[0, :], (2, 3, 4)):
        d = load(f"e5_ellipse_n{n}_N512_M200_APB_off.npz")
        st = np.asarray(d["snap_t"], float)
        sX = np.asarray(d["snap_X"], float)
        draw(ax, sX, st, rf"ellipse, $n={n}$ (APB-BGN2)", 2.20, 1.57)

    # convex rounded pentagon, n=2,3,4, same four times
    for ax, n in zip(axes[1, :], (2, 3, 4)):
        d = np.load(pent_file(n))
        st = np.asarray(d["snap_t"], float)
        sX = np.asarray(d["snap_X"], float)
        draw(ax, sX, st, rf"pentagon, $n={n}$ (APB-BGN2)", 4.00, 2.86)

    # convex rounded triangle, n=2,3,4, same four times
    for ax, n in zip(axes[2, :], (2, 3, 4)):
        d = np.load(tri_file(n))
        st = np.asarray(d["snap_t"], float)
        sX = np.asarray(d["snap_X"], float)
        draw(ax, sX, st, rf"triangle, $n={n}$ (APB-BGN2)", 3.35, 2.39)

    # One shared legend keeps all nine panels free of overlaid boxes.
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               fontsize=7, handlelength=1.8, columnspacing=1.6,
               bbox_to_anchor=(0.5, 0.995))

    # Fixed margins keep every cell the same size; no tight_layout, which
    # would let the equal-aspect boxes drift with their individual extents.
    fig.subplots_adjust(left=0.012, right=0.988, bottom=0.012, top=0.90,
                        wspace=0.055, hspace=0.20)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig4_longtime.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_longtime_mesh():
    fig, ax = plt.subplots(figsize=(3.35, 2.35))
    for n in (2, 3, 4):
        d = load(f"e5_ellipse_n{n}_N512_M200_APB_off.npz")
        ax.plot(np.asarray(d["diag_t"], float),
                np.asarray(d["diag_mesh_ratio"], float),
                color=COLORS[n], ls=STYLES[n], lw=1.1,
                label=rf"ellipse $n={n}$")
    d = np.load(pent_file(3))
    ax.plot(np.asarray(d["diag_t"], float),
            np.asarray(d["diag_mesh_ratio"], float),
            color="k", ls="--", lw=1.1, label=r"pentagon $n=3$")
    d = np.load(tri_file(3))
    ax.plot(np.asarray(d["diag_t"], float),
            np.asarray(d["diag_mesh_ratio"], float),
            color="#7f3c8d", ls="-.", lw=1.1, label=r"triangle $n=3$")
    # C8: regularization threshold used in the long-time runs
    ax.axhline(2.0, color="0.35", ls=":", lw=0.9,
               label=r"$\Psi_{\max}=2$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$\Psi^m$")
    ax.set_xlim(0, 4)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=6, loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig5_longtime_mesh.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fig_longtime_diagnostics():
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.55))

    ax = axes[0]
    for n in (2, 3, 4):
        d = load(f"e5_ellipse_n{n}_N512_M200_APB_off.npz")
        t = np.asarray(d["diag_t"], float)
        e = np.abs(np.asarray(d["diag_area_rel"], float))
        run = np.maximum.accumulate(e)
        run = np.maximum(run, 1e-18)
        ax.semilogy(t, run, color=COLORS[n], ls=STYLES[n], lw=1.0,
                    label=rf"ellipse $n={n}$")
    d = np.load(pent_file(3))
    t = np.asarray(d["diag_t"], float)
    e = np.abs(np.asarray(d["diag_area_rel"], float))
    run = np.maximum.accumulate(e)
    run = np.maximum(run, 1e-18)
    ax.semilogy(t, run, color="k", ls="--", lw=1.0, label="pentagon $n=3$")
    d = np.load(tri_file(3))
    t = np.asarray(d["diag_t"], float)
    e = np.abs(np.asarray(d["diag_area_rel"], float))
    run = np.maximum.accumulate(e)
    run = np.maximum(run, 1e-18)
    ax.semilogy(t, run, color="#7f3c8d", ls="-.", lw=1.0,
                label="triangle $n=3$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"running max of $|e_A|$")
    ax.set_xlim(0, 4)
    ax.set_ylim(1e-16, 1e-8)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=6, loc="lower right", frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.9)
    ax.text(0.03, 0.95, "(a)", transform=ax.transAxes, va="top", ha="left")

    ax = axes[1]
    for n in (2, 3, 4):
        d = load(f"e5_ellipse_n{n}_N512_M200_APB_off.npz")
        t = np.asarray(d["diag_t"], float)
        e = np.asarray(d["diag_Eplus"], float)
        good = np.isfinite(e)
        i0 = int(np.flatnonzero(good)[0])
        ax.plot(t[good], e[good] / e[i0], color=COLORS[n], ls=STYLES[n],
                lw=1.0, label=rf"ellipse $n={n}$")
    d = np.load(pent_file(3))
    t = np.asarray(d["diag_t"], float)
    e = np.asarray(d["diag_Eplus"], float)
    good = np.isfinite(e)
    i0 = int(np.flatnonzero(good)[0])
    ax.plot(t[good], e[good] / e[i0], color="k", ls="--", lw=1.0,
            label="pentagon $n=3$")
    d = np.load(tri_file(3))
    t = np.asarray(d["diag_t"], float)
    e = np.asarray(d["diag_Eplus"], float)
    good = np.isfinite(e)
    i0 = int(np.flatnonzero(good)[0])
    ax.plot(t[good], e[good] / e[i0], color="#7f3c8d", ls="-.", lw=1.0,
            label="triangle $n=3$")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(r"$E^{m+1;m}/E^{1;0}$")
    ax.set_xlim(0, 4)
    ax.grid(True, which="major", ls=":", lw=0.5, alpha=0.6)
    ax.legend(fontsize=6, loc="upper right", frameon=True,
              facecolor="white", edgecolor="none", framealpha=0.9)
    ax.text(0.03, 0.95, "(b)", transform=ax.transAxes, va="top", ha="left")

    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig6_longtime_diagnostics.{ext}", dpi=300,
                    bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


if __name__ == "__main__":
    fig_area_energy()
    fig_convergence()
    fig_shape_mesh()
    fig_longtime()
    fig_longtime_mesh()
    fig_longtime_diagnostics()
    print("wrote all six manuscript figures to", OUT)
