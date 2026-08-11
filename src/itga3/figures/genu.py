"""Figure 3 (RTTP paper final): alpha-genu hinge angle of the ITGA3 alpha3-beta1"""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Conventions (mandatory)
COLOR_APOWT = "#0072B2"  # blue        (Okabe-Ito) - wild type
COLOR_APOT = "#D55E00"  # vermillion  (Okabe-Ito) - T658R

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
        "svg.fonttype": "none",
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,  # embed TrueType (editable text) in PDF
        "ps.fonttype": 42,
    }
)

FS_LABEL = 13  # axis-label fontsize (compact, not oversized)
FS_TICK = 11  # tick fontsize
FS_LEGEND = 11
FS_ANNOT = 11
FS_PANEL = 15  # bold panel letters (compact)
GRID_ALPHA = 0.25
DPI = 300


def project_root():
    """Return the project root."""
    return str(Path(__file__).resolve().parents[3])


def data_dir():
    """Dir holding the .npz / *_summary.json inputs. Override with ITGA3_DATA."""
    return os.environ.get(
        "ITGA3_DATA",
        os.path.join(project_root(), "output", "md"),
    )


def fig_dir():
    """Dir figures are written to. Override with ITGA3_FIGDIR."""
    return os.environ.get(
        "ITGA3_FIGDIR",
        os.path.join(project_root(), "output", "figures"),
    )


def load_data():
    npz_path = os.path.join(data_dir(), "genu_angle.npz")
    json_path = os.path.join(data_dir(), "genu_angle_summary.json")
    d = np.load(npz_path, allow_pickle=True)
    with open(json_path) as fh:
        summary = json.load(fh)
    return d, summary


def panel_a(ax, d, summary):
    """Per-replica time series + bold per-arm means + dashed guides."""
    time_ns = np.asarray(d["time_ns"], dtype=float)
    wt = np.asarray(d["apoWT_per_frame"], dtype=float)  # (3, 100)
    mut = np.asarray(d["apoT_per_frame"], dtype=float)  # (8, 100)

    n_wt = wt.shape[0]
    n_mut = mut.shape[0]

    wt_mean_curve = np.nanmean(wt, axis=0)
    mut_mean_curve = np.nanmean(mut, axis=0)

    # Per-arm overall means (used for the dashed horizontal guides).
    wt_mean = float(summary["apoWT"]["mean"])  # ~139.1
    mut_mean = float(summary["apoT"]["mean"])  # ~130.3

    # Thin per-replica traces.
    for i in range(n_wt):
        ax.plot(time_ns, wt[i], color=COLOR_APOWT, lw=0.8, alpha=0.45, zorder=2)
    for i in range(n_mut):
        ax.plot(time_ns, mut[i], color=COLOR_APOT, lw=0.8, alpha=0.45, zorder=2)

    # Bold per-arm mean traces (these carry the legend labels).
    ax.plot(
        time_ns,
        wt_mean_curve,
        color=COLOR_APOWT,
        lw=2.6,
        alpha=1.0,
        zorder=5,
        label=f"wild type (n={n_wt})",
    )
    ax.plot(
        time_ns,
        mut_mean_curve,
        color=COLOR_APOT,
        lw=2.6,
        alpha=1.0,
        zorder=5,
        label=f"T658R (n={n_mut})",
    )

    # Horizontal dashed guides at the two arm means.
    ax.axhline(wt_mean, color=COLOR_APOWT, lw=1.2, ls="--", alpha=0.85, zorder=3)
    ax.axhline(mut_mean, color=COLOR_APOT, lw=1.2, ls="--", alpha=0.85, zorder=3)

    xmin = float(time_ns.min())
    xmax = float(time_ns.max())
    # Mean-value labels at the LEFT edge (traces converge near the right; keep
    # text off the data and off the legend which sits at lower-right).
    ax.text(
        xmin + 0.4,
        wt_mean + 0.45,
        f"{wt_mean:.1f}°",
        color=COLOR_APOWT,
        fontsize=FS_ANNOT,
        fontweight="bold",
        ha="left",
        va="bottom",
        zorder=6,
    )
    ax.text(
        xmin + 0.4,
        mut_mean - 0.45,
        f"{mut_mean:.1f}°",
        color=COLOR_APOT,
        fontsize=FS_ANNOT,
        fontweight="bold",
        ha="left",
        va="top",
        zorder=6,
    )

    ax.set_xlabel("time (ns)", fontsize=FS_LABEL)
    ax.set_ylabel(r"$\alpha$-genu angle ($\degree$)", fontsize=FS_LABEL)
    ax.set_xlim(xmin, xmax)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.grid(True, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    # Legend OUTSIDE the axes (above the panel) so it never overlaps the dense
    # per-replica traces, which fill the whole plotting area.
    leg = ax.legend(
        fontsize=FS_LEGEND,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=2,
        frameon=True,
        framealpha=0.92,
        borderaxespad=0.0,
        columnspacing=1.6,
        handlelength=1.8,
    )
    leg.get_frame().set_edgecolor("0.7")


def panel_b(ax, d, summary):
    """Violin distributions of the pooled second-half angle per arm + short tag."""
    wt_pool = np.asarray(d["apoWT_pooled_half"], dtype=float)
    wt_pool = wt_pool[np.isfinite(wt_pool)]
    mut_pool = np.asarray(d["apoT_pooled_half"], dtype=float)
    mut_pool = mut_pool[np.isfinite(mut_pool)]

    positions = [1, 2]
    parts = ax.violinplot(
        [wt_pool, mut_pool],
        positions=positions,
        widths=0.7,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, color in zip(parts["bodies"], (COLOR_APOWT, COLOR_APOT)):
        body.set_facecolor(color)
        body.set_edgecolor(color)
        body.set_alpha(0.45)
        body.set_linewidth(1.2)

    # Overlay mean +/- 95% CI from the summary on each violin.
    for pos, arm, color in (
        (1, "apoWT", COLOR_APOWT),
        (2, "apoT", COLOR_APOT),
    ):
        m = float(summary[arm]["mean"])
        lo = float(summary[arm]["ci_low"])
        hi = float(summary[arm]["ci_high"])
        ax.plot([pos, pos], [lo, hi], color=color, lw=2.4, solid_capstyle="round", zorder=5)
        ax.plot(
            [pos],
            [m],
            marker="o",
            ms=7,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.2,
            zorder=6,
        )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [f"wild type\n(n={summary['apoWT']['n_reps']})", f"T658R\n(n={summary['apoT']['n_reps']})"],
        fontsize=FS_TICK,
    )
    ax.set_xlim(0.4, 2.6)
    ax.set_ylabel(r"$\alpha$-genu angle ($\degree$), pooled 2nd half", fontsize=FS_LABEL)
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(True, axis="y", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)

    # Headroom so the short effect-size tag sits in clear space above the
    # violins (full stats sentence + p-value go in the LaTeX caption).
    all_vals = np.concatenate([wt_pool, mut_pool])
    lo_y, hi_y = float(all_vals.min()), float(all_vals.max())
    span = hi_y - lo_y
    ax.set_ylim(lo_y - 0.06 * span, hi_y + 0.30 * span)

    g = float(summary["hedges_g_apoT_vs_apoWT"])  # ~ -3.234
    txt = f"Hedges $g$ = {g:.2f}"
    # Bare, low-profile label (no bounding box); full stats sentence + p-value
    # live in the LaTeX caption. Sits in the headroom above the violins.
    ax.text(
        0.5,
        0.965,
        txt,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=FS_ANNOT,
        color="0.20",
    )


def main():
    d, summary = load_data()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), gridspec_kw={"width_ratios": [1.8, 1.0]})

    panel_a(axes[0], d, summary)
    panel_b(axes[1], d, summary)

    # Bold, compact panel letters.
    for ax, letter in zip(axes, ("(a)", "(b)")):
        ax.text(
            -0.07,
            1.03,
            letter,
            transform=ax.transAxes,
            fontsize=FS_PANEL,
            fontweight="bold",
            ha="right",
            va="bottom",
        )

    # NO figure title (caption added later in LaTeX).
    fig.tight_layout(w_pad=3.0)

    out_dir = fig_dir()
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "fig3_genu.png")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # stdout report
    print("Figure 3 (alpha-genu hinge angle, apo WT vs apo T658R) written.")
    print(f"  PNG: {png_path}")
    print(f"  figsize=(14, 5.6)  DPI={DPI}")
    print("  Inputs:")
    print("    output/md/genu_angle.npz")
    print("    output/md/genu_angle_summary.json")
    print("  Arm summaries (ectodomain dimer):")
    print(
        f"    wild type: mean={summary['apoWT']['mean']:.1f} deg "
        f"[95% CI {summary['apoWT']['ci_low']:.1f}, {summary['apoWT']['ci_high']:.1f}], "
        f"n_reps={summary['apoWT']['n_reps']}"
    )
    print(
        f"    T658R    : mean={summary['apoT']['mean']:.1f} deg "
        f"[95% CI {summary['apoT']['ci_low']:.1f}, {summary['apoT']['ci_high']:.1f}], "
        f"n_reps={summary['apoT']['n_reps']}"
    )
    print(
        f"  Effect size : Hedges g (T658R vs wild type) = {summary['hedges_g_apoT_vs_apoWT']:.3f}"
    )
    print(f"  Permutation : p = {summary['perm_p']:.4f} (reported in caption only)")
    delta = summary["apoWT"]["mean"] - summary["apoT"]["mean"]
    print(f"  Mean shift  : T658R is {delta:.1f} deg more acute (bent) than wild type")


if __name__ == "__main__":
    main()
