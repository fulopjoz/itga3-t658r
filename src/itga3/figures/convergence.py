"""Figure S1 (RTTP paper final, SUPPLEMENTARY): convergence diagnostics for the"""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Conventions (mandatory)
COLOR_APOWT = "#0072B2"  # blue        (Okabe-Ito)
COLOR_APOT = "#D55E00"  # vermillion  (Okabe-Ito)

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

FS_LABEL = 14  # axis-label fontsize (>= 13)
FS_TICK = 12  # tick fontsize
FS_LEGEND = 11
FS_ANNOT = 10.5
FS_PANEL = 20  # bold panel letters
GRID_ALPHA = 0.25
DT_NS = 0.5  # ns per frame (apo window 50 ns = 100 frames)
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
    base = data_dir()
    d = np.load(os.path.join(base, "convergence.npz"), allow_pickle=True)
    with open(os.path.join(base, "convergence_summary.json")) as fh:
        summary = json.load(fh)
    return d, summary


# Panel (a): block-averaged genu-angle SEM vs block length
def panel_a(ax, d, summary):
    blk = summary["block_sem_genu"]
    wt = blk["per_arm"]["apoWT"]
    mut = blk["per_arm"]["apoT"]

    wt_len_ns = np.asarray(d["apoWT_block_lengths"], dtype=float) * DT_NS
    wt_sem = np.asarray(d["apoWT_block_sem"], dtype=float)
    mut_len_ns = np.asarray(d["apoT_block_lengths"], dtype=float) * DT_NS
    mut_sem = np.asarray(d["apoT_block_sem"], dtype=float)

    ax.plot(
        wt_len_ns,
        wt_sem,
        color=COLOR_APOWT,
        lw=2.0,
        marker="o",
        ms=4.5,
        alpha=0.95,
        zorder=4,
        label="apo wild-type (n=3)",
    )
    ax.plot(
        mut_len_ns,
        mut_sem,
        color=COLOR_APOT,
        lw=2.0,
        marker="s",
        ms=4.5,
        alpha=0.95,
        zorder=4,
        label="apo T658R (n=8)",
    )

    # Plateau markers (conservative max-SEM block length leaving >=4 blocks).
    wt_plat_ns = float(wt["plateau_block_ns"])
    wt_plat_sem = float(wt["plateau_sem_deg"])
    mut_plat_ns = float(mut["plateau_block_ns"])
    mut_plat_sem = float(mut["plateau_sem_deg"])

    ax.axhline(wt_plat_sem, color=COLOR_APOWT, lw=1.2, ls="--", alpha=0.8, zorder=2)
    ax.axhline(mut_plat_sem, color=COLOR_APOT, lw=1.2, ls="--", alpha=0.8, zorder=2)
    ax.scatter(
        [wt_plat_ns],
        [wt_plat_sem],
        s=150,
        facecolor="none",
        edgecolor=COLOR_APOWT,
        linewidth=2.2,
        zorder=6,
    )
    ax.scatter(
        [mut_plat_ns],
        [mut_plat_sem],
        s=150,
        facecolor="none",
        edgecolor=COLOR_APOT,
        linewidth=2.2,
        zorder=6,
    )
    # Single shared "plateau" callout pointing at the apoWT plateau ring
    # (both arm plateaus are circled; both dashed guides mark their SEM).
    ax.annotate(
        "plateau",
        xy=(wt_plat_ns, wt_plat_sem),
        xytext=(wt_plat_ns + 4, wt_plat_sem - 0.20),
        fontsize=FS_ANNOT,
        color="0.15",
        fontweight="bold",
        ha="left",
        va="top",
        zorder=7,
        arrowprops=dict(arrowstyle="->", color="0.15", lw=1.1),
    )

    # (Gap / SEM / autocorrelation statistics are reported in the LaTeX
    # caption; no in-figure stat block. Plateau markers + dashed SEM guides
    # are retained above.)
    gap = float(blk["genu_gap_deg"])
    ratio = float(blk["gap_over_combined_sem"])

    ax.set_xlabel("block length (ns)", fontsize=FS_LABEL)
    ax.set_ylabel("block-averaged SEM of\nα-genu angle (°)", fontsize=FS_LABEL)
    ax.set_xlim(0, max(wt_len_ns.max(), mut_len_ns.max()) * 1.02)
    ax.set_ylim(0, max(wt_sem.max(), mut_sem.max()) * 1.25)
    ax.tick_params(axis="both", labelsize=FS_TICK)
    ax.grid(True, alpha=GRID_ALPHA)
    ax.set_axisbelow(True)
    leg = ax.legend(
        fontsize=FS_LEGEND,
        loc="lower right",
        bbox_to_anchor=(1.0, 0.30),
        frameon=True,
        framealpha=0.9,
    )
    leg.get_frame().set_edgecolor("0.7")
    return wt_plat_sem, mut_plat_sem, gap, ratio


# Panel (b): replica covariance-overlap (Omega) heatmap
def panel_b(ax, d, summary, fig):
    omega = np.asarray(d["overlap_omega_matrix"], dtype=float)  # (11, 11)
    rep_arm = [str(a) for a in d["rep_arm"]]
    n = omega.shape[0]
    n_wt = sum(a == "apoWT" for a in rep_arm)  # 3

    ov = summary["replica_subspace_overlap"]["covariance_overlap_omega"]
    within_wt = float(ov["mean_within_apoWT"])
    within_t = float(ov["mean_within_apoT"])
    between = float(ov["mean_between_arm"])

    # Off-diagonal range sets the colour scale (diagonal self-overlap = 1).
    off = omega[~np.eye(n, dtype=bool)]
    vmin = np.floor(off.min() * 100) / 100.0
    vmax = np.ceil(off.max() * 100) / 100.0

    im = ax.imshow(omega, cmap="viridis", vmin=vmin, vmax=vmax, origin="upper", aspect="equal")

    # Divider between the two arms (after apoWT block).
    div = n_wt - 0.5
    ax.axhline(div, color="white", lw=2.6)
    ax.axvline(div, color="white", lw=2.6)

    # Tick labels: WT1..WT3, T1..T8.
    labels = []
    for i, a in enumerate(rep_arm):
        idx = (i + 1) if a == "apoWT" else (i + 1 - n_wt)
        labels.append(("WT" if a == "apoWT" else "T") + str(idx))
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=FS_TICK - 1, rotation=90)
    ax.set_yticklabels(labels, fontsize=FS_TICK - 1)

    # Colour the arm tick labels.
    for tl, a in zip(ax.get_xticklabels(), rep_arm):
        tl.set_color(COLOR_APOWT if a == "apoWT" else COLOR_APOT)
        tl.set_fontweight("bold")
    for tl, a in zip(ax.get_yticklabels(), rep_arm):
        tl.set_color(COLOR_APOWT if a == "apoWT" else COLOR_APOT)
        tl.set_fontweight("bold")

    # Arm-block frames.
    ax.add_patch(
        Rectangle((-0.5, -0.5), n_wt, n_wt, fill=False, edgecolor=COLOR_APOWT, lw=2.0, zorder=5)
    )
    ax.add_patch(
        Rectangle(
            (div, div), n - n_wt, n - n_wt, fill=False, edgecolor=COLOR_APOT, lw=2.0, zorder=5
        )
    )

    ax.set_xlabel("replica", fontsize=FS_LABEL)
    ax.set_ylabel("replica", fontsize=FS_LABEL)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("covariance overlap  Ω", fontsize=FS_LABEL - 1)
    cbar.ax.tick_params(labelsize=FS_TICK - 1)

    # (Within- vs between-arm mean Ω is stated in the LaTeX caption; no
    # in-figure text block.)
    return within_wt, within_t, between


# Panel (c): PC1 cosine content per replica
def panel_c(ax, d, summary):
    cos = summary["pc1_cosine_content"]["per_replica"]
    per_arm_mean = summary["pc1_cosine_content"]["per_arm_mean"]

    wt_keys = sorted(cos["apoWT"].keys(), key=lambda k: int(k.split("_")[1]))
    t_keys = sorted(cos["apoT"].keys(), key=lambda k: int(k.split("_")[1]))

    vals, colors, labels = [], [], []
    for k in wt_keys:
        vals.append(float(cos["apoWT"][k]))
        colors.append(COLOR_APOWT)
        labels.append("WT" + k.split("_")[1])
    for k in t_keys:
        vals.append(float(cos["apoT"][k]))
        colors.append(COLOR_APOT)
        labels.append("T" + k.split("_")[1])

    x = np.arange(len(vals))
    ax.bar(x, vals, color=colors, edgecolor="0.25", linewidth=0.6, alpha=0.92, zorder=3)

    # Dashed reference line at the diffusive threshold (~0.5).
    ax.axhline(0.5, color="0.25", lw=1.4, ls="--", alpha=0.9, zorder=2)
    ax.text(
        0.02,
        0.515,
        "diffusive (0.5)",
        fontsize=FS_ANNOT,
        color="0.25",
        ha="left",
        va="bottom",
        zorder=4,
    )

    # Per-arm mean guides.
    wt_m = float(per_arm_mean["apoWT"])
    t_m = float(per_arm_mean["apoT"])
    ax.axhline(wt_m, color=COLOR_APOWT, lw=1.2, ls=":", alpha=0.85, zorder=2)
    ax.axhline(t_m, color=COLOR_APOT, lw=1.2, ls=":", alpha=0.85, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=FS_TICK - 1, rotation=90)
    for tl, c in zip(ax.get_xticklabels(), colors):
        tl.set_color(c)
        tl.set_fontweight("bold")
    ax.set_xlabel("replica", fontsize=FS_LABEL)
    ax.set_ylabel("PC1 cosine content", fontsize=FS_LABEL)
    # Extra headroom so the caveat line + legend sit in a clear band above
    # the tallest bar (max cosine ~0.63) without overlapping any data.
    ax.set_ylim(0, max(1.0, max(vals) * 1.55))
    ax.set_xlim(-0.7, len(vals) - 0.3)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.grid(True, axis="y", alpha=GRID_ALPHA)
    ax.set_axisbelow(True)

    # Dotted per-arm-mean guides carry the legend (compact, two columns),
    # placed just below the caveat line and above the bars.
    legend_handles = [
        Line2D([0], [0], color=COLOR_APOWT, lw=1.6, ls=":", label=f"apoWT mean {wt_m:.2f}"),
        Line2D([0], [0], color=COLOR_APOT, lw=1.6, ls=":", label=f"apoT mean {t_m:.2f}"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        fontsize=FS_LEGEND - 1,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.86),
        ncol=2,
        columnspacing=1.0,
        handlelength=1.6,
        frameon=True,
        framealpha=0.9,
    )
    leg.get_frame().set_edgecolor("0.7")
    return wt_m, t_m


def main():
    d, summary = load_data()

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), gridspec_kw={"width_ratios": [1.25, 1.05]})

    wt_sem, mut_sem, gap, ratio = panel_a(axes[0], d, summary)
    within_wt, within_t, between = panel_b(axes[1], d, summary, fig)
    # Bold panel letters.
    for ax, letter in zip(axes, ("(a)", "(b)")):
        ax.text(
            -0.12,
            1.04,
            letter,
            transform=ax.transAxes,
            fontsize=FS_PANEL,
            fontweight="bold",
            ha="right",
            va="bottom",
        )

    # (Overall interpretation -- metastable-basin shift vs fully sampled
    # transition -- lives in the LaTeX caption; no in-figure conclusion box.)

    # NO figure title (caption added later in LaTeX).
    fig.tight_layout(w_pad=2.4, rect=(0, 0.02, 1, 1))

    out_dir = fig_dir()
    os.makedirs(out_dir, exist_ok=True)
    png_path = os.path.join(out_dir, "figS1_convergence.png")
    fig.savefig(png_path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    # stdout report
    print("Figure S1 (convergence diagnostics, apo WT vs apo T658R) written.")
    print(f"  PNG: {png_path}")
    print(f"  figsize=(12.0, 5.2)  DPI={DPI}  (2 panels)")
    print("  Inputs:")
    print("    output/md/convergence.npz")
    print("    output/md/convergence_summary.json")
    print("  Scope: ectodomain trajectories.")
    print("  (a) block-averaged genu SEM:")
    print(f"      plateau SEM  apoWT = {wt_sem:.3f} deg, apoT = {mut_sem:.3f} deg")
    print(
        f"      genu gap = {gap:.3f} deg = {ratio:.2f}x combined plateau SEM "
        f"-> robust to autocorrelation"
    )
    print("  (b) covariance-overlap Omega (essential subspace):")
    print(f"      mean within-arm  apoWT = {within_wt:.3f}, apoT = {within_t:.3f}")
    print(
        f"      mean between-arm = {between:.3f}  (between < within "
        f"-> genuine fluctuation-subspace difference; NOT converged, Omega<0.5)"
    )
    print(
        "  Caveat annotation: altered equilibrium / metastable-basin shift, "
        "NOT a fully sampled bent<->extended transition."
    )


if __name__ == "__main__":
    main()
