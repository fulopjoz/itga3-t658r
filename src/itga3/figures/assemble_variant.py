"""Figure 2 assembly (RTTP paper final): montage the PyMOL renders and the RDKit"""

import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

FS_PANEL = 30  # bold panel letters (a) (b) (c)
FS_TITLE = 17  # per-panel sub-title
FS_SUB = 14  # sub-sub captions inside panel (c)
FS_LEGEND = 13
DPI = 300

# Restrained 3-colour key, consistent across all panels.
SKYBLUE = "#458BB5"  # CD151 footprint band  (panel a)
SITERED = "#B32121"  # residue-658 variant site (panels a, b)
POSBLUE = "#3366D9"  # introduced +1 charge   (panel c)


def project_root():
    return str(Path(__file__).resolve().parents[3])


def _trim_white(img, tol=0.985, pad=6):
    """Crop a uniform white border off an RGB(A) float image array, then add a
    small uniform white margin back so nothing touches a panel edge."""
    if img.ndim == 2:
        return img
    rgb = img[..., :3]
    nonwhite = np.any(rgb < tol, axis=-1)
    if not nonwhite.any():
        return img
    rows = np.where(nonwhite.any(axis=1))[0]
    cols = np.where(nonwhite.any(axis=0))[0]
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    cropped = img[r0:r1, c0:c1]
    if pad <= 0:
        return cropped
    h, w = cropped.shape[:2]
    ch = cropped.shape[2] if cropped.ndim == 3 else 1
    canvas = np.ones((h + 2 * pad, w + 2 * pad, ch), dtype=cropped.dtype)
    canvas[pad : pad + h, pad : pad + w] = cropped
    return canvas


def _imshow(ax, img):
    ax.imshow(img)
    ax.set_axis_off()


def main():
    root = project_root()
    d = os.path.join(root, "output", "pymol-panels")
    figure_dir = os.environ.get("ITGA3_FIGDIR", os.path.join(root, "output", "figures"))
    os.makedirs(figure_dir, exist_ok=True)
    paths = {
        "a": os.path.join(d, "_fig2_a_location.png"),
        "b": os.path.join(d, "_fig2_b_zoom.png"),
        "cwt": os.path.join(d, "_fig2_c_wt.png"),
        "cmut": os.path.join(d, "_fig2_c_mut.png"),
        "inset": os.path.join(d, "_fig2_rdkit_inset.png"),
    }
    for k, p in paths.items():
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Missing input {p}. Run fig2_variantmap.pml and rdkit_inset.py first."
            )

    img = {k: _trim_white(mpimg.imread(p)) for k, p in paths.items()}

    # ------------------------------------------------------------------ layout
    # Top row: (a) location (wide) | (b) zoom.
    # Bottom row: (c) charge = WT | mut | RDKit inset.
    fig = plt.figure(figsize=(17.0, 14.2))
    outer = fig.add_gridspec(
        2,
        1,
        height_ratios=[1.12, 1.0],
        left=0.010,
        right=0.990,
        top=0.955,
        bottom=0.028,
        hspace=0.205,
    )

    # top row
    top = outer[0].subgridspec(1, 2, width_ratios=[1.32, 1.0], wspace=0.025)

    ax_a = fig.add_subplot(top[0, 0])
    _imshow(ax_a, img["a"])
    ax_a.set_title(
        "ITGA3 α3 monomer: variant location", fontsize=FS_TITLE, fontweight="bold", pad=8
    )
    ax_a.text(
        -0.01,
        1.015,
        "(a)",
        transform=ax_a.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        ha="left",
        va="bottom",
    )
    handles_a = [
        Patch(facecolor=SKYBLUE, edgecolor="none", label="CD151 footprint (res 570-705)"),
        Line2D(
            [0],
            [0],
            marker="o",
            color="none",
            markerfacecolor=SITERED,
            markersize=12,
            label="Residue 658 (T658R site)",
        ),
    ]
    # The α3 monomer is a horseshoe whose two lobes sit at the left/right and
    # whose CD151 band + 658 marker sit at the bottom-centre.  Seat the colour
    # key inside the empty upper-central cavity (axes-fraction ~0.43, 0.75) so it
    # never overlaps the structure.  Opaque white box for clean separation.
    leg = ax_a.legend(
        handles=handles_a,
        loc="center",
        bbox_to_anchor=(0.43, 0.75),
        fontsize=FS_LEGEND,
        frameon=True,
        framealpha=1.0,
        borderpad=0.6,
        handletextpad=0.6,
        labelspacing=0.5,
    )
    leg.get_frame().set_edgecolor("0.70")
    leg.get_frame().set_facecolor("white")

    ax_b = fig.add_subplot(top[0, 1])
    _imshow(ax_b, img["b"])
    ax_b.set_title("Calf-1 environment of residue 658", fontsize=FS_TITLE, fontweight="bold", pad=8)
    ax_b.text(
        -0.01,
        1.015,
        "(b)",
        transform=ax_b.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    # bottom row: panel (c)
    bot = outer[1].subgridspec(1, 3, width_ratios=[1.0, 1.0, 1.18], wspace=0.02)

    ax_cwt = fig.add_subplot(bot[0, 0])
    _imshow(ax_cwt, img["cwt"])
    ax_cwt.set_title("Wild type", fontsize=FS_SUB, pad=4)
    ax_cwt.text(
        -0.02,
        1.085,
        "(c)",
        transform=ax_cwt.transAxes,
        fontsize=FS_PANEL,
        fontweight="bold",
        ha="left",
        va="bottom",
    )

    ax_cmut = fig.add_subplot(bot[0, 1])
    _imshow(ax_cmut, img["cmut"])
    ax_cmut.set_title("T658R model", fontsize=FS_SUB, pad=4)

    ax_ins = fig.add_subplot(bot[0, 2])
    _imshow(ax_ins, img["inset"])
    ax_ins.set_title("Thr to Arg (neutral to +1 charge)", fontsize=FS_SUB, pad=4)

    # One concise (c)-row banner, seated in the inter-row gap (clear of panel a),
    # centred over the full-width bottom row.  Two short lines.
    fig.text(
        0.5,
        0.476,
        "Introduced positive charge",
        fontsize=FS_TITLE,
        fontweight="bold",
        ha="center",
        va="bottom",
    )

    out_png = os.path.join(figure_dir, "fig2_variantmap.png")
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

    final = mpimg.imread(out_png)
    print("Figure 2 (variant map, 3-panel) assembled.")
    print(f"  PNG: {out_png}  ({final.shape[1]}x{final.shape[0]} px)")
    print(f"  figsize=(17.0, 13.5)  DPI={DPI}")
    for k in ("a", "b", "cwt", "cmut", "inset"):
        print(f"  {k:5s} trimmed to {img[k].shape[1]}x{img[k].shape[0]} px")


if __name__ == "__main__":
    main()
