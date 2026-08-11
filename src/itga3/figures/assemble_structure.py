"""assemble_structure.py - montage the 3 PyMOL putty panels into one publication figure."""

import os
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm

ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
TMP = os.environ.get("ITGA3_PYMOL_PANELS", str(ROOT / "output/pymol-panels/fig6"))
OUTDIR = os.environ.get("ITGA3_FIGDIR", str(ROOT / "output/figures"))
os.makedirs(OUTDIR, exist_ok=True)

# sans-serif (Arial if present locally, else DejaVu Sans fallback)
avail = {f.name for f in fm.fontManager.ttflist}
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = [
    f for f in ("Arial", "Helvetica", "DejaVu Sans") if f in avail
] or ["DejaVu Sans"]
plt.rcParams["pdf.fonttype"] = 42  # editable TrueType in PDF
plt.rcParams["svg.fonttype"] = "none"

PANELS = [
    ("apoWT", "(a) apo wild-type"),
    ("apoT", "(b) apo T658R"),
    ("dmut", "(c) ΔRMSF (T658R minus wild type)"),
]

# PyMOL putty "spectrum b, blue_white_red" == matplotlib bwr
BWR = matplotlib.colormaps["bwr"]


def autocrop_common(images, pad=30):
    """Crop all images to the SAME bbox (union of non-white content) so the three
    panels remain spatially registered (rendered with an identical view matrix)."""
    union = None
    for im in images:
        arr = np.asarray(im.convert("RGB"))
        mask = np.any(arr < 245, axis=2)  # content = not near-white
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        bb = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]
        union = (
            bb
            if union is None
            else [
                min(union[0], bb[0]),
                min(union[1], bb[1]),
                max(union[2], bb[2]),
                max(union[3], bb[3]),
            ]
        )
    W, H = images[0].size
    x0 = max(0, union[0] - pad)
    y0 = max(0, union[1] - pad)
    x1 = min(W, union[2] + pad)
    y1 = min(H, union[3] + pad)
    return [im.crop((x0, y0, x1, y1)) for im in images]


def flatten_white(im):
    """RGBA -> white-background RGB."""
    if im.mode == "RGBA":
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def main():
    raw = [flatten_white(Image.open(os.path.join(TMP, "panel_%s.png" % n))) for n, _ in PANELS]
    cropped = autocrop_common(raw, pad=30)

    pw, ph = cropped[0].size
    aspect = ph / pw  # panel image aspect (height/width)

    # matplotlib canvas: 3 LARGE panels in a row + per-panel colorbar strip
    n = 3
    panel_w_in = 7.6  # LARGER panel width (was 6.2)
    fig_w = panel_w_in * n
    panel_h_in = panel_w_in * aspect
    # explicit vertical budget (inches): titles + panels + cbar + ONE footer line.
    title_h_in = 0.58
    gap_pc_in = 0.16  # panel -> colorbar gap
    cbar_bar_in = 0.24  # colorbar bar thickness
    cbar_lbl_in = 0.60  # tick numbers + short axis label below bar
    footer_in = 0.34  # ONE short footer line
    fig_h = title_h_in + panel_h_in + gap_pc_in + cbar_bar_in + cbar_lbl_in + footer_in

    fig = plt.figure(figsize=(fig_w, fig_h), dpi=300)

    # geometry in figure fraction (top -> bottom)
    left_m, right_m = 0.010, 0.010
    gap = 0.014
    usable = 1.0 - left_m - right_m - gap * (n - 1)
    pw_f = usable / n

    title_top = 0.992
    title_h_f = title_h_in / fig_h
    panel_top = title_top - title_h_f
    panel_h_f = panel_h_in / fig_h
    panel_bottom = panel_top - panel_h_f
    cbar_bottom = panel_bottom - (gap_pc_in + cbar_bar_in) / fig_h
    cbar_bar_f = cbar_bar_in / fig_h

    for i, ((key, title), img) in enumerate(zip(PANELS, cropped)):
        x = left_m + i * (pw_f + gap)
        ax = fig.add_axes([x, panel_bottom, pw_f, panel_h_f])
        ax.imshow(np.asarray(img))
        ax.set_axis_off()
        # bold panel title
        fig.text(
            x + pw_f / 2.0, title_top, title, ha="center", va="top", fontsize=23, fontweight="bold"
        )

        # per-panel colorbar (short, units in Å)
        cax = fig.add_axes([x + 0.085, cbar_bottom, pw_f - 0.17, cbar_bar_f])
        if key == "dmut":
            norm = TwoSlopeNorm(vmin=-2.8, vcenter=0.0, vmax=2.8)
            sm = ScalarMappable(norm=norm, cmap=BWR)
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.set_ticks([-2.8, -1.4, 0, 1.4, 2.8])
            cb.set_label(r"$\Delta$RMSF (Å): red = more mobile in T658R", fontsize=14, labelpad=4)
        else:
            norm = Normalize(vmin=0, vmax=8)
            sm = ScalarMappable(norm=norm, cmap=BWR)
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.set_ticks([0, 2, 4, 6, 8])
            cb.set_label(r"C$\alpha$ RMSF (Å): blue = rigid, red = mobile", fontsize=14, labelpad=4)
        cb.ax.tick_params(labelsize=12)
        cb.outline.set_linewidth(0.8)

    png = os.path.join(OUTDIR, "fig6_putty.png")
    fig.savefig(png, dpi=300, facecolor="white")
    plt.close(fig)

    w, h = Image.open(png).size
    print("WROTE %s  (%d x %d px)" % (png, w, h))
    assert w >= 2800, "PNG width %d < 2800 px" % w


if __name__ == "__main__":
    main()
