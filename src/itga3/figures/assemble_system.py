"""Figure 1 (RTTP paper final) -- assembly / montage."""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, FancyArrowPatch

# Conventions (match the other figures in this set: Okabe-Ito / Wong palette)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 1.0,
    }
)

# 3-colour scheme echoing the PyMOL ribbon
C_GENU = "#E8901A"  # orange = the only accent (alpha-genu)
C_A3 = "#9A9A9A"  # alpha3 grey (for the thigh arm / neutral COM)
C_658 = "#202020"  # residue-658 marker (near-black)
C_LEAD = "#202020"  # leader-line colour
DPI = 300

# CV domain residue ranges (resSeq) -- identical to analysis_common.py
THIGH = (500, 590)
GENU = (600, 625)
CALF1 = (645, 730)


def project_root():
    return str(Path(__file__).resolve().parents[3])


def measured_genu_angle(root):
    """Return the measured genu hinge angle (deg) for this dry-PDB snapshot.

    Uses the Calpha COM of thigh/genu/calf-1 (chain 0). Falls back to the
    ensemble mean if mdtraj/PDB is unavailable. Used only for the inset arc.
    """
    pdb = os.path.join(root, "data", "trajectories", "md_apo_wt_ecto_dry.pdb")
    try:
        import mdtraj as md

        t = md.load(pdb)
        top = t.topology
        aa = {
            "ALA",
            "ARG",
            "ASN",
            "ASP",
            "CYS",
            "GLN",
            "GLU",
            "GLY",
            "HIS",
            "ILE",
            "LEU",
            "LYS",
            "MET",
            "PHE",
            "PRO",
            "SER",
            "THR",
            "TRP",
            "TYR",
            "VAL",
        }

        def ca_com(lo, hi):
            idx = [
                a.index
                for a in top.atoms
                if a.name == "CA"
                and a.residue.chain.index == 0
                and a.residue.name in aa
                and lo <= a.residue.resSeq <= hi
            ]
            return t.xyz[0, idx, :].mean(0)

        pt, pg, pc = ca_com(*THIGH), ca_com(*GENU), ca_com(*CALF1)
        a, b = pt - pg, pc - pg
        return float(np.degrees(np.arccos(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))))
    except Exception as e:  # pragma: no cover - optional rendering fallback
        print(f"[inset] genu-angle measurement unavailable ({e}); using 139.1")
        return 139.1


def draw_cv_inset(ax, measured_angle):
    """Draw the alpha-genu CV-definition schematic onto axis `ax`.

    DEFINITION cartoon: the vertex (genu) sits at the apex and the two arms open
    to a legible obtuse angle matching the measured value (clamped to 120-150
    deg). Colours echo the 3-colour ribbon: genu vertex = orange accent;
    thigh/calf-1 COMs = neutral grey. The exact ensemble angle (~139 deg) is
    reported in the caption/PROVENANCE, not drawn to scale.
    """
    theta = float(np.clip(measured_angle, 120.0, 150.0))
    half = np.radians(theta) / 2.0
    L = 1.0
    genu = np.array([0.0, 0.0])
    thigh = np.array([-L * np.sin(half), L * np.cos(half)])
    calf1 = np.array([L * np.sin(half), L * np.cos(half)])

    ax.set_facecolor("white")
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_edgecolor("0.55")
        s.set_linewidth(1.2)

    # vectors genu->thigh and genu->calf1 (neutral grey arms)
    arrow_kw = dict(arrowstyle="-|>", mutation_scale=16, lw=2.4, shrinkA=0, shrinkB=0, zorder=3)
    ax.add_patch(FancyArrowPatch(genu, thigh, color=C_A3, **arrow_kw))
    ax.add_patch(FancyArrowPatch(genu, calf1, color=C_A3, **arrow_kw))

    # the three domain COM points (genu = orange accent; arms = grey)
    for p, col in [(thigh, C_A3), (genu, C_GENU), (calf1, C_A3)]:
        ax.plot(
            [p[0]],
            [p[1]],
            marker="o",
            ms=11,
            color=col,
            markeredgecolor="white",
            markeredgewidth=1.6,
            zorder=5,
        )

    # smaller, tidy labels
    lab_kw = dict(fontsize=9.5, fontweight="bold")
    ax.annotate(
        "thigh",
        thigh,
        xytext=(thigh[0] - 0.06, thigh[1] + 0.05),
        ha="right",
        va="bottom",
        color=C_A3,
        **lab_kw,
    )
    ax.annotate(
        "calf-1",
        calf1,
        xytext=(calf1[0] + 0.06, calf1[1] + 0.05),
        ha="left",
        va="bottom",
        color=C_A3,
        **lab_kw,
    )
    ax.annotate(
        r"$\alpha$-genu",
        genu,
        xytext=(genu[0], genu[1] - 0.12),
        ha="center",
        va="top",
        color=C_GENU,
        **lab_kw,
    )

    # interior angle arc between the two arms
    ang_t = np.degrees(np.arctan2(thigh[1] - genu[1], thigh[0] - genu[0]))
    ang_c = np.degrees(np.arctan2(calf1[1] - genu[1], calf1[0] - genu[0]))
    a1, a2 = sorted([ang_c, ang_t])
    r = 0.38
    ax.add_patch(
        Arc(genu, 2 * r, 2 * r, angle=0, theta1=a1, theta2=a2, color="0.15", lw=2.0, zorder=4)
    )
    mid = np.radians((a1 + a2) / 2.0)
    ax.text(
        genu[0] + (r + 0.16) * np.cos(mid),
        genu[1] + (r + 0.16) * np.sin(mid),
        r"$\theta$",
        fontsize=16,
        fontweight="bold",
        color="0.10",
        ha="center",
        va="center",
        zorder=6,
    )

    ax.set_title(
        r"(b)  CV: $\alpha$-genu hinge angle $\theta$",
        fontsize=10.5,
        fontweight="bold",
        pad=5,
        loc="left",
    )

    allp = np.vstack([thigh, genu, calf1])
    padx, pady = 0.55, 0.34
    ax.set_xlim(allp[:, 0].min() - padx, allp[:, 0].max() + padx)
    ax.set_ylim(allp[:, 1].min() - pady - 0.20, allp[:, 1].max() + pady)


def detect_anchor_px(marker_png):
    """Return [x, y] pixel centroid of the pure-magenta marker sphere.

    The .pml renders each label anchor as ONE flat-magenta sphere on white at
    the exact same camera as the ribbon, so the painted-pixel centroid is the
    exact on-screen anchor (camera-agnostic; avoids get_view projection math).
    """
    a = mpimg.imread(marker_png)
    if a.dtype != np.uint8 and a.max() <= 1.0:
        a = (a * 255).astype(int)
    a = a[..., :3].astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mask = (R > 170) & (G < 100) & (B > 170)
    if mask.sum() == 0:
        raise SystemExit(f"no magenta marker found in {marker_png}")
    ys, xs = np.where(mask)
    return [float(xs.mean()), float(ys.mean())]


def snap_to_orange(ribbon_png, px):
    """Snap a point to the nearest ORANGE (alpha-genu) ribbon pixel.

    The genu Calpha COM can project just beside the (thin, curved) orange genu
    strand onto a grey loop; snapping makes the leader tip land squarely on the
    orange accent so the annotation is unambiguous.
    """
    a = mpimg.imread(ribbon_png)
    if a.dtype != np.uint8 and a.max() <= 1.0:
        a = (a * 255).astype(int)
    a = a[..., :3].astype(int)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    orange = (R > B + 25) & (R >= G) & (G > B) & (R > 150)
    ys, xs = np.where(orange)
    if len(xs) == 0:
        return px
    d2 = (xs - px[0]) ** 2 + (ys - px[1]) ** 2
    k = int(np.argmin(d2))
    return [float(xs[k]), float(ys[k])]


def build_anchors(fig_dir):
    """Detect both label anchors from the single-marker renders; cache to JSON."""
    genu_png = os.path.join(fig_dir, "_fig1_mk_genu.png")
    r658_png = os.path.join(fig_dir, "_fig1_mk_658.png")
    ribbon_png = os.path.join(fig_dir, "_fig1_ribbon.png")
    if not (os.path.exists(genu_png) and os.path.exists(r658_png)):
        raise SystemExit(
            f"missing marker renders ({genu_png}, {r658_png})\n"
            f"run: pymol -cq src/itga3/figures/pymol/fig1_system_cv.pml first"
        )
    genu_px = detect_anchor_px(genu_png)  # alpha-genu COM projection
    genu_px = snap_to_orange(ribbon_png, genu_px)  # land on the orange strand
    anchors = {
        "W": 2000,
        "H": 2600,
        "genu_px": genu_px,
        "res658_px": detect_anchor_px(r658_png),  # 658 Calpha -> dark sphere
    }
    with open(os.path.join(fig_dir, "_fig1_anchors.json"), "w") as fh:
        json.dump(anchors, fh, indent=2)
    return anchors


def add_leader_label(ax_px, text, anchor_px, label_px, color, fontsize):
    """Draw a leader line from `label_px` to `anchor_px` plus the text.

    Coordinates are in ribbon-image pixels (ax_px is the imshow axis whose data
    coords ARE the pixels). The text box sits at `label_px`; a thin leader with
    a small dot at the structure end points to `anchor_px`.
    """
    ax_px.scatter([anchor_px[0]], [anchor_px[1]], s=26, color=color, zorder=6, linewidths=0)
    ax_px.annotate(
        text,
        xy=anchor_px,
        xycoords="data",
        xytext=label_px,
        textcoords="data",
        fontsize=fontsize,
        fontweight="bold",
        color=color,
        ha="center",
        va="center",
        zorder=7,
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=color, lw=1.1, alpha=0.92),
        arrowprops=dict(
            arrowstyle="-",
            color=C_LEAD,
            lw=1.4,
            shrinkA=6,
            shrinkB=2,
            connectionstyle="arc3,rad=0.0",
        ),
    )


def main():
    root = project_root()
    fig_dir = os.path.join(root, "output", "pymol-panels")
    figure_dir = os.environ.get("ITGA3_FIGDIR", os.path.join(root, "output", "figures"))
    os.makedirs(figure_dir, exist_ok=True)
    ribbon_png = os.path.join(fig_dir, "_fig1_ribbon.png")
    if not os.path.exists(ribbon_png):
        raise SystemExit(
            f"missing ribbon panel: {ribbon_png}\n"
            f"run: pymol -cq src/itga3/figures/pymol/fig1_system_cv.pml first"
        )

    ribbon = mpimg.imread(ribbon_png)
    rh, rw = ribbon.shape[:2]
    # detect label anchors from the single-marker renders (-> _fig1_anchors.json)
    anchors = build_anchors(fig_dir)
    genu_px = anchors["genu_px"]  # [x, y] in ribbon pixels
    r658_px = anchors["res658_px"]

    measured_angle = measured_genu_angle(root)
    print(
        f"[inset] measured apo-WT genu angle (this snapshot) = "
        f"{measured_angle:.1f} deg  (ensemble mean ~139.1 deg)"
    )
    print(f"[labels] genu anchor px = {genu_px}, 658 anchor px = {r658_px}")

    # figure canvas: ribbon fills it; labels + inset overlaid
    fig_w_in = 8.0
    fig_h_in = fig_w_in * rh / rw  # preserve ribbon aspect (portrait)
    fig = plt.figure(figsize=(fig_w_in, fig_h_in), dpi=DPI)

    # main ribbon axis (full canvas), data coords == ribbon pixels
    ax_main = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax_main.imshow(ribbon)
    ax_main.set_xlim(0, rw)
    ax_main.set_ylim(rh, 0)  # image convention (y down)
    ax_main.axis("off")

    # panel letter (a)
    ax_main.text(
        0.012,
        0.986,
        "(a)",
        transform=ax_main.transAxes,
        fontsize=20,
        fontweight="bold",
        ha="left",
        va="top",
        color="black",
    )

    # leader-line labels in clear white space (far-right column)
    # The bent dimer's right edge reaches ~x=1610 px near the genu (y~1000) and
    # ~x=1450 lower down; the far-right column (x>1660 px) is clean white. Both
    # labels sit there, vertically far apart, leaders pointing in to the anchors.
    genu_label_px = [rw * 0.905, genu_px[1] - rh * 0.060]
    r658_label_px = [rw * 0.905, r658_px[1] + rh * 0.060]
    add_leader_label(ax_main, r"$\alpha$-genu", genu_px, genu_label_px, C_GENU, fontsize=15)
    add_leader_label(ax_main, "658", r658_px, r658_label_px, C_658, fontsize=15)

    # CV inset (b): top-right white band
    # Kept SHORT and pinned to the very top-right corner (structure-free zone:
    # ribbon y<520 px reaches only x<=1335; this box starts further right/up) so
    # its white background never covers the cartoon head.
    iw, ih = 0.300, 0.150
    ix, iy = 0.660, 0.828  # lower-left of inset in figure fraction
    ax_in = fig.add_axes([ix, iy, iw, ih])
    draw_cv_inset(ax_in, measured_angle)

    out_png = os.path.join(figure_dir, "fig1_system_cv.png")
    fig.savefig(out_png, dpi=DPI)
    plt.close(fig)

    final = mpimg.imread(out_png)
    fh, fw = final.shape[:2]
    print("Figure 1 (system + CV definition) assembled.")
    print(f"  ribbon panel : {ribbon_png}  ({rw}x{rh} px)")
    print(f"  PNG          : {out_png}  ({fw}x{fh} px)")
    print(f"  canvas       : {fig_w_in:.2f} x {fig_h_in:.2f} in @ {DPI} dpi")
    print("  wild-type ectodomain. 3-colour scheme.")


if __name__ == "__main__":
    main()
