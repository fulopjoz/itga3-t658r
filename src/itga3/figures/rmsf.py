"""Figure 5 - Per-residue Cα RMSF of the ITGA3 α3β1 apo ectodomain DIMER."""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Paths
ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
DATA = Path(os.environ.get("ITGA3_DATA", ROOT / "output/md")).resolve()
DATA_NPZ = DATA / "rmsf.npz"
DATA_JSON = DATA / "rmsf_summary.json"
OUT_DIR = Path(os.environ.get("ITGA3_FIGDIR", ROOT / "output/figures")).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_STEM = OUT_DIR / "fig5_rmsf"

# Conventions
C_WT = "#0072B2"  # wild type  (colourblind-safe blue)
C_T = "#D55E00"  # T658R      (colourblind-safe vermillion)
C_DELTA = "#333333"  # ΔRMSF neutral dark
T658R_SITE = 658

# domain bands on the α3 resSeq axis: (label, start, end, colour)
DOMAIN_BANDS = [
    ("thigh", 500, 590, "#999999"),
    (r"$\alpha$-genu", 600, 625, "#56B4E9"),
    ("calf-1", 645, 730, "#009E73"),
]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "font.size": 11,
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 10.5,
        "axes.linewidth": 1.0,
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }
)

# Load data
d = np.load(DATA_NPZ)
summary = json.loads(DATA_JSON.read_text())

resseq = d["a3_resseq"].astype(float)  # α3 resSeq axis (~1..991)
wt_mean = d["a3_rmsf_mean_apoWT"].astype(float)
wt_lo = d["a3_rmsf_lo_apoWT"].astype(float)
wt_hi = d["a3_rmsf_hi_apoWT"].astype(float)
t_mean = d["a3_rmsf_mean_apoT"].astype(float)
t_lo = d["a3_rmsf_lo_apoT"].astype(float)
t_hi = d["a3_rmsf_hi_apoT"].astype(float)

# whole-ectodomain (α3+β1) per-residue axis (0..1718)
w_index = d["whole_index"].astype(float)
w_wt_mean = d["whole_rmsf_mean_apoWT"].astype(float)
w_wt_lo = d["whole_rmsf_lo_apoWT"].astype(float)
w_wt_hi = d["whole_rmsf_hi_apoWT"].astype(float)
w_t_mean = d["whole_rmsf_mean_apoT"].astype(float)
w_t_lo = d["whole_rmsf_lo_apoT"].astype(float)
w_t_hi = d["whole_rmsf_hi_apoT"].astype(float)
n_a3_ca = int(d["n_a3_ca"])  # 991 -> α3│β1 divider

dr_resseq = d["drmsf_a3_resseq"].astype(float)  # ΔRMSF resSeq axis
drmsf = d["drmsf_a3"].astype(float)  # T658R - wild type

n_wt = int(summary["apoWT"]["n_reps"])  # 3
n_t = int(summary["apoT"]["n_reps"])  # 8

# whole-arm means (α3 subunit vs whole ectodomain α3+β1) - exact from summary
a3_wt = float(summary["apoWT"]["a3_mean_rmsf_A"])  # 1.86
a3_t = float(summary["apoT"]["a3_mean_rmsf_A"])  # 2.60
whole_wt = float(summary["apoWT"]["whole_mean_rmsf_A"])  # 1.94
whole_t = float(summary["apoT"]["whole_mean_rmsf_A"])  # 2.68

# value of ΔRMSF at the T658R site (for annotation)
i658 = int(np.argmin(np.abs(dr_resseq - T658R_SITE)))
dr658 = float(drmsf[i658])

# Figure
fig, (axa, axb, axc) = plt.subplots(
    3,
    1,
    figsize=(14, 10),
    gridspec_kw={"height_ratios": [1.55, 1.55, 1.0], "hspace": 0.30},
)

# shared 95% CI legend key (used in panels a and b)
ci_handle = Patch(facecolor="#888888", alpha=0.30, label="95% CI")


def _line_handles():
    return [
        Line2D([0], [0], color=C_WT, lw=2.4, label=f"wild type (n={n_wt})"),
        Line2D([0], [0], color=C_T, lw=2.4, label=f"T658R (n={n_t})"),
    ]


# Panel (a): α3-subunit per-residue RMSF with 95% CI ribbons
# domain shading first (behind everything)
for label, lo, hi, col in DOMAIN_BANDS:
    axa.axvspan(lo, hi, color=col, alpha=0.14, zorder=0, lw=0)

axa.fill_between(resseq, wt_lo, wt_hi, color=C_WT, alpha=0.22, lw=0, zorder=1)
axa.fill_between(resseq, t_lo, t_hi, color=C_T, alpha=0.22, lw=0, zorder=1)
axa.plot(resseq, wt_mean, color=C_WT, lw=1.4, zorder=3, label=f"wild type (n={n_wt})")
axa.plot(resseq, t_mean, color=C_T, lw=1.4, zorder=3, label=f"T658R (n={n_t})")

# T658R site marker
axa.axvline(T658R_SITE, color="k", ls=":", lw=1.3, alpha=0.85, zorder=4)
ymax_a = float(np.nanmax([wt_hi.max(), t_hi.max()]))
# extra headroom so the domain-label strip near the top spine clears the data
axa.set_ylim(0, ymax_a * 1.20)
axa.text(
    T658R_SITE + 6,
    ymax_a * 0.62,
    "T658R",
    color="k",
    fontsize=11,
    fontweight="bold",
    va="top",
    ha="left",
    zorder=5,
)

# domain band labels: in a clear strip just under the top spine (never over the
# curves; the C-terminal peaks ~8.7 Å stay below the strip at ymax_a*1.10).
band_label_y = ymax_a * 1.13
for label, lo, hi, col in DOMAIN_BANDS:
    axa.text(
        (lo + hi) / 2.0,
        band_label_y,
        label,
        color="#222222",
        fontsize=10.5,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=5,
    )

axa.set_ylabel(r"$\alpha$3-subunit C$\alpha$ RMSF ($\AA$)")
axa.set_xlim(float(resseq.min()), float(resseq.max()))
axa.grid(True, alpha=0.25)
axa.text(
    -0.085,
    1.04,
    "(a)",
    transform=axa.transAxes,
    fontsize=15,
    fontweight="bold",
    va="bottom",
    ha="left",
)

# legend upper-LEFT (clear of the C-terminal RMSF peak on the right)
axa.legend(
    handles=_line_handles() + [ci_handle],
    loc="upper left",
    ncol=1,
    framealpha=0.92,
    borderaxespad=0.6,
)

# Panel (b): whole-ectodomain (α3+β1) per-residue RMSF
axb.fill_between(w_index, w_wt_lo, w_wt_hi, color=C_WT, alpha=0.22, lw=0, zorder=1)
axb.fill_between(w_index, w_t_lo, w_t_hi, color=C_T, alpha=0.22, lw=0, zorder=1)
axb.plot(w_index, w_wt_mean, color=C_WT, lw=1.2, zorder=3)
axb.plot(w_index, w_t_mean, color=C_T, lw=1.2, zorder=3)

ymax_b = float(np.nanmax([w_wt_hi.max(), w_t_hi.max()]))
axb.set_ylim(0, ymax_b * 1.20)
axb.set_xlim(float(w_index.min()), float(w_index.max()))

# α3│β1 divider at the α3-chain Cα count, with region labels in a clear strip
axb.axvline(n_a3_ca, color="k", ls="--", lw=1.3, alpha=0.8, zorder=4)
region_label_y = ymax_b * 1.13
axb.text(
    n_a3_ca * 0.5,
    region_label_y,
    r"$\alpha$3",
    color="#222222",
    fontsize=12,
    fontweight="bold",
    ha="center",
    va="center",
    zorder=5,
)
axb.text(
    n_a3_ca + (float(w_index.max()) - n_a3_ca) * 0.5,
    region_label_y,
    r"$\beta$1",
    color="#222222",
    fontsize=12,
    fontweight="bold",
    ha="center",
    va="center",
    zorder=5,
)

axb.set_ylabel(r"whole-ectodomain C$\alpha$ RMSF ($\AA$)")
axb.set_xlabel(r"ectodomain C$\alpha$ index ($\alpha$3 then $\beta$1)")
axb.grid(True, alpha=0.25)
axb.text(
    -0.085,
    1.04,
    "(b)",
    transform=axb.transAxes,
    fontsize=15,
    fontweight="bold",
    va="bottom",
    ha="left",
)
axb.legend(
    handles=_line_handles() + [ci_handle],
    loc="upper left",
    ncol=1,
    framealpha=0.92,
    borderaxespad=0.6,
)

# Panel (c): ΔRMSF (T658R - wild type)
axc.axhline(0.0, color="k", lw=1.0, zorder=2)
# shade positive (more flexible in mutant)
axc.fill_between(
    dr_resseq,
    0.0,
    drmsf,
    where=(drmsf > 0),
    color=C_T,
    alpha=0.30,
    interpolate=True,
    lw=0,
    zorder=1,
    label="more flexible in T658R",
)
axc.fill_between(
    dr_resseq,
    0.0,
    drmsf,
    where=(drmsf <= 0),
    color=C_WT,
    alpha=0.20,
    interpolate=True,
    lw=0,
    zorder=1,
)
axc.plot(dr_resseq, drmsf, color=C_DELTA, lw=1.1, zorder=3)

# headroom so the 658 annotation sits clear of the trace
dr_top = float(np.nanmax(drmsf))
dr_bot = float(np.nanmin(drmsf))
axc.set_ylim(dr_bot * 1.15, dr_top * 1.45)

# T658R site marker + short annotation (full sentence -> caption)
axc.axvline(T658R_SITE, color="k", ls=":", lw=1.3, alpha=0.85, zorder=4)
axc.plot([T658R_SITE], [dr658], "o", color=C_T, ms=6, mec="k", mew=0.8, zorder=6)
axc.annotate(
    f"658: $\\Delta$ = +{dr658:.2f} $\\AA$",
    xy=(T658R_SITE, dr658),
    xytext=(T658R_SITE + 60, dr_top * 1.25),
    fontsize=10.5,
    fontweight="bold",
    ha="left",
    va="center",
    arrowprops=dict(arrowstyle="->", color="k", lw=1.0),
    zorder=7,
)

axc.set_xlabel(r"$\alpha$3-subunit residue (resSeq)")
axc.set_ylabel(r"$\Delta$RMSF ($\AA$)" + "\n(T658R $-$ WT)")
axc.set_xlim(float(dr_resseq.min()), float(dr_resseq.max()))
axc.grid(True, alpha=0.25)
axc.legend(loc="lower left", framealpha=0.92, borderaxespad=0.6)
axc.text(
    -0.085,
    1.04,
    "(c)",
    transform=axc.transAxes,
    fontsize=15,
    fontweight="bold",
    va="bottom",
    ha="left",
)

fig.align_ylabels([axa, axb, axc])
fig.savefig(f"{OUT_STEM}.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Console summary
print("Figure 5 - α3β1 ectodomain dimer per-residue Cα RMSF")
print(f"  inputs : {DATA_NPZ}")
print(f"           {DATA_JSON}")
print(f"  output: {OUT_STEM}.png")
print(
    "  (panel a = alpha3 SUBUNIT within the dimer; panel b = whole ectodomain "
    "alpha3+beta1 with alpha3|beta1 divider; panel c = delta-RMSF on alpha3)"
)
print(
    f"  wild type (n={n_wt}): alpha3-subunit mean RMSF = {a3_wt:.2f} A, "
    f"whole ectodomain (alpha3+beta1) = {whole_wt:.2f} A"
)
print(
    f"  T658R     (n={n_t}): alpha3-subunit mean RMSF = {a3_t:.2f} A, "
    f"whole ectodomain (alpha3+beta1) = {whole_t:.2f} A"
)
print(
    f"  delta-RMSF at resSeq {T658R_SITE} = {dr658:+.3f} A "
    f"(T658R - wild type; positive = more flexible in mutant)"
)
print(f"  alpha3 n_Ca = {int(d['n_a3_ca'])}; resSeq range {int(resseq.min())}..{int(resseq.max())}")
