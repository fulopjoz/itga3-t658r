"""Figure 7 - MECHANISM: how residue 658 remodels local contacts in the"""

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Paths
ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
DATA = Path(os.environ.get("ITGA3_DATA", ROOT / "output/md")).resolve()
DATA_NPZ = DATA / "contacts.npz"
DATA_JSON = DATA / "contacts_summary.json"
OUT_DIR = Path(os.environ.get("ITGA3_FIGDIR", ROOT / "output/figures")).resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_STEM = OUT_DIR / "fig8_mechanism"

T658R_SITE = 658

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 12,
        "axes.labelsize": 14,
        "axes.titlesize": 15,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.linewidth": 1.0,
        "savefig.dpi": 300,
        "figure.dpi": 300,
    }
)

# Load data
d = np.load(DATA_NPZ, allow_pickle=True)
summary = json.loads(DATA_JSON.read_text())

res_axis = d["res_axis"].astype(int)  # 580..760 (181)
diff = d["contact_diff_T_minus_WT"].astype(float)  # apoT - apoWT, 181x181
region_lo = int(d["region_lo"])
region_hi = int(d["region_hi"])
n_wt = int(summary["n_reps"]["apoWT"])  # 3
n_t = int(summary["n_reps"]["apoT"])  # 8
verdict = summary["residue_658_verdict"]

# Figure - single panel: contact-difference heatmap
fig = plt.figure(figsize=(7.6, 6.6))
axa = fig.add_subplot(1, 1, 1)

# Diverging RdBu_r centred at 0 (vmin=-vmax, vmax=+vmax) so zero = white.
vmax = float(np.nanmax(np.abs(diff)))
extent = [res_axis.min(), res_axis.max(), res_axis.min(), res_axis.max()]
im = axa.imshow(
    diff,
    origin="lower",
    extent=extent,
    cmap="RdBu_r",
    vmin=-vmax,
    vmax=vmax,
    aspect="equal",
    interpolation="nearest",
)
# residue-658 guide lines + readable label tucked in the top-left corner.
axa.axvline(T658R_SITE, color="k", ls=":", lw=1.1, alpha=0.75)
axa.axhline(T658R_SITE, color="k", ls=":", lw=1.1, alpha=0.75)
axa.text(
    0.035,
    0.965,
    "residue 658",
    transform=axa.transAxes,
    color="k",
    fontsize=11,
    fontweight="bold",
    va="top",
    ha="left",
    bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="0.6", alpha=0.9),
)

axa.set_xlabel("$\\alpha$3 residue (resSeq)", fontsize=14)
axa.set_ylabel("$\\alpha$3 residue (resSeq)", fontsize=14)
ticks = [580, 600, 620, 640, 660, 680, 700, 720, 740, 760]
axa.set_xticks(ticks)
axa.set_yticks(ticks)
axa.tick_params(axis="both", labelsize=11)
axa.set_xticklabels(ticks, rotation=45, ha="right")

# Symmetric diverging colourbar with explicit zero tick (centred at 0).
cbar = fig.colorbar(im, ax=axa, fraction=0.046, pad=0.03)
cbar.set_label("$\\Delta$ contact frequency\n(apoT − apoWT)", fontsize=12)
cbar.set_ticks([-vmax, -vmax / 2, 0.0, vmax / 2, vmax])
cbar.ax.tick_params(labelsize=10)

fig.savefig(f"{OUT_STEM}.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# Console summary
print("Figure 7 - ectodomain residue-658 mechanism (single-panel map)")
print(f"  inputs : {DATA_NPZ}")
print(f"           {DATA_JSON}")
print(f"  output: {OUT_STEM}.png")
print(f"  region : alpha3 resSeq {region_lo}..{region_hi} ({len(res_axis)} residues)")
print(f"  n_reps : apoWT={n_wt}, apoT={n_t}")
print(f"  contact-diff heatmap: |max| Delta-freq = {vmax:.3f} (apoT - apoWT); RdBu_r centred at 0")
print(f"  VERDICT: {verdict}")
