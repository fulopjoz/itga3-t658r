"""rmsd.py - 2-panel RMSD figure for the ITGA3 alpha3-beta1 APO ectodomain."""

import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths
ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
DATA = Path(os.environ.get("ITGA3_DATA", ROOT / "output/md")).resolve()
NPZ = DATA / "rmsd.npz"
SUMMARY = DATA / "rmsd_summary.json"
OUTDIR = Path(os.environ.get("ITGA3_FIGDIR", ROOT / "output/figures")).resolve()
OUTDIR.mkdir(parents=True, exist_ok=True)

# Conventions
C_WT = "#0072B2"  # wild type (blue)
C_T = "#D55E00"  # T658R     (vermillion)
WINDOW_NS = 25.0  # analysis window = second half (t >= 25 ns)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "axes.labelsize": 13,
        "axes.titlesize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "axes.linewidth": 1.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
    }
)

# Load data
d = np.load(NPZ)
with open(SUMMARY) as f:
    summ = json.load(f)

t = d["time_ns"]  # (100,)
wt_whole = d["apoWT_whole"]  # (3, 100)
t658_whole = d["apoT_whole"]  # (8, 100)
n_wt = wt_whole.shape[0]
n_t = t658_whole.shape[0]

DOMAINS = ["thigh", "genu", "calf1"]
DOMAIN_LABELS = ["thigh", "genu", "calf-1"]

# second-half (analysis-window) per-replica means, then mean/SD across replicas
win = t >= WINDOW_NS


def arm_domain_stats(prefix, mode="final"):
    """Return (means, sds) over domains.

    mode="final": per-replica final-frame value (matches summary
        domain_rmsd_final_mean_A, e.g. genu 1.578/1.905); bar height.
    mode="window": per-replica second-half mean (sanity / reporting).
    SD is across replicas.
    """
    means, sds = [], []
    for dom in DOMAINS:
        arr = d[f"{prefix}_{dom}"]  # (n_rep, 100)
        if mode == "final":
            per_rep = arr[:, -1]  # final frame per replica
        else:
            per_rep = arr[:, win].mean(axis=1)  # second-half mean per replica
        means.append(per_rep.mean())
        sds.append(per_rep.std(ddof=1) if per_rep.size > 1 else 0.0)
    return np.array(means), np.array(sds)


# bar heights = per-replica final-frame RMSD (matches summary genu 1.58/1.91)
wt_mean, wt_sd = arm_domain_stats("apoWT", mode="final")
t_mean, t_sd = arm_domain_stats("apoT", mode="final")
# second-half-window means kept for the report block
wt_mean_win, wt_sd_win = arm_domain_stats("apoWT", mode="window")
t_mean_win, t_sd_win = arm_domain_stats("apoT", mode="window")

# whole-protein second-half final-RMSD means (for reporting / matches summary)
wt_whole_final = summ["arms"]["apoWT"]["whole_rmsd_final_mean_A"]
t_whole_final = summ["arms"]["apoT"]["whole_rmsd_final_mean_A"]

# Figure
fig, (axA, axB) = plt.subplots(1, 2, figsize=(14, 5.6))

# Panel (a): whole-ectodomain Calpha RMSD vs time
for i in range(n_wt):
    axA.plot(t, wt_whole[i], color=C_WT, lw=0.8, alpha=0.4)
for i in range(n_t):
    axA.plot(t, t658_whole[i], color=C_T, lw=0.8, alpha=0.4)

axA.plot(t, wt_whole.mean(axis=0), color=C_WT, lw=3.0, label=f"wild type (n={n_wt})")
axA.plot(t, t658_whole.mean(axis=0), color=C_T, lw=3.0, label=f"T658R (n={n_t})")

axA.axvline(WINDOW_NS, color="0.35", ls="--", lw=1.3, zorder=1)
ymax = max(wt_whole.max(), t658_whole.max())
axA.set_xlabel("time (ns)")
axA.set_ylabel(r"whole-ectodomain ($\alpha$3+$\beta$1) C$\alpha$ RMSD ($\AA$)")
axA.set_xlim(t.min(), t.max())
axA.set_ylim(0, ymax * 1.16)  # headroom for upper-left legend
axA.grid(True, alpha=0.25)
# Legend upper-left: clear of the rising RMSD traces (which climb toward the
# upper-right) and of the dashed analysis-window line.
axA.legend(loc="upper left", frameon=True, framealpha=0.92, borderaxespad=0.6)
axA.text(
    -0.10,
    1.03,
    "(a)",
    transform=axA.transAxes,
    fontsize=15,
    fontweight="bold",
    va="bottom",
    ha="left",
)

# Tiny "2nd half" tick-label on the dashed analysis-window line (full meaning
# in the caption); placed low and just right of the line, clear of the data.
axA.text(
    WINDOW_NS + 0.8, 0.045 * ymax, "2nd half", color="0.35", fontsize=9, ha="left", va="bottom"
)

# Panel (b): per-domain alpha3 RMSD grouped bar
x = np.arange(len(DOMAINS))
w = 0.36
bWT = axB.bar(
    x - w / 2,
    wt_mean,
    w,
    yerr=wt_sd,
    capsize=4,
    color=C_WT,
    edgecolor="black",
    linewidth=0.7,
    error_kw=dict(lw=1.1),
    label=f"wild type (n={n_wt})",
)
bT = axB.bar(
    x + w / 2,
    t_mean,
    w,
    yerr=t_sd,
    capsize=4,
    color=C_T,
    edgecolor="black",
    linewidth=0.7,
    error_kw=dict(lw=1.1),
    label=f"T658R (n={n_t})",
)

axB.set_xticks(x)
axB.set_xticklabels(DOMAIN_LABELS)
axB.set_xlim(-0.6, len(DOMAINS) - 0.4)
axB.set_ylabel(r"$\alpha$3 per-domain C$\alpha$ RMSD ($\AA$), final frame")
top_bar = max((t_mean + t_sd).max(), (wt_mean + wt_sd).max())
axB.set_ylim(0, top_bar * 1.55)  # headroom for the genu annotation
axB.grid(True, axis="y", alpha=0.25)
axB.legend(loc="upper left", frameon=True, framealpha=0.92, borderaxespad=0.6)
axB.text(
    -0.13,
    1.03,
    "(b)",
    transform=axB.transAxes,
    fontsize=15,
    fontweight="bold",
    va="bottom",
    ha="left",
)

# short genu callout (full interpretation goes in the caption); place the text
# centred over the genu group, well above the bars, with an arrow to the T658R
# bar top. Kept clear of the upper-left legend.
genu_idx = DOMAINS.index("genu")
genu_top = max(t_mean[genu_idx] + t_sd[genu_idx], wt_mean[genu_idx] + wt_sd[genu_idx])
axB.annotate(
    f"genu: {t_mean[genu_idx]:.2f} vs {wt_mean[genu_idx]:.2f} $\\AA$",
    xy=(genu_idx + w / 2, t_mean[genu_idx] + t_sd[genu_idx]),
    xytext=(genu_idx, top_bar * 1.42),
    fontsize=10,
    fontweight="bold",
    ha="center",
    va="center",
    color="0.15",
    arrowprops=dict(arrowstyle="->", color="0.25", lw=1.2),
)

fig.tight_layout(w_pad=3.0)

png = OUTDIR / "fig4_rmsd.png"
fig.savefig(png, dpi=300, bbox_inches="tight")
plt.close(fig)

# Report
print("=== rmsd.py ===")
print(f"apoWT (wild type) n={n_wt}   apoT (T658R) n={n_t}")
print("panel (a) = whole ectodomain (alpha3+beta1); panel (b) = alpha3 per-domain")
print(
    f"whole-ectodomain final-RMSD mean (summary): "
    f"WT={wt_whole_final:.3f}  T658R={t_whole_final:.3f} A"
)
print("per-domain alpha3 RMSD (FINAL-FRAME mean +/- SD across replicas) [bars]:")
for j, lab in enumerate(DOMAIN_LABELS):
    print(
        f"  {lab:>7}: WT={wt_mean[j]:.3f}+/-{wt_sd[j]:.3f}   "
        f"T658R={t_mean[j]:.3f}+/-{t_sd[j]:.3f} A"
    )
print("per-domain alpha3 RMSD (2nd-half window mean +/- SD) [sanity]:")
for j, lab in enumerate(DOMAIN_LABELS):
    print(
        f"  {lab:>7}: WT={wt_mean_win[j]:.3f}+/-{wt_sd_win[j]:.3f}   "
        f"T658R={t_mean_win[j]:.3f}+/-{t_sd_win[j]:.3f} A"
    )
print(
    "genu (final-frame mean, summary): "
    f"WT={summ['arms']['apoWT']['domain_rmsd_final_mean_A']['genu']:.3f}  "
    f"T658R={summ['arms']['apoT']['domain_rmsd_final_mean_A']['genu']:.3f} A"
)
print(f"saved: {png}")
