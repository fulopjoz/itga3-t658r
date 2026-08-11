"""Analyze the α-genu hinge angle in WT and T658R ectodomain trajectories."""

from __future__ import annotations

import json

import numpy as np

from itga3.analysis import common as A

# second-half window for statistics (matches reference: frames NWIN//2 : NWIN)
HALF = A.NWIN // 2  # 50


def main():
    time_ns = np.arange(A.NWIN) * A.DT_NS  # 0, 0.5, ..., 49.5 ns

    npz = {"time_ns": time_ns}
    summary = {}
    arm_half_means = {}  # arm -> np.array of per-rep second-half means
    arm_pooled_half = {}  # arm -> pooled second-half values (all reps concatenated)

    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        rep_names = [name for name, _ in reps]

        per_frame = []  # list of (NWIN,) per-rep full time series
        half_means = []  # per-rep mean over frames 50:100
        pooled_half = []  # all second-half values, all reps

        for _, tr in reps:
            ang = np.asarray(A.genu_angle_perframe(top, tr), float)  # (NWIN,)
            per_frame.append(ang)
            half = ang[HALF : A.NWIN]
            half_means.append(float(half.mean()))
            pooled_half.append(half)

        per_frame_arr = np.asarray(per_frame, float)  # (n_reps, NWIN)
        half_means_arr = np.asarray(half_means, float)  # (n_reps,)
        pooled_half_arr = np.concatenate(pooled_half) if pooled_half else np.array([])

        arm_half_means[arm] = half_means_arr
        arm_pooled_half[arm] = pooled_half_arr

        # save arrays (per-frame is rectangular: all reps have NWIN frames)
        npz[f"{arm}_per_frame"] = per_frame_arr
        npz[f"{arm}_rep_names"] = np.array(rep_names, dtype=object)
        npz[f"{arm}_half_means"] = half_means_arr
        npz[f"{arm}_pooled_half"] = pooled_half_arr

        mean, lo, hi = A.boot_ci(half_means_arr)
        summary[arm] = {
            "mean": mean,
            "ci_low": lo,
            "ci_high": hi,
            "n_reps": int(len(half_means_arr)),
            "per_rep_means": [float(v) for v in half_means_arr],
        }
        print(
            f"{arm}: n={len(reps)}  half-means={[round(v, 1) for v in half_means_arr]}  "
            f"mean={mean:.1f}  CI=[{lo:.1f},{hi:.1f}]"
        )

    # effect size + permutation p over per-replica second-half means
    g = A.hedges_g(arm_half_means["apoT"], arm_half_means["apoWT"])
    p, extreme, enumerated = A.exact_perm_test(arm_half_means["apoT"], arm_half_means["apoWT"])
    summary["hedges_g_apoT_vs_apoWT"] = g
    summary["perm_p"] = p
    summary["permutation_test"] = {
        "method": "exact exhaustive label permutation; absolute difference in means",
        "extreme_assignments": extreme,
        "enumerated_assignments": enumerated,
    }
    print(f"\nHedges' g (apoT - apoWT) = {g:.3f}   perm p = {p:.4f}")

    # write outputs
    npz_path = A.OUTDIR / "genu_angle.npz"
    json_path = A.OUTDIR / "genu_angle_summary.json"
    np.savez(npz_path, **npz)
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    # cross-check gate

    print(f"\nWrote: {npz_path}")
    print(f"Wrote: {json_path}")

    # optional QC sanity plot (Agg; arrays+JSON are the deliverable)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=120)
        t = npz["time_ns"]
        for arm in A.ARMS:
            col = A.PALETTE[arm]
            for i, ts in enumerate(npz[f"{arm}_per_frame"]):
                ax.plot(
                    t, ts, color=col, alpha=0.35, lw=0.8, label=A.LABEL[arm] if i == 0 else None
                )
        ax.axvspan(
            HALF * A.DT_NS,
            (A.NWIN - 1) * A.DT_NS,
            color="0.85",
            alpha=0.4,
            zorder=0,
            label="stats window (50:100)",
        )
        ax.set_xlabel("time (ns)")
        ax.set_ylabel("α-genu hinge angle (deg)")
        ax.set_title("apo-ectodomain α-genu hinge angle (QC)")
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        qc_path = A.OUTDIR / "genu_angle_QC.png"
        fig.savefig(qc_path)
        plt.close(fig)
        print(f"Wrote: {qc_path}  (QC only)")
    except Exception as e:  # plotting is non-essential
        print(f"(QC plot skipped: {e})")

    # Values reported in the manuscript; a mismatch means the inputs are wrong.
    checks = [
        ("apoWT mean", summary["apoWT"]["mean"], 139.1, 0.2),
        ("apoT mean", summary["apoT"]["mean"], 130.3, 0.2),
        ("Hedges g", summary["hedges_g_apoT_vs_apoWT"], -3.23, 0.05),
    ]
    failed = [(n, v, t, d) for n, v, t, d in checks if abs(v - t) > d]
    for n, v, t, d in failed:
        print(f"  CHECK FAILED: {n} = {v:.3f}, expected {t} +/- {d}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
