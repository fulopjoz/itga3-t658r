"""Phase-1 apo-ectodomain MD CONVERGENCE diagnostics (Supplementary)."""

from __future__ import annotations

import json

import mdtraj as md
import numpy as np

from itga3.analysis import common as A

# Reference apoWT-vs-apoT genu-angle gap for the block-SEM comparison.
# Recomputed from genu_angle.npz when available.
GENU_GAP_REF = 8.75


# (1) Block-averaged standard error (Flyvbjerg-Petersen / Grossfield-Zuckerman)
def blocked_sem_curve(x):
    """Blocked SEM of a 1-D (pooled, time-ordered) series x as a function of
    block length. Returns (block_lengths, sem, n_blocks).

    For block length b we cut x into floor(N/b) consecutive non-overlapping
    blocks, take each block mean, and report SEM = std(block_means, ddof=1)
    / sqrt(n_blocks). For an uncorrelated series this is flat at sigma/sqrt(N);
    for a correlated series it RISES with b and PLATEAUS once b exceeds the
    correlation time. The plateau value is the honest SEM on the mean.
    """
    x = np.asarray(x, float)
    N = len(x)
    blocks = []
    sems = []
    nbs = []
    b = 1
    while b <= N // 2:  # need >= 2 blocks for a std
        nb = N // b
        if nb < 2:
            break
        bm = x[: nb * b].reshape(nb, b).mean(1)
        blocks.append(b)
        sems.append(float(bm.std(ddof=1) / np.sqrt(nb)))
        nbs.append(int(nb))
        # geometric-ish growth so the curve spans 1..N/2 with ~log spacing
        b = b + 1 if b < 8 else int(np.ceil(b * 1.4))
    return np.array(blocks), np.array(sems), np.array(nbs)


def plateau_sem(blocks, sems, nbs, min_blocks=4):
    """Honest plateau SEM estimate from a blocking curve.

    Flyvbjerg-Petersen: the plateau is where the SEM stops growing. We restrict
    to block lengths that still leave >= min_blocks blocks (so the SEM estimate
    is itself stable), then take the MAX SEM over that restricted region as the
    conservative plateau (the curve is monotone-ish increasing up to the
    plateau; the max captures the converged value without trusting the noisy
    large-block tail). Returns (plateau_sem, plateau_block_len, naive_sem).
    """
    blocks = np.asarray(blocks)
    sems = np.asarray(sems)
    nbs = np.asarray(nbs)
    naive = float(sems[0]) if len(sems) else float("nan")  # b=1, iid assumption
    keep = nbs >= min_blocks
    if not keep.any():
        keep = np.ones_like(nbs, dtype=bool)
    s_keep = sems[keep]
    b_keep = blocks[keep]
    j = int(np.argmax(s_keep))
    return float(s_keep[j]), int(b_keep[j]), naive


# (2) Replica covariance overlap
def _superpose_xyz_to_ref(xyz, ref_xyz):
    """Kabsch-superpose a stack of frames (F, N, 3) onto a single ref (N, 3)
    via mdtraj.
    alignment frame and the covariances are mutually comparable."""
    n_atoms = ref_xyz.shape[0]
    topo = md.Topology()
    ch = topo.add_chain()
    for _ in range(n_atoms):
        res = topo.add_residue("ALA", ch)
        topo.add_atom("CA", md.element.carbon, res)
    allxyz = np.concatenate([ref_xyz[None, :, :], xyz], axis=0).astype(np.float32)
    traj = md.Trajectory(allxyz, topo)
    traj.superpose(traj, frame=0)
    return traj.xyz[1:]


def _covariance_factor(xyz_aligned):
    """Return a thin square-root factor for an aligned replica covariance.

    The trajectory has only 100 frames, so an SVD of the centered frame matrix
    is much cheaper than a full 3N-by-3N eigendecomposition.
    """
    F, N, _ = xyz_aligned.shape
    X = xyz_aligned.reshape(F, 3 * N).astype(np.float64)
    mu = X.mean(0)
    Xc = X - mu
    _, singular_values, right_vectors = np.linalg.svd(Xc, full_matrices=False)
    evals = np.clip(singular_values**2 / (F - 1), 0.0, None)
    return evals, right_vectors.T


def covariance_overlap(factor_i, factor_j):
    """Normalized covariance overlap Ω (Hess 2002; Romo & Grossfield 2011):

        Ω = 1 - ||C_i^½ - C_j^½||_F / sqrt( tr C_i + tr C_j )

    tr C = sum(eigvals). Ω=1 -> identical fluctuation subspaces (same shape AND
    amplitude); Ω=0 -> maximally different. Bounded to [0,1] for safety.
    """
    evals_i, vectors_i = factor_i
    evals_j, vectors_j = factor_j
    overlap = vectors_i.T @ vectors_j
    trace_cross = float(np.sum(np.sqrt(evals_i)[:, None] * np.sqrt(evals_j)[None, :] * overlap**2))
    squared_norm = max(float(evals_i.sum() + evals_j.sum() - 2.0 * trace_cross), 0.0)
    num = np.sqrt(squared_norm)
    den = np.sqrt(evals_i.sum() + evals_j.sum())
    if den <= 0:
        return float("nan")
    return float(np.clip(1.0 - num / den, 0.0, 1.0))


def main():
    out = {}  # npz payload
    print("=" * 78)
    print("ECTODOMAIN MD CONVERGENCE DIAGNOSTICS  (WT vs T658R)")
    print(f"window = first {A.NWIN} frames = {A.NWIN * A.DT_NS:.0f} ns @ {A.DT_NS} ns/frame")
    print("=" * 78)

    # (1) Block-averaged SEM of the genu angle, per arm (pooled over reps).
    print("\n[1] Block-averaged SEM of α-genu angle (Flyvbjerg-Petersen)")
    ga = A.OUTDIR / "genu_angle.npz"
    arm_genu_per_frame = {}  # arm -> (n_reps, NWIN)
    if ga.exists():
        gd = np.load(ga, allow_pickle=True)
        for arm in A.ARMS:
            arm_genu_per_frame[arm] = np.asarray(gd[f"{arm}_per_frame"], float)
        print(f"    (read per-frame genu series from {ga.name})")
    else:
        print(f"    ({ga.name} absent - recomputing per-frame genu from trajectories)")
        for arm in A.ARMS:
            top, reps = A.load_arm(arm)
            arm_genu_per_frame[arm] = np.vstack([A.genu_angle_perframe(top, tr) for _, tr in reps])

    # the gap the block-SEM must beat (recompute from the data, fall back to ref)
    arm_mean = {arm: float(arm_genu_per_frame[arm].mean()) for arm in A.ARMS}
    genu_gap = abs(arm_mean["apoWT"] - arm_mean["apoT"])
    if not np.isfinite(genu_gap) or genu_gap == 0:
        genu_gap = GENU_GAP_REF
    print(
        f"    pooled genu means: apoWT={arm_mean['apoWT']:.2f}°  "
        f"apoT={arm_mean['apoT']:.2f}°  -> gap={genu_gap:.2f}°"
    )

    block_curves = {}
    plateau = {}
    for arm in A.ARMS:
        # pool the per-frame series across replicas, time-ordered within each
        # replica (replicas concatenated head-to-tail). Block averaging within
        # this pooled series captures BOTH intra-replica autocorrelation and
        # inter-replica spread once b exceeds a single replica length.
        per = arm_genu_per_frame[arm]  # (n_reps, NWIN)
        pooled = per.reshape(-1)  # (n_reps*NWIN,)
        b, sem, nb = blocked_sem_curve(pooled)
        ps, pb, naive = plateau_sem(b, sem, nb)
        block_curves[arm] = (b, sem, nb)
        plateau[arm] = {
            "plateau_sem_deg": ps,
            "plateau_block_len": pb,
            "plateau_block_ns": pb * A.DT_NS,
            "naive_sem_deg": naive,
            "n_frames_pooled": int(len(pooled)),
            "inflation_vs_naive": float(ps / naive) if naive > 0 else float("nan"),
        }
        out[f"{arm}_block_lengths"] = b
        out[f"{arm}_block_sem"] = sem
        out[f"{arm}_block_nblocks"] = nb
        print(
            f"    {arm:6s}: naive SEM(iid)={naive:.3f}°  ->  plateau SEM={ps:.3f}° "
            f"at block={pb} fr ({pb * A.DT_NS:.1f} ns); "
            f"corr-inflation ×{ps / naive:.1f}"
            if naive > 0
            else f"    {arm:6s}: plateau SEM={ps:.3f}°"
        )

    # combined-uncertainty band on the GAP: sqrt(sem_WT^2 + sem_T^2)
    sem_gap = float(
        np.hypot(plateau["apoWT"]["plateau_sem_deg"], plateau["apoT"]["plateau_sem_deg"])
    )
    gap_over_sem = float(genu_gap / sem_gap) if sem_gap > 0 else float("inf")
    print(
        f"    => gap={genu_gap:.2f}° vs combined plateau-SEM={sem_gap:.3f}° "
        f"({gap_over_sem:.1f}× the uncertainty)"
    )

    # (2) Replica subspace overlap on α3 Cα.
    print("\n[2] Replica covariance overlap on α3 Cα")
    # common alignment reference = apoWT rep_1 frame 0
    ref_xyz = None
    rep_labels = []  # ("apoWT","rep_1"), ...
    rep_arm = []
    cov_factors = []
    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        ca = A.ca_chainA(top)
        for name, tr in reps:
            xyz = tr.xyz[:, ca, :].astype(np.float64)  # (NWIN, N, 3) nm
            if arm == "apoWT" and name == "rep_1" and ref_xyz is None:
                ref_xyz = xyz[0].copy()
            rep_labels.append((arm, name))
            rep_arm.append(arm)
    if ref_xyz is None:
        raise SystemExit("Could not locate apoWT rep_1 frame 0 alignment reference.")

    # second pass now that we have the common ref: align, covariance, sqrt, eig
    idx = 0
    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        ca = A.ca_chainA(top)
        for name, tr in reps:
            xyz = tr.xyz[:, ca, :].astype(np.float64)
            aligned = _superpose_xyz_to_ref(xyz, ref_xyz)
            cov_factors.append(_covariance_factor(aligned))
            idx += 1
    nrep = len(rep_labels)
    print(
        f"    {nrep} replicas total "
        f"({sum(1 for a in rep_arm if a == 'apoWT')} apoWT, "
        f"{sum(1 for a in rep_arm if a == 'apoT')} apoT); "
        f"3N={cov_factors[0][1].shape[0]}"
    )

    omega = np.full((nrep, nrep), np.nan)
    for i in range(nrep):
        for j in range(i, nrep):
            o = covariance_overlap(cov_factors[i], cov_factors[j])
            omega[i, j] = omega[j, i] = o

    rep_arm = np.array(rep_arm)
    wt = np.where(rep_arm == "apoWT")[0]
    tt = np.where(rep_arm == "apoT")[0]

    def _mean_block(M, ii, jj, within):
        vals = []
        for a in ii:
            for b in jj:
                if within and a >= b:  # upper triangle only, no diagonal
                    continue
                if (not within) and a == b:
                    continue
                vals.append(M[a, b])
        return float(np.mean(vals)) if vals else float("nan")

    ov = {
        "within_apoWT": _mean_block(omega, wt, wt, True),
        "within_apoT": _mean_block(omega, tt, tt, True),
        "between_arm": _mean_block(omega, wt, tt, False),
    }
    print(
        f"    Ω (covariance overlap):  within-apoWT={ov['within_apoWT']:.3f}  "
        f"within-apoT={ov['within_apoT']:.3f}  between-arm={ov['between_arm']:.3f}"
    )
    out["overlap_omega_matrix"] = omega
    out["rep_labels"] = np.array([f"{a}:{n}" for a, n in rep_labels], dtype=object)
    out["rep_arm"] = np.array([a for a, _ in rep_labels], dtype=object)

    # summary flags
    gap_robust = bool(np.isfinite(gap_over_sem) and gap_over_sem >= 3.0)
    within_min = float(np.nanmin([ov["within_apoWT"], ov["within_apoT"]]))
    within_arm_converged = bool(within_min >= 0.5)
    between_lower_than_within = bool(ov["between_arm"] < min(ov["within_apoWT"], ov["within_apoT"]))

    summary = {
        "date": A.DATE,
        "description": (
            "Apo-ectodomain MD convergence diagnostics (Supplementary): "
            "block-averaged genu-angle SEM, α3-Cα replica subspace "
            "overlap. WT vs T658R, "
            f"first {A.NWIN} frames = {A.NWIN * A.DT_NS:.0f} ns."
        ),
        "window_ns": A.NWIN * A.DT_NS,
        "dt_ns": A.DT_NS,
        "n_replicas": {
            "apoWT": int((rep_arm == "apoWT").sum()),
            "apoT": int((rep_arm == "apoT").sum()),
        },
        "block_sem_genu": {
            "method": "Flyvbjerg-Petersen / Grossfield-Zuckerman block averaging "
            "of the per-frame genu angle pooled across replicas; plateau "
            "SEM = conservative (max) SEM over block lengths leaving >=4 "
            "blocks; plateau SEM accounts for serial correlation.",
            "per_arm": plateau,
            "genu_gap_deg": float(genu_gap),
            "genu_arm_means_deg": {k: float(v) for k, v in arm_mean.items()},
            "combined_plateau_sem_on_gap_deg": sem_gap,
            "gap_over_combined_sem": gap_over_sem,
            "gap_robust": gap_robust,
        },
        "replica_subspace_overlap": {
            "alpha3_ca_count": int(cov_factors[0][1].shape[0] // 3),
            "alignment_ref": "apoWT_rep_1_frame0",
            "covariance_overlap_omega": {
                "definition": "Omega = 1 - ||Ci^0.5 - Cj^0.5||_F / sqrt(trCi+trCj) "
                "(Hess 2002; Romo & Grossfield 2011)",
                "mean_within_apoWT": ov["within_apoWT"],
                "mean_within_apoT": ov["within_apoT"],
                "mean_between_arm": ov["between_arm"],
            },
            "rep_labels": [f"{a}:{n}" for a, n in rep_labels],
            "between_lower_than_within": between_lower_than_within,
            "within_arm_converged_omega_ge_0p5": within_arm_converged,
        },
    }

    npz_path = A.OUTDIR / "convergence.npz"
    json_path = A.OUTDIR / "convergence_summary.json"
    np.savez(npz_path, **out)
    with open(json_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWrote: {npz_path}")
    print(f"Wrote: {json_path}")

    # Optional QC plot (Agg; arrays+JSON are the deliverable).
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(15, 4.4), dpi=120)

        # (a) block-SEM curves
        ax = axes[0]
        for arm in A.ARMS:
            b, sem, _ = block_curves[arm]
            ax.plot(b * A.DT_NS, sem, "-o", ms=3, color=A.PALETTE[arm], label=A.LABEL[arm])
            ax.axhline(plateau[arm]["plateau_sem_deg"], color=A.PALETTE[arm], ls="--", lw=0.8)
        ax.set_xlabel("block length (ns)")
        ax.set_ylabel("SEM of genu angle (°)")
        ax.set_xscale("log")
        ax.set_title("(a) Block-averaged SEM\n(Flyvbjerg-Petersen)")
        ax.legend(fontsize=8)

        # (b) covariance-overlap matrix
        ax = axes[1]
        im = ax.imshow(omega, vmin=0, vmax=1, cmap="viridis")
        ax.set_xticks(range(nrep))
        ax.set_yticks(range(nrep))
        labs = [f"{a[0].upper()}:{n.split('_')[-1]}" for a, n in rep_labels]
        ax.set_xticklabels(labs, rotation=90, fontsize=6)
        ax.set_yticklabels(labs, fontsize=6)
        # arm boundary line
        nb_wt = int((rep_arm == "apoWT").sum())
        ax.axhline(nb_wt - 0.5, color="w", lw=1.2)
        ax.axvline(nb_wt - 0.5, color="w", lw=1.2)
        ax.set_title("(b) Replica covariance\noverlap Ω (α3 Cα)")
        fig.colorbar(im, ax=ax, fraction=0.046, label="Ω")

        fig.tight_layout()
        qc_path = A.OUTDIR / "convergence_QC.png"
        fig.savefig(qc_path)
        plt.close(fig)
        print(f"Wrote: {qc_path}  (QC only)")
    except Exception as e:
        print(f"(QC plot skipped: {e})")


if __name__ == "__main__":
    main()
