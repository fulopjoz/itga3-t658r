"""Cα RMSD-vs-time for the ITGA3 α3β1 apo ectodomain MD ensemble (apo-WT vs apo-T658R)."""

from __future__ import annotations

import json
import sys

import mdtraj as md
import numpy as np

from itga3.analysis import common as A

# α3 domains, in the order we store them
DOMAINS = {"thigh": A.THIGH, "genu": A.GENU, "calf1": A.CALF1}
PLATEAU_TOL_A = 0.5  # "changes by < ~0.5 Å over the rest of the window"


def rmsd_curves(top, reps, ref_frame):
    """Return dict track -> (n_reps, n_frames) Å RMSD-vs-time vs `ref_frame`.

    Tracks: whole, a3, thigh, genu, calf1. RMSD computed with mdtraj's own optimal
    alignment over each atom set (md.rmsd superposes on `atom_indices`)."""
    idx = {
        "whole": A.ca_whole(top),
        "a3": A.ca_chainA(top),
    }
    for name, (lo, hi) in DOMAINS.items():
        idx[name] = A.ca_resrange(top, lo, hi)
    out = {}
    for track, ai in idx.items():
        out[track] = np.array(
            [md.rmsd(tr, ref_frame, atom_indices=ai) * 10.0 for _, tr in reps]
        )  # (n_reps, n_frames), Å
    return out, {k: len(v) for k, v in idx.items()}


def plateau_ns(mean_curve, dt_ns=A.DT_NS, tol=PLATEAU_TOL_A):
    """First time t* (ns) such that, over frames at/after t*, the mean RMSD stays within
    `tol` Å of its value at t* (i.e. range over the remainder < tol). Returns t* in ns.
    If no such point before the last frame, returns the last frame's time."""
    n = len(mean_curve)
    for i in range(n):
        rest = mean_curve[i:]
        if rest.max() - rest.min() < tol:
            return float(i * dt_ns)
    return float((n - 1) * dt_ns)


def main():
    print(
        f"[an_rmsd] {A.DATE}  window={A.NWIN} frames @ {A.DT_NS} ns/frame "
        f"({A.NWIN * A.DT_NS:.0f} ns)  outdir={A.OUTDIR}"
    )

    npz = {}
    summary = {
        "date": A.DATE,
        "window_ns": A.NWIN * A.DT_NS,
        "reference": "first frame of replica 1 (per arm)",
        "plateau_tol_A": PLATEAU_TOL_A,
        "arms": {},
    }
    time_axis = None

    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        if not reps:
            raise RuntimeError(f"{arm}: no replicas with >= {A.NWIN} frames")
        ref_frame = reps[0][1][0]  # first frame of replica 1 (this arm)
        curves, n_ca = rmsd_curves(top, reps, ref_frame)

        n_frames = curves["whole"].shape[1]
        t = np.arange(n_frames) * A.DT_NS
        if time_axis is None:
            time_axis = t

        # whole-protein mean curve over reps -> plateau estimate
        whole_mean = curves["whole"].mean(0)
        plat = plateau_ns(whole_mean)

        # store arrays: <arm>_<track>  shape (n_reps, n_frames)
        for track, arr in curves.items():
            npz[f"{arm}_{track}"] = arr

        rep_names = [name for name, _ in reps]
        whole_final = curves["whole"][:, -1]
        arm_rec = {
            "n_reps": len(reps),
            "rep_names": rep_names,
            "n_ca": n_ca,
            "whole_rmsd_final_mean_A": round(float(whole_final.mean()), 3),
            "whole_rmsd_final_per_rep_A": [round(float(x), 3) for x in whole_final],
            "domain_rmsd_final_mean_A": {
                "a3": round(float(curves["a3"][:, -1].mean()), 3),
                **{d: round(float(curves[d][:, -1].mean()), 3) for d in DOMAINS},
            },
            "plateau_ns": round(plat, 2),
        }
        summary["arms"][arm] = arm_rec
        print(
            f"[{arm}] n_reps={len(reps)} reps={rep_names} nCA_whole={n_ca['whole']} "
            f"a3={n_ca['a3']}  whole final RMSD mean={whole_final.mean():.2f} Å "
            f"per-rep={[round(float(x), 2) for x in whole_final]}"
        )
        print(
            f"        domain finals (Å): a3={arm_rec['domain_rmsd_final_mean_A']['a3']} "
            f"thigh={arm_rec['domain_rmsd_final_mean_A']['thigh']} "
            f"genu={arm_rec['domain_rmsd_final_mean_A']['genu']} "
            f"calf1={arm_rec['domain_rmsd_final_mean_A']['calf1']}  plateau={plat:.1f} ns"
        )

    npz["time_ns"] = time_axis
    np.savez(A.OUTDIR / "rmsd.npz", **npz)
    (A.OUTDIR / "rmsd_summary.json").write_text(json.dumps(summary, indent=2))

    # cross-check gate vs ecto50_flexibility_summary
    TARGETS = {"apoWT": 7.96, "apoT": 8.83}
    TOL = 0.3

    failed = [
        (a, summary["arms"][a]["whole_rmsd_final_mean_A"], t)
        for a, t in TARGETS.items()
        if abs(summary["arms"][a]["whole_rmsd_final_mean_A"] - t) > TOL
    ]
    for a, v, t in failed:
        print(f"  CHECK FAILED: {a} final RMSD = {v:.2f} A, expected {t} +/- {TOL}")
    print("wrote rmsd.npz, rmsd_summary.json")
    return not failed


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
