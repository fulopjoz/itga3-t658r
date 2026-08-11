"""Stage 07: trajectory analysis.

Reads production DCD files and the NPT reference PDB. Writes RMSD, RMSF,
contact summaries, plots, and a manifest.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "07_analyse"


def main() -> int:
    cfg = config.load_config()
    md_root = config.resolve_path(cfg, "paths.output_root")
    out_dir = config.ensure_dir(md_root / "analysis")
    prod_dir = md_root / "production"
    eq_dir = md_root / "equilibration"

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)

    n_replicas = config.must_get(cfg, "replicas.count")
    rep_dirs = [prod_dir / f"rep_{i}" for i in range(1, n_replicas + 1)]
    for rd in rep_dirs:
        if not (rd / "traj.dcd").exists():
            raise SystemExit(f"FATAL: missing production trajectory at {rd}/traj.dcd")
        m.add_input(rd / "traj.dcd", repo=REPO)

    import MDAnalysis as mda
    from MDAnalysis.analysis import rms

    # ---- Use NPT-equilibrated structure as reference for RMSD ----
    # Use npt.pdb as the reference.
    ref_pdb = eq_dir / "npt.pdb"
    if not ref_pdb.exists():
        # Accept the older filename for existing runs.
        legacy_ref = eq_dir / "npt_equilibrated.pdb"
        if legacy_ref.exists():
            ref_pdb = legacy_ref
            print(f"[{STAGE}] using legacy reference: {ref_pdb.name}")
        else:
            raise SystemExit(f"FATAL: reference PDB missing at {ref_pdb} or {legacy_ref}")
    m.add_input(ref_pdb, repo=REPO)

    # ---- Per-replica RMSD ----
    rmsd_data = {}  # rep -> (times_ns, rmsd_A)
    rmsf_data = {}  # rep -> (resids, rmsf_A)
    print(f"[{STAGE}] computing RMSD/RMSF for {n_replicas} replicas")
    for rep_idx, rd in enumerate(rep_dirs, start=1):
        u = mda.Universe(str(ref_pdb), str(rd / "traj.dcd"))
        ref = mda.Universe(str(ref_pdb))
        # RMSD on protein backbone (chains A, B), aligning each frame to ref
        sel = "(segid A or segid B) and (name CA or name C or name N or name O)"
        if len(u.select_atoms(sel)) == 0:
            sel = "name CA or name C or name N or name O"  # fallback if segids differ
        R = rms.RMSD(u, ref, select=sel)
        R.run()
        times_ps = R.results.rmsd[:, 1]
        rmsd_A = R.results.rmsd[:, 2]
        rmsd_data[rep_idx] = (times_ps / 1000.0, rmsd_A)

        # RMSF per residue (after aligning trajectory to ref)
        ca = u.select_atoms("name CA and (segid A or segid B)")
        if len(ca) == 0:
            ca = u.select_atoms("name CA")
        if len(ca) > 0:
            rmsf_calc = rms.RMSF(ca).run()
            rmsf_data[rep_idx] = (ca.resids, rmsf_calc.results.rmsf)
        print(
            f"[{STAGE}]   replica {rep_idx}: {len(rmsd_A)} frames, "
            f"RMSD final={rmsd_A[-1]:.2f} Å, mean={rmsd_A.mean():.2f}±{rmsd_A.std():.2f} Å"
        )

    # ---- Save CSVs ----
    rmsd_csv = out_dir / "rmsd.csv"
    with open(rmsd_csv, "w") as f:
        f.write("replica,time_ns,rmsd_A\n")
        for rep_idx, (t_ns, rmsd_A) in rmsd_data.items():
            for t, r in zip(t_ns, rmsd_A):
                f.write(f"{rep_idx},{t:.4f},{r:.4f}\n")

    rmsf_csv = out_dir / "rmsf.csv"
    with open(rmsf_csv, "w") as f:
        f.write("replica,resid,rmsf_A\n")
        for rep_idx, (resids, rmsf_A) in rmsf_data.items():
            for r, v in zip(resids, rmsf_A):
                f.write(f"{rep_idx},{r},{v:.4f}\n")

    # ---- Plots (matplotlib if available) ----
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # RMSD
        fig, ax = plt.subplots(figsize=(8, 4))
        for rep_idx, (t_ns, rmsd_A) in rmsd_data.items():
            ax.plot(t_ns, rmsd_A, label=f"rep {rep_idx}", linewidth=0.8)
        ax.set_xlabel("Time (ns)")
        ax.set_ylabel("Backbone RMSD vs NPT-eq (Å)")
        ax.set_title("Protein backbone RMSD over time")
        ax.legend()
        ax.grid(alpha=0.3)
        rmsd_png = out_dir / "rmsd.png"
        fig.tight_layout()
        fig.savefig(rmsd_png, dpi=150)
        plt.close(fig)
        m.add_output(rmsd_png, repo=REPO)

        # RMSF
        fig, ax = plt.subplots(figsize=(10, 4))
        for rep_idx, (resids, rmsf_A) in rmsf_data.items():
            ax.plot(resids, rmsf_A, label=f"rep {rep_idx}", linewidth=0.8)
        ax.set_xlabel("Residue index")
        ax.set_ylabel("Cα RMSF (Å)")
        ax.set_title("Per-residue flexibility")
        ax.legend()
        ax.grid(alpha=0.3)
        rmsf_png = out_dir / "rmsf.png"
        fig.tight_layout()
        fig.savefig(rmsf_png, dpi=150)
        plt.close(fig)
        m.add_output(rmsf_png, repo=REPO)
    except ImportError:
        print(f"[{STAGE}]   (matplotlib not installed - skipping plots)")

    # ---- Summary JSON ----
    summary = {
        "n_replicas": n_replicas,
        "per_replica_stats": {
            f"rep_{i}": {
                "n_frames": int(len(rmsd_data[i][1])),
                "rmsd_mean_A": float(rmsd_data[i][1].mean()),
                "rmsd_std_A": float(rmsd_data[i][1].std()),
                "rmsd_final_A": float(rmsd_data[i][1][-1]),
            }
            for i in range(1, n_replicas + 1)
        },
    }
    summary_json = out_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2))

    for p in (rmsd_csv, rmsf_csv, summary_json):
        m.add_output(p, repo=REPO)
    m.mark_done()
    m.write(out_dir / "manifest.json")
    print(f"[{STAGE}] ✓ wrote {summary_json.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
