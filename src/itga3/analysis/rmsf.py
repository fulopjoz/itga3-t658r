"""Per-residue Cα RMSF for the ITGA3 α3β1 apo ectodomain (apo-WT vs apo-T658R)."""

from __future__ import annotations

import json
import os

import numpy as np

from itga3.analysis import common as A

FIGDIR = A.OUTDIR
# The three B-factor PDBs are ~88 MB each and are only used to render
# figure 6. Set ITGA3_BFACTOR_PDB=1 to write them.
WRITE_BFACTOR_PDB = os.environ.get("ITGA3_BFACTOR_PDB", "") not in ("", "0")


def per_replica_rmsf(reps, ref, ca):
    """List of per-Cα RMSF arrays (Å), one per replica, on the chosen Cα set `ca`.
    Superpose each replica onto `ref` using `ca`, second half, RMSF x10."""
    out = []
    for _, tr in reps:
        tr.superpose(ref, atom_indices=ca)
        sub = tr.xyz[A.NWIN // 2 :, ca, :]
        out.append(np.sqrt(((sub - sub.mean(0)) ** 2).sum(-1).mean(0)) * 10.0)
    return np.asarray(out)  # (n_reps, n_ca)


def res_ci(per_rep):
    """Per-residue bootstrap 95% CI across replicas. Returns (mean, lo, hi) arrays."""
    n_ca = per_rep.shape[1]
    mean = per_rep.mean(0)
    lo = np.empty(n_ca)
    hi = np.empty(n_ca)
    for j in range(n_ca):
        _, lo[j], hi[j] = A.boot_ci(per_rep[:, j])
    return mean, lo, hi


def write_bfactor(top, ref, ca, values, path):
    """Replicate ecto_flexibility_viz.write_bfactor: map residue.index->value via the Cα
    order; fill 0.0 for atoms of residues without a value; save ref with bfactors=bf."""
    ca_res = [top.atom(int(i)).residue.index for i in ca][: len(values)]
    res2val = {ri: float(v) for ri, v in zip(ca_res, values)}
    bf = np.array([res2val.get(a.residue.index, 0.0) for a in top.atoms])
    ref[0].save_pdb(str(path), bfactors=bf)
    print(f"[bf] wrote {path.name}  (B range {bf.min():.2f}..{bf.max():.2f})")
    return bf


def main():
    FIGDIR.mkdir(parents=True, exist_ok=True)

    a3_mean, a3_lo, a3_hi = {}, {}, {}
    wh_mean, wh_lo, wh_hi = {}, {}, {}
    n_reps = {}
    ref_struct = {}  # arm -> (top, ref, ca_whole indices)
    a3_resseq = None
    n_a3 = None

    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        ref = reps[0][1]  # this arm's own reference frame (rep 1, frame 0)
        ca_a3 = A.ca_chainA(top)  # α3 Cα
        ca_wh = A.ca_whole(top)  # whole-protein Cα (α3 then β1)

        # (a) α3-only RMSF  - superpose on α3 Cα
        per_a3 = per_replica_rmsf(reps, ref, ca_a3)
        a3_mean[arm], a3_lo[arm], a3_hi[arm] = res_ci(per_a3)

        # (b) whole-protein RMSF - superpose on all-protein Cα
        per_wh = per_replica_rmsf(reps, ref, ca_wh)
        wh_mean[arm], wh_lo[arm], wh_hi[arm] = res_ci(per_wh)

        n_reps[arm] = len(reps)
        ref_struct[arm] = (top, ref, ca_wh)
        if a3_resseq is None:
            a3_resseq = A.chainA_resseq(top)
            n_a3 = len(ca_a3)
        print(
            f"[{arm}] n={len(reps)}  a3_meanRMSF={a3_mean[arm].mean():.2f}Å  "
            f"whole_meanRMSF={wh_mean[arm].mean():.2f}Å  "
            f"nCA(a3)={len(ca_a3)} nCA(whole)={len(ca_wh)}"
        )

    # ΔRMSF (apoT - apoWT), truncate to common length
    n_a3_c = min(len(a3_mean[a]) for a in A.ARMS)
    n_wh_c = min(len(wh_mean[a]) for a in A.ARMS)
    d_a3 = a3_mean["apoT"][:n_a3_c] - a3_mean["apoWT"][:n_a3_c]
    d_wh = wh_mean["apoT"][:n_wh_c] - wh_mean["apoWT"][:n_wh_c]
    a3_resseq_c = a3_resseq[:n_a3_c]

    # ΔRMSF max (by |Δ|) on the whole-protein axis and its α3 resSeq if within α3 block
    j_wh = int(np.argmax(np.abs(d_wh)))
    drmsf_max = float(d_wh[j_wh])
    drmsf_max_resseq = int(a3_resseq_c[j_wh]) if j_wh < n_a3_c else -1

    # save npz
    npz_path = A.OUTDIR / "rmsf.npz"
    save = {
        "a3_resseq": a3_resseq,
        "whole_index": np.arange(len(wh_mean["apoWT"])),
        "n_a3_ca": np.int64(n_a3),  # chain boundary: # α3 Cα in whole axis
        "drmsf_a3": d_a3,
        "drmsf_whole": d_wh,
        "drmsf_a3_resseq": a3_resseq_c,
    }
    for arm in A.ARMS:
        save[f"a3_rmsf_mean_{arm}"] = a3_mean[arm]
        save[f"a3_rmsf_lo_{arm}"] = a3_lo[arm]
        save[f"a3_rmsf_hi_{arm}"] = a3_hi[arm]
        save[f"whole_rmsf_mean_{arm}"] = wh_mean[arm]
        save[f"whole_rmsf_lo_{arm}"] = wh_lo[arm]
        save[f"whole_rmsf_hi_{arm}"] = wh_hi[arm]
    np.savez(npz_path, **save)
    print(f"\n[npz] wrote {npz_path}")

    # B-factor PDBs (apo only; whole-protein RMSF in B)
    if WRITE_BFACTOR_PDB:
        top_wt, ref_wt, ca_wt = ref_struct["apoWT"]
        top_t, ref_t, ca_t = ref_struct["apoT"]
        write_bfactor(
            top_wt, ref_wt, ca_wt, wh_mean["apoWT"], FIGDIR / "ecto_bfactor_rmsf_apoWT_v2.pdb"
        )
        write_bfactor(top_t, ref_t, ca_t, wh_mean["apoT"], FIGDIR / "ecto_bfactor_rmsf_apoT_v2.pdb")
        # ΔRMSF (apoT-apoWT, +red = T658R more flexible) on the apoT reference
        write_bfactor(top_t, ref_t, ca_t, d_wh, FIGDIR / "ecto_bfactor_dRMSF_mutation_v2.pdb")

    # summary json
    summary = {
        "date": A.DATE,
        "window_ns": A.NWIN * A.DT_NS,
        "rmsf_convention": "per-rep superpose on own ref (rep1 frame0); 2nd half (NWIN//2:); "
        "sqrt(mean_frames((x-mean)^2 summed xyz)) per Ca *10 A; mean across reps",
        "drmsf_max_A": round(drmsf_max, 3),
        "drmsf_max_resseq": drmsf_max_resseq,
        "drmsf_whole_n": int(n_wh_c),
    }
    for arm in A.ARMS:
        summary[arm] = {
            "n_reps": n_reps[arm],
            "a3_mean_rmsf_A": round(float(a3_mean[arm].mean()), 2),
            "whole_mean_rmsf_A": round(float(wh_mean[arm].mean()), 2),
        }

    # CROSS-CHECK GATE
    targets = {  # arm: (a3_target, whole_target)
        "apoWT": (1.86, 1.94),
        "apoT": (2.59, 2.68),
    }
    tol = 0.10
    checks = []
    ok = True
    for arm, (a3_t, wh_t) in targets.items():
        a3_v = float(a3_mean[arm].mean())
        wh_v = float(wh_mean[arm].mean())
        a3_ok = abs(a3_v - a3_t) <= tol
        wh_ok = abs(wh_v - wh_t) <= tol
        ok = ok and a3_ok and wh_ok
        checks.append((f"{arm} a3", a3_v, a3_t, a3_ok))
        checks.append((f"{arm} whole", wh_v, wh_t, wh_ok))
    summary["cross_check"] = {
        "tol": tol,
        "verdict": "PASS" if ok else "FAIL",
        "items": [
            {"name": n, "value": round(v, 3), "target": t, "pass": bool(p)}
            for (n, v, t, p) in checks
        ],
    }

    json_path = A.OUTDIR / "rmsf_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    if not ok:
        for n, v, t, passed in checks:
            if not passed:
                print(f"  CHECK FAILED: {n} = {v:.3f}, expected {t} +/- {tol}")

    print(f"wrote {npz_path.name}, {json_path.name}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
