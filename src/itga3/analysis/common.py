"""Shared loaders, definitions, and statistics for the apo ectodomain MD analysis"""

from __future__ import annotations

import os
from itertools import combinations
from pathlib import Path

import mdtraj as md
import numpy as np

# Repository-relative defaults. Environment variables remain available for staged data.
ROOT = Path(os.environ.get("ITGA3_ROOT", Path(__file__).resolve().parents[3])).resolve()
DRY = Path(os.environ.get("ITGA3_DRY", ROOT / "data/trajectories")).resolve()
OUTDIR = Path(os.environ.get("ITGA3_OUT", ROOT / "output/md")).resolve()
OUTDIR.mkdir(parents=True, exist_ok=True)

# Analysis window and apo arms.
NWIN = 100  # first 100 frames = 50 ns @ 0.5 ns/frame
DT_NS = 0.5
ARMS = {"apoWT": "md_apo_wt_ecto", "apoT": "md_apo_t658r_ecto"}
DATE = "2026-06-08"

# colorblind palette (Wong 2011): WT blue, T658R vermillion
PALETTE = {"apoWT": "#0072B2", "apoT": "#D55E00"}
LABEL = {"apoWT": "apo wild-type", "apoT": "apo T658R"}

AA = {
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
    "HID",
    "HIE",
    "HIP",
    "HSD",
    "HSE",
}

# α3 domain residue ranges (resSeq, native UniProt numbering; T658R = 658)
THIGH = (500, 590)
GENU = (600, 625)
CALF1 = (645, 730)
MUT_RESSEQ = 658
RNG_SEED = 2026


def _rng():
    return np.random.default_rng(RNG_SEED)


def boot_ci(x, n=5000, seed=RNG_SEED):
    """Bootstrap mean + 95% percentile CI over the sample x (e.g. per-replica means)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float(x.mean()) if len(x) else float("nan")), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, len(x), (n, len(x)))].mean(1)
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def hedges_g(a, b):
    """Small-sample-corrected standardized mean difference (a - b). J-correction."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return float("nan")
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    if sp == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / sp * (1 - 3 / (4 * (na + nb) - 9)))


def exact_perm_test(a, b):
    """Return exact p value, extreme count, and enumeration count."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = abs(a.mean() - b.mean())
    pool = np.concatenate([a, b])
    n_a = len(a)
    extreme = 0
    total = 0
    all_indices = set(range(len(pool)))
    for selected in combinations(range(len(pool)), n_a):
        selected_set = set(selected)
        complement = sorted(all_indices - selected_set)
        difference = abs(pool[list(selected)].mean() - pool[complement].mean())
        extreme += int(difference >= obs - np.finfo(float).eps * 16)
        total += 1
    return extreme / total, extreme, total


def perm_p(a, b):
    """Return the exact two-sided permutation p value for a mean difference."""
    return exact_perm_test(a, b)[0]


def angle(p1, p2, p3):
    """Angle (deg) at p2 for the triplet p1-p2-p3; arrays broadcast over frames."""
    v1 = p1 - p2
    v2 = p3 - p2
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1))
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _chain_atom_lists(top):
    return [np.array([a.index for a in ch.atoms]) for ch in top.chains]


def load_arm(arm, nwin=NWIN):
    """Load all qualifying replicas for an arm from the dry DCDs, take first `nwin`
    frames, per-chain PBC-unwrap to the α3 anchor (largest chain). Returns (top, reps)
    where reps = [(rep_name, mdtraj.Trajectory), ...]. Skips replicas with < nwin frames."""
    top = md.load_topology(str(DRY / f"{ARMS[arm]}_dry.pdb"))
    chains = _chain_atom_lists(top)
    anchor_i = max(range(len(chains)), key=lambda k: len(chains[k]))
    anchor = chains[anchor_i]
    reps = []
    for dcd in sorted(DRY.glob(f"{ARMS[arm]}__rep_*.dcd")):
        tr = md.load_dcd(str(dcd), top=top)
        if tr.n_frames < nwin:
            continue
        tr = tr[:nwin]
        if tr.unitcell_vectors is not None:
            B = tr.unitcell_vectors
            Binv = np.linalg.inv(B)
            acom = tr.xyz[:, anchor, :].mean(1)
            for k, atoms in enumerate(chains):
                if k == anchor_i:
                    continue
                d = tr.xyz[:, atoms, :].mean(1) - acom
                sh = np.einsum("fj,fjk->fk", np.round(np.einsum("fi,fij->fj", d, Binv)), B)
                tr.xyz[:, atoms, :] -= sh[:, None, :]
        reps.append((dcd.stem.split("__")[-1], tr))
    return top, reps


def ca_chainA(top):
    """α3 (chain index 0) Cα atom indices."""
    return np.array(
        [
            a.index
            for a in top.atoms
            if a.name == "CA" and a.residue.chain.index == 0 and a.residue.name in AA
        ]
    )


def ca_whole(top):
    """All-protein Cα atom indices (α3 then β1)."""
    return np.array([a.index for a in top.atoms if a.name == "CA" and a.residue.name in AA])


def ca_resrange(top, lo, hi, chain_index=0):
    return np.array(
        [
            a.index
            for a in top.atoms
            if a.name == "CA"
            and a.residue.chain.index == chain_index
            and a.residue.name in AA
            and lo <= a.residue.resSeq <= hi
        ]
    )


def chainA_resseq(top):
    return np.array(
        [
            a.residue.resSeq
            for a in top.atoms
            if a.name == "CA" and a.residue.chain.index == 0 and a.residue.name in AA
        ]
    )


def genu_angle_perframe(top, tr):
    """Per-frame α-genu hinge angle (thigh-genu-calf1 Cα COMs) for one trajectory."""
    pt = tr.xyz[:, ca_resrange(top, *THIGH), :].mean(1)
    pg = tr.xyz[:, ca_resrange(top, *GENU), :].mean(1)
    pc = tr.xyz[:, ca_resrange(top, *CALF1), :].mean(1)
    return angle(pt, pg, pc)
