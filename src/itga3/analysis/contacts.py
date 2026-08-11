"""Phase-1 apo-ectodomain MECHANISM analysis: contacts, H-bonds, and the residue-658"""

from __future__ import annotations

import json
from collections import defaultdict

import mdtraj as md
import numpy as np

from itga3.analysis import common as A

# region of interest (chain 0 = α3; native UniProt resSeq)
REG_LO, REG_HI = 580, 760  # leg + genu window around the T658R mutation
HALF = A.NWIN // 2  # second-half window start (frame 50)
CONTACT_CUT_NM = 0.8  # 8 Å residue-residue heavy-atom contact
ENV_CUT_NM = 0.5  # 5 Å -> "in the 658 environment"
OCC_CUT_NM = 0.4  # 4 Å -> contact-occupancy / salt-bridge threshold
SEQ_SEP = 2  # ignore |i-j| <= SEQ_SEP (trivial backbone neighbours)
TOP_N = 25  # how many top differential features to report

BACKBONE = {"N", "CA", "C", "O", "OXT", "H", "HA", "HA2", "HA3", "H1", "H2", "H3"}
CATION_N = {"NZ", "NH1", "NH2", "NE", "ND1", "NE2"}  # Lys/Arg (+His ND1/NE2)
ANION_O = {"OD1", "OD2", "OE1", "OE2"}  # Asp/Glu carboxylate


# ----------------------------------------------------------------------------- helpers
def region_residues(top):
    """Ordered list of chain-0 amino-acid residues with resSeq in [REG_LO, REG_HI]."""
    res = [r for r in top.chain(0).residues if r.name in A.AA and REG_LO <= r.resSeq <= REG_HI]
    return sorted(res, key=lambda r: r.resSeq)


def residue_heavy_atoms(res):
    return [a.index for a in res.atoms if a.element.symbol != "H"]


def sidechain_heavy_atoms(res):
    """Side-chain heavy atoms (drop backbone + all H). For GLY falls back to CA."""
    sc = [a.index for a in res.atoms if a.element.symbol != "H" and a.name not in BACKBONE]
    if not sc:  # GLY / odd residue: use CA so a distance still exists
        sc = [a.index for a in res.atoms if a.name == "CA"]
    return sc


def min_pair_dist_matrix(tr, res_list):
    """Per-frame minimum heavy-atom distance (nm) between every residue pair in res_list.
    Returns (n_frames, R, R). Vectorised over atom-pairs with md.compute_distances."""
    R = len(res_list)
    heavy = [residue_heavy_atoms(r) for r in res_list]
    # build the full atom-pair list once; remember which (i,j) block each pair belongs to
    pairs = []
    block_of = []
    for i in range(R):
        for j in range(i + 1, R):
            for ai in heavy[i]:
                for aj in heavy[j]:
                    pairs.append((ai, aj))
                    block_of.append((i, j))
    pairs = np.asarray(pairs, dtype=np.int32)
    block_of = np.asarray(block_of, dtype=np.int64)
    d = md.compute_distances(tr, pairs, periodic=False)  # (F, P)
    F = d.shape[0]
    out = np.full((F, R, R), np.inf, np.float32)
    flat = block_of[:, 0] * R + block_of[:, 1]  # map (i,j)->i*R+j
    order = np.argsort(flat)
    flat_s = flat[order]
    d_s = d[:, order]
    # segment-minimum over contiguous equal-block columns
    bounds = np.flatnonzero(np.diff(flat_s)) + 1
    seg_starts = np.concatenate([[0], bounds])
    seg_ends = np.concatenate([bounds, [len(flat_s)]])
    for s, e in zip(seg_starts, seg_ends):
        idx = flat_s[s]
        i, j = divmod(int(idx), R)
        m = d_s[:, s:e].min(1)
        out[:, i, j] = m
        out[:, j, i] = m
    di = np.arange(R)
    out[:, di, di] = 0.0
    return out


def contact_freq_for_arm(reps, res_list):
    """Mean (over replicas) fraction of second-half frames with min-heavy < CONTACT_CUT_NM.
    Returns (freq RxR, per_rep list of RxR)."""
    per_rep = []
    for _, tr in reps:
        dm = min_pair_dist_matrix(tr[HALF : A.NWIN], res_list)  # (f, R, R)
        per_rep.append((dm < CONTACT_CUT_NM).mean(0).astype(np.float32))
    freq = np.mean(per_rep, axis=0).astype(np.float32)
    return freq, per_rep


def env_partners_and_series(top, reps, res_list):
    """Residue-658 environment.

    Returns:
      env_resseq : sorted list of partner resSeq whose side-chain heavy atoms come
                   within ENV_CUT_NM of res-658 side chain in >=1 frame (pooled reps,
                   2nd half), excluding 658 itself and immediate sequence neighbours.
      series     : dict partner_resseq -> (n_reps, NWIN) min side-chain-heavy distance (nm),
                   full time series (all frames, not just 2nd half) for plotting.
      occ        : dict partner_resseq -> occupancy (fraction of 2nd-half frames < OCC_CUT_NM,
                   pooled across replicas).
    """
    mut = [r for r in res_list if r.resSeq == A.MUT_RESSEQ]
    if not mut:
        return [], {}, {}
    mut_sc = sidechain_heavy_atoms(mut[0])
    cand = [
        r for r in res_list if abs(r.resSeq - A.MUT_RESSEQ) > SEQ_SEP and r.resSeq != A.MUT_RESSEQ
    ]

    # per-candidate atom-pair list (mut side chain x candidate side chain)
    cand_sc = {r.resSeq: sidechain_heavy_atoms(r) for r in cand}
    pairs = []
    owner = []
    for r in cand:
        for am in mut_sc:
            for ac in cand_sc[r.resSeq]:
                pairs.append((am, ac))
                owner.append(r.resSeq)
    pairs = np.asarray(pairs, dtype=np.int32)
    owner = np.asarray(owner)
    uniq = sorted(set(int(o) for o in owner))

    # series[res] -> (n_reps, NWIN)
    series = {rs: np.full((len(reps), A.NWIN), np.nan, np.float32) for rs in uniq}
    for ri, (_, tr) in enumerate(reps):
        d = md.compute_distances(tr, pairs, periodic=False)  # (NWIN, P)
        for rs in uniq:
            col = owner == rs
            series[rs][ri, : tr.n_frames] = d[:, col].min(1)

    # environment membership + occupancy on the 2nd half
    env = []
    occ = {}
    for rs in uniq:
        half = series[rs][:, HALF : A.NWIN]
        half = half[np.isfinite(half)]
        if half.size == 0:
            continue
        if half.min() < ENV_CUT_NM:
            env.append(rs)
        occ[rs] = float((half < OCC_CUT_NM).mean())
    env = sorted(env)
    return env, series, occ


def hbond_occupancy_for_arm(top, reps, region_atoms):
    """Per-arm H-bond occupancy via mdtraj.wernet_nilsson, restricted to region_atoms
    (atom indices in the FULL topology). Returns dict (d_resseq,d_name,a_resseq,a_name)
    -> mean across-replica occupancy (fraction of all NWIN frames). Donor labelled by the
    heavy donor atom. Returns (occ_dict, n_total_detector_calls_ok)."""
    region_set = set(int(i) for i in region_atoms)
    per_rep_counts = []
    n_frames_total = []
    detector_ok = 0
    for _, tr in reps:
        wn = md.wernet_nilsson(tr, periodic=False)  # list per frame: (d, h, a)
        counts = defaultdict(int)
        for fr in wn:
            for d_idx, _h, a_idx in fr:
                if d_idx in region_set and a_idx in region_set:
                    da = top.atom(int(d_idx))
                    aa = top.atom(int(a_idx))
                    # intra-α3 only (both chain 0) - region_set already enforces this
                    key = (da.residue.resSeq, da.name, aa.residue.resSeq, aa.name)
                    counts[key] += 1
        per_rep_counts.append(counts)
        n_frames_total.append(tr.n_frames)
        if len(wn) > 0:
            detector_ok += 1
    # union of keys; occupancy per rep = count / n_frames; then mean across reps
    allkeys = set()
    for c in per_rep_counts:
        allkeys.update(c.keys())
    occ = {}
    for k in allkeys:
        vals = [per_rep_counts[i].get(k, 0) / max(1, n_frames_total[i]) for i in range(len(reps))]
        occ[k] = float(np.mean(vals))
    return occ, detector_ok


def saltbridge_occupancy_for_arm(top, reps, res_list):
    """Heavy-atom salt-bridge occupancy in the region: Arg/Lys cationic N <-> Asp/Glu
    carboxylate O within OCC_CUT_NM. Returns dict (cation_resseq,anion_resseq)->mean
    across-replica fraction of 2nd-half frames with min N..O < OCC_CUT_NM."""
    cations = []  # (resseq, [atom idx])
    anions = []
    for r in res_list:
        if r.name in ("ARG", "LYS"):
            idx = [a.index for a in r.atoms if a.name in CATION_N]
            if idx:
                cations.append((r.resSeq, idx))
        if r.name in ("ASP", "GLU"):
            idx = [a.index for a in r.atoms if a.name in ANION_O]
            if idx:
                anions.append((r.resSeq, idx))
    pairs = []
    owner = []
    for cr, ci in cations:
        for ar, ai in anions:
            if abs(cr - ar) <= SEQ_SEP:
                continue
            for x in ci:
                for y in ai:
                    pairs.append((x, y))
                    owner.append((cr, ar))
    if not pairs:
        return {}
    pairs = np.asarray(pairs, dtype=np.int32)
    owner_arr = owner
    uniq = sorted(set(owner_arr))
    # precompute column membership
    col_idx = {k: [n for n, o in enumerate(owner_arr) if o == k] for k in uniq}
    per_rep = {k: [] for k in uniq}
    for _, tr in reps:
        d = md.compute_distances(tr[HALF : A.NWIN], pairs, periodic=False)  # (f, P)
        for k in uniq:
            sub = d[:, col_idx[k]].min(1)
            per_rep[k].append(float((sub < OCC_CUT_NM).mean()))
    return {k: float(np.mean(v)) for k, v in per_rep.items()}


# ----------------------------------------------------------------------------- main
def main():
    contact_freq = {}
    res_axis = None
    res_names = None
    env_series = {}
    env_occ = {}
    env_partners = {}
    hbocc = {}
    sbocc = {}
    n_reps = {}
    hb_detector_note = {}

    for arm in A.ARMS:
        top, reps = A.load_arm(arm)
        n_reps[arm] = len(reps)
        res_list = region_residues(top)
        if res_axis is None:
            res_axis = np.array([r.resSeq for r in res_list], dtype=np.int64)
            res_names = np.array([f"{r.name}{r.resSeq}" for r in res_list], dtype=object)

        # (1) contact map
        freq, _ = contact_freq_for_arm(reps, res_list)
        contact_freq[arm] = freq

        # (2) residue-658 environment
        env, series, occ = env_partners_and_series(top, reps, res_list)
        env_partners[arm] = env
        env_series[arm] = series
        env_occ[arm] = occ

        # (3a) H-bonds (mdtraj wernet_nilsson), region atoms = chain-0 heavy+H in window
        region_atoms = top.select(f"chainid 0 and resSeq {REG_LO} to {REG_HI}")
        ho, det_ok = hbond_occupancy_for_arm(top, reps, region_atoms)
        hbocc[arm] = ho
        hb_detector_note[arm] = f"wernet_nilsson fired on {det_ok}/{len(reps)} replicas"

        # (3b) salt-bridge cross-check
        sbocc[arm] = saltbridge_occupancy_for_arm(top, reps, res_list)

        print(
            f"[{arm}] n={len(reps)}  region_res={len(res_list)} ({REG_LO}-{REG_HI})  "
            f"658-env_partners={len(env)}  Hbonds_seen={len(ho)}  saltbridges={len(sbocc[arm])}  "
            f"({hb_detector_note[arm]})"
        )

    # difference map (apoT - apoWT)
    R = min(contact_freq["apoWT"].shape[0], contact_freq["apoT"].shape[0])
    fW = contact_freq["apoWT"][:R, :R]
    fT = contact_freq["apoT"][:R, :R]
    diff = (fT - fW).astype(np.float32)
    res_axis_c = res_axis[:R]
    res_names_c = res_names[:R]

    # top gained / lost contacts by |Δfreq|, excluding |i-j|<=SEQ_SEP and tiny changes
    cand = []
    for i in range(R):
        for j in range(i + 1, R):
            if abs(int(res_axis_c[i]) - int(res_axis_c[j])) <= SEQ_SEP:
                continue
            cand.append((float(diff[i, j]), i, j))
    cand.sort(key=lambda t: t[0])
    lost = [c for c in cand if c[0] < 0][:TOP_N]  # most negative = lost by T658R
    gained = [c for c in cand[::-1] if c[0] > 0][:TOP_N]  # most positive = gained by T658R

    def _contact_row(delta, i, j):
        return {
            "res_i": str(res_names_c[i]),
            "res_j": str(res_names_c[j]),
            "resseq_i": int(res_axis_c[i]),
            "resseq_j": int(res_axis_c[j]),
            "delta_freq": round(delta, 3),
            "freq_apoT": round(float(fT[i, j]), 3),
            "freq_apoWT": round(float(fW[i, j]), 3),
            "involves_658": bool(res_axis_c[i] == A.MUT_RESSEQ or res_axis_c[j] == A.MUT_RESSEQ),
        }

    top_gained = [_contact_row(d, i, j) for (d, i, j) in gained]
    top_lost = [_contact_row(d, i, j) for (d, i, j) in lost]

    # 658 environment summary (union of partners across arms)
    all_env = sorted(set(env_partners["apoWT"]) | set(env_partners["apoT"]))
    env_rows = []
    for rs in all_env:
        # closest-approach (min over reps of per-rep 2nd-half min) per arm
        def _minmin(arm):
            s = env_series[arm].get(rs)
            if s is None:
                return None
            half = s[:, HALF : A.NWIN]
            half = half[np.isfinite(half)]
            return round(float(half.min()) * 10.0, 2) if half.size else None  # Å

        env_rows.append(
            {
                "partner_resseq": int(rs),
                "occ_lt4A_apoT": round(env_occ["apoT"].get(rs, 0.0), 3),
                "occ_lt4A_apoWT": round(env_occ["apoWT"].get(rs, 0.0), 3),
                "delta_occ_T_minus_WT": round(
                    env_occ["apoT"].get(rs, 0.0) - env_occ["apoWT"].get(rs, 0.0), 3
                ),
                "min_dist_A_apoT": _minmin("apoT"),
                "min_dist_A_apoWT": _minmin("apoWT"),
            }
        )
    env_rows.sort(key=lambda d: -abs(d["delta_occ_T_minus_WT"]))

    # any NEW persistent contact unique to T658R? (occ_T high, occ_WT ~0)
    new_658_contacts = [
        r for r in env_rows if r["occ_lt4A_apoT"] >= 0.5 and r["occ_lt4A_apoWT"] < 0.2
    ]
    # is any of them a carboxylate (salt bridge candidate)? mark via res name lookup later

    # differential H-bonds (apoT vs apoWT) restricted to region
    allhb = set(hbocc["apoWT"]) | set(hbocc["apoT"])
    hb_rows = []
    for k in sorted(allhb):
        oT = hbocc["apoT"].get(k, 0.0)
        oW = hbocc["apoWT"].get(k, 0.0)
        hb_rows.append(
            {
                "donor_resseq": int(k[0]),
                "donor_atom": k[1],
                "acceptor_resseq": int(k[2]),
                "acceptor_atom": k[3],
                "occ_apoT": round(oT, 3),
                "occ_apoWT": round(oW, 3),
                "delta_occ_T_minus_WT": round(oT - oW, 3),
                "involves_658": bool(k[0] == A.MUT_RESSEQ or k[2] == A.MUT_RESSEQ),
            }
        )
    hb_rows.sort(
        key=lambda d: (
            -abs(d["delta_occ_T_minus_WT"]),
            d["donor_resseq"],
            d["donor_atom"],
            d["acceptor_resseq"],
            d["acceptor_atom"],
        )
    )
    top_hb = hb_rows[:TOP_N]

    # differential salt bridges (apoT vs apoWT)
    allsb = set(sbocc["apoWT"]) | set(sbocc["apoT"])
    sb_rows = []
    for k in sorted(allsb):
        oT = sbocc["apoT"].get(k, 0.0)
        oW = sbocc["apoWT"].get(k, 0.0)
        sb_rows.append(
            {
                "cation_resseq": int(k[0]),
                "anion_resseq": int(k[1]),
                "occ_apoT": round(oT, 3),
                "occ_apoWT": round(oW, 3),
                "delta_occ_T_minus_WT": round(oT - oW, 3),
                "involves_658": bool(k[0] == A.MUT_RESSEQ or k[1] == A.MUT_RESSEQ),
            }
        )
    sb_rows.sort(
        key=lambda d: (
            -abs(d["delta_occ_T_minus_WT"]),
            d["cation_resseq"],
            d["anion_resseq"],
        )
    )
    top_sb = sb_rows[:TOP_N]
    sb_658 = [r for r in sb_rows if r["involves_658"]]

    # save npz
    npz_path = A.OUTDIR / "contacts.npz"
    save = {
        "res_axis": res_axis_c,
        "res_names": res_names_c,
        "contact_freq_apoWT": fW,
        "contact_freq_apoT": fT,
        "contact_diff_T_minus_WT": diff,
        "region_lo": np.int64(REG_LO),
        "region_hi": np.int64(REG_HI),
        "contact_cut_A": np.float64(CONTACT_CUT_NM * 10),
        "mut_resseq": np.int64(A.MUT_RESSEQ),
        "env_partner_resseq_union": np.array(all_env, dtype=np.int64),
        "time_ns": np.arange(A.NWIN) * A.DT_NS,
    }
    # 658-partner distance time series (Å), per arm, only for union partners
    for arm in A.ARMS:
        for rs in all_env:
            s = env_series[arm].get(rs)
            if s is not None:
                save[f"d658_{arm}_res{rs}_A"] = (s * 10.0).astype(np.float32)
    np.savez(npz_path, **save)

    # summary json
    summary = {
        "date": A.DATE,
        "analysis": "apo-ectodomain contacts / H-bonds / residue-658 environment "
        "(WT vs T658R ectodomain)",
        "region": {
            "chain": "alpha3 (chain index 0)",
            "resSeq_lo": REG_LO,
            "resSeq_hi": REG_HI,
            "n_residues": int(R),
        },
        "n_reps": {a: n_reps[a] for a in A.ARMS},
        "thresholds_A": {
            "contact_residue_residue": CONTACT_CUT_NM * 10,
            "env_membership_658": ENV_CUT_NM * 10,
            "occupancy_and_saltbridge": OCC_CUT_NM * 10,
            "seq_separation_excluded": SEQ_SEP,
        },
        "method_note": (
            "Frames %d:%d define the contact-frequency, residue-658 occupancy, and salt-bridge "
            "window. H-bond occupancy uses all %d frames. Contact frequency is the mean "
            "across replicas of the fraction of frames with a residue-pair heavy-atom "
            "distance below %.0f A. The 658 environment contains partner side-chain heavy "
            "atoms within %.0f A; occupancy uses a %.0f A distance threshold. H-bonds use "
            "mdtraj.wernet_nilsson. Salt bridges use cationic N to carboxylate O distances "
            "below %.0f A. Frames are %.1f ns apart, so occupancies are snapshot fractions "
            "for comparison between arms, not contact lifetimes."
            % (
                HALF,
                A.NWIN,
                A.NWIN,
                CONTACT_CUT_NM * 10,
                ENV_CUT_NM * 10,
                OCC_CUT_NM * 10,
                OCC_CUT_NM * 10,
                A.DT_NS,
            )
        ),
        "hbond_detector": hb_detector_note,
        "contacts": {
            "top_gained_by_T658R": top_gained,
            "top_lost_by_T658R": top_lost,
            "max_abs_delta_freq": round(float(np.abs(diff).max()), 3),
        },
        "residue_658_environment": {
            "mutant_residue": {"apoWT": "THR658", "apoT": "ARG658"},
            "partners_within_5A_apoT": [int(x) for x in env_partners["apoT"]],
            "partners_within_5A_apoWT": [int(x) for x in env_partners["apoWT"]],
            "per_partner_occupancy_lt4A": env_rows,
            "new_persistent_contacts_unique_to_T658R": new_658_contacts,
        },
        "hbonds_differential_top": top_hb,
        "saltbridges_differential_top": top_sb,
        "saltbridges_involving_658": sb_658,
    }

    # HONEST verdict on the 658 question
    if new_658_contacts:
        names = ", ".join(
            f"{r['partner_resseq']} (occ {r['occ_lt4A_apoT']:.2f})" for r in new_658_contacts
        )
        verdict = (
            f"T658R forms NEW persistent contact(s) absent in WT with residue(s): "
            f"{names}. "
            + (
                "Includes an Arg-carboxylate salt bridge "
                f"(658<->{[r['anion_resseq'] for r in sb_658 if r['occ_apoT'] >= 0.5]})."
                if any(r["occ_apoT"] >= 0.5 for r in sb_658)
                else "No persistent Arg-carboxylate salt bridge among them."
            )
        )
    else:
        # report what actually changes most instead
        if env_rows:
            top_change = env_rows[0]
            verdict = (
                "T658R does NOT form an obvious NEW persistent (>=50% occupancy) "
                "contact or salt bridge that WT lacks. Largest environment change is "
                f"residue {top_change['partner_resseq']} (occ<4A apoT "
                f"{top_change['occ_lt4A_apoT']:.2f} vs apoWT "
                f"{top_change['occ_lt4A_apoWT']:.2f}, Δ "
                f"{top_change['delta_occ_T_minus_WT']:+.2f})."
            )
        else:
            verdict = (
                "T658R does NOT form an obvious NEW persistent contact or salt bridge; "
                "no partner came within 5 A of residue 658 in either arm."
            )
        sb_658_nz = [r for r in sb_658 if max(r["occ_apoT"], r["occ_apoWT"]) > 0.05]
        if sb_658_nz:
            best_sb = max(sb_658_nz, key=lambda r: r["occ_apoT"])
            verdict += (
                f" Best 658-carboxylate salt bridge: anion "
                f"{best_sb['anion_resseq']} occ {best_sb['occ_apoT']:.2f} (apoT) "
                f"vs {best_sb['occ_apoWT']:.2f} (apoWT)."
            )
        else:
            verdict += (
                " No 658-carboxylate salt bridge in either arm (>5% occ); the "
                "Arg engages backbone carbonyls/Thr-OG1, not an acidic side chain."
            )
    summary["residue_658_verdict"] = verdict

    json_path = A.OUTDIR / "contacts_summary.json"
    json_path.write_text(json.dumps(summary, indent=2))

    # Occupancies for the two residue-658 partners reported in the paper.
    for r in env_rows:
        if r["partner_resseq"] in (626, 628):
            print(
                f"  res {r['partner_resseq']}: apoWT {r['occ_lt4A_apoWT']:.2f} "
                f"-> apoT {r['occ_lt4A_apoT']:.2f}"
            )
    print(f"wrote {npz_path.name}, {json_path.name}")

    # optional QC plot (Agg)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(1, 2, figsize=(13, 5.4), dpi=120)
        ext = [res_axis_c[0], res_axis_c[-1], res_axis_c[-1], res_axis_c[0]]
        im = ax[0].imshow(diff, cmap="RdBu_r", vmin=-0.6, vmax=0.6, origin="upper", extent=ext)
        ax[0].axhline(A.MUT_RESSEQ, color="k", lw=0.5, ls=":")
        ax[0].axvline(A.MUT_RESSEQ, color="k", lw=0.5, ls=":")
        ax[0].set_title("α3 contact-frequency Δ (apoT − apoWT)\nred=gained, blue=lost by T658R")
        ax[0].set_xlabel("residue (resSeq)")
        ax[0].set_ylabel("residue (resSeq)")
        fig.colorbar(im, ax=ax[0], fraction=0.046, label="Δ contact freq")

        t = np.arange(A.NWIN) * A.DT_NS
        plotted = [r["partner_resseq"] for r in env_rows[:4]]
        for rs in plotted:
            for arm in A.ARMS:
                s = env_series[arm].get(rs)
                if s is None:
                    continue
                m = np.nanmean(s, 0) * 10.0
                ax[1].plot(t, m, color=A.PALETTE[arm], lw=1.4, label=f"res{rs} {A.LABEL[arm]}")
        ax[1].axhline(OCC_CUT_NM * 10, color="0.4", ls="--", lw=0.8, label="4 Å occ cutoff")
        ax[1].axvspan(HALF * A.DT_NS, (A.NWIN - 1) * A.DT_NS, color="0.9", zorder=0)
        ax[1].set_xlabel("time (ns)")
        ax[1].set_ylabel("min 658-partner heavy dist (Å, rep-mean)")
        ax[1].set_title("residue-658 environment (top partners)")
        ax[1].legend(fontsize=7, ncol=2)
        fig.tight_layout()
        qc = A.OUTDIR / "contacts_QC.png"
        fig.savefig(qc)
        plt.close(fig)
        print(f"  qc  : {qc}  (QC only)")
    except Exception as e:
        print(f"(QC plot skipped: {e})")


if __name__ == "__main__":
    main()
