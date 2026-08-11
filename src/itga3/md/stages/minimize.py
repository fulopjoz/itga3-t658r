"""Stage 03: energy minimisation.

The readiness check uses solute heavy atoms. Rigid-water constraint forces are
logged but are not used for the check. The stage writes a checkpoint, a portable
XML state, and a manifest.

References: Asthagiri et al. (2025), Feng et al. (2023), Hopkins et al. (2015),
and Miyamoto and Kollman (1992).
"""

from __future__ import annotations

import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "03_minimize"

# Fallback when the configuration omits the force limit.
_DEFAULT_MAX_FORCE_KJ_PER_MOL_NM = 100.0

# Residue names excluded from the solute-heavy force gate.
_WATER_RESNAMES = frozenset({"HOH", "WAT", "TIP", "TIP3", "TIP3P", "T3P", "SOL", "H2O", "TP3"})
_ION_RESNAMES = frozenset(
    {
        "NA",
        "NA+",
        "SOD",  # sodium (Amber NA / NA+, CHARMM SOD)
        "CL",
        "CL-",
        "CLA",  # chloride (Amber CL / CL-, CHARMM CLA)
        "K",
        "K+",
        "POT",  # potassium (Amber K / K+, CHARMM POT)
    }
)
_METAL_RESNAMES = frozenset({"MG", "MG2", "CA", "CA2", "MN", "MN2", "ZN", "ZN2"})
_EXCLUDED_RESNAMES = _WATER_RESNAMES | _ION_RESNAMES | _METAL_RESNAMES


def main() -> int:
    cfg = config.load_config()
    sys_dir = config.resolve_path(cfg, "paths.output_root") / "system"
    out_dir = config.ensure_dir(config.resolve_path(cfg, "paths.output_root") / "equilibration")

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)
    for f in ("system.xml", "topology.pdb", "positions.npy"):
        m.add_input(sys_dir / f, repo=REPO)

    import numpy as np
    from openmm import LangevinMiddleIntegrator, Platform, XmlSerializer
    from openmm.app import PDBFile, Simulation
    from openmm.unit import femtosecond, kelvin, kilojoules_per_mole, nanometer, picosecond

    # ---- Load system + topology ----
    print(f"[{STAGE}] loading system from {sys_dir.relative_to(REPO)}")
    system = XmlSerializer.deserialize((sys_dir / "system.xml").read_text())
    pdb = PDBFile(str(sys_dir / "topology.pdb"))

    # ---- Solute-heavy atom mask (gate basis) ----
    # Build ONCE from the topology. An atom is "solute heavy" iff it is NOT a
    # hydrogen AND its residue is NOT water / a monatomic ion / a structural
    # metal. We do NOT hardcode any water xml here - the water model is whatever
    # config `forcefield.water` selected at stage 02; we only key off residue
    # NAMES present in the written topology (water aliases are covered above).
    # H detection prefers element.symbol; falls back to a name-based heuristic
    # for any atom whose element didn't survive PDB round-trip.
    topo_atoms = list(pdb.topology.atoms())
    n_atoms_total = len(topo_atoms)

    def _is_hydrogen(atom) -> bool:
        el = atom.element
        if el is not None:
            return el.symbol == "H"
        # Fallback: PDB atom name like "H", "1H", "HB2" → strip leading digits.
        nm = atom.name.lstrip("0123456789")
        return nm[:1] == "H"

    solute_heavy_mask = np.zeros(n_atoms_total, dtype=bool)
    for idx, atom in enumerate(topo_atoms):
        resname = atom.residue.name.strip().upper()
        if resname in _EXCLUDED_RESNAMES:
            continue
        if _is_hydrogen(atom):
            continue
        solute_heavy_mask[idx] = True
    n_solute_heavy = int(solute_heavy_mask.sum())
    if n_solute_heavy == 0:
        # No solute heavy atoms means the topology is pure solvent/ions - the
        # gate would be undefined. This should never happen for a complex build.
        raise SystemExit(
            f"FATAL: solute-heavy atom mask is empty ({n_atoms_total} atoms, all "
            f"water/ion/metal/H). Cannot compute the minimisation force gate. "
            f"Check the stage-02 topology residue names."
        )
    print(
        f"[{STAGE}] solute-heavy gate basis: {n_solute_heavy} / {n_atoms_total} atoms "
        f"(excluded water/ions/metals + all H)"
    )

    # ---- Platform: pick best available, ABORT if no GPU when required ----
    gpu_required = config.must_get(cfg, "resources.gpu_required")
    platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    if gpu_required and "CUDA" not in platforms:
        raise SystemExit(
            f"FATAL: GPU required by config but no CUDA platform available.\n"
            f"  available: {platforms}\n"
            f"  On cluster: did you `module load cuda/13.0.0`?\n"
            f"  To override (e.g. minimisation on CPU is acceptable), set resources.gpu_required=false in config."
        )
    plat_name = "CUDA" if "CUDA" in platforms else ("OpenCL" if "OpenCL" in platforms else "CPU")
    platform = Platform.getPlatformByName(plat_name)
    print(f"[{STAGE}] using OpenMM platform: {plat_name}")

    # ---- Build a dummy integrator (only used for the Simulation object; doesn't run) ----
    integrator = LangevinMiddleIntegrator(
        config.must_get(cfg, "equilibration.temperature_K") * kelvin,
        1.0 / picosecond,
        2.0 * femtosecond,
    )
    sim = Simulation(pdb.topology, system, integrator, platform)
    sim.context.setPositions(pdb.positions)

    # ---- Pre-minimization energy ----
    state0 = sim.context.getState(getEnergy=True)
    pe0 = state0.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    print(f"[{STAGE}] pre-min potential energy:  {pe0:+.3e} kJ/mol")

    # ---- Iterative minimisation (L-BFGS restart escapes plateaus on huge systems) ----
    # Repeated minimizeEnergy() calls reset the L-BFGS approximation and improve
    # convergence on the large solvated system.
    #
    # loop until the max-force stops improving or we hit the round budget.
    tol = config.must_get(cfg, "equilibration.minimization_tolerance_kj_per_mol_nm")
    eq_block = cfg.get("equilibration", {})
    n_rounds = int(eq_block.get("minimization_rounds", 5))
    iters_per_round = int(eq_block.get("minimization_iters_per_round", 25000))

    def _force_stats():
        """Return (solute_heavy_max, solute_heavy_mean, all_atom_max,
        all_atom_mean, all_force_magnitudes).

        The gate uses the solute-heavy values; the all-atom values are reported
        for reference only (they are dominated by rigid-water SETTLE constraint
        forces - see module docstring)."""
        st = sim.context.getState(getForces=True)
        fm = np.linalg.norm(
            np.asarray(st.getForces(asNumpy=True).value_in_unit(kilojoules_per_mole / nanometer)),
            axis=1,
        )
        fm_solute = fm[solute_heavy_mask]
        return (
            float(fm_solute.max()),
            float(fm_solute.mean()),
            float(fm.max()),
            float(fm.mean()),
            fm,
        )

    print(
        f"[{STAGE}] iterative minimisation: up to {n_rounds} rounds × "
        f"{iters_per_round} iters (tol={tol} kJ/mol/nm)"
    )
    prev_max = None
    for rnd in range(1, n_rounds + 1):
        sim.minimizeEnergy(
            tolerance=tol * kilojoules_per_mole / nanometer,
            maxIterations=iters_per_round,
        )
        r_solute_max, r_solute_mean, r_all_max, r_all_mean, _ = _force_stats()
        pe_r = (
            sim.context.getState(getEnergy=True)
            .getPotentialEnergy()
            .value_in_unit(kilojoules_per_mole)
        )
        print(
            f"[{STAGE}]   round {rnd}/{n_rounds}: solute_heavy max={r_solute_max:.2e} "
            f"mean={r_solute_mean:.2e}  (all-atom max={r_all_max:.2e} "
            f"mean={r_all_mean:.2e}, rigid-water - not gated)  PE={pe_r:+.3e} kJ/mol",
            flush=True,
        )
        # Early exit if SOLUTE-HEAVY max-force fell below the warn threshold
        warn_thr = float(
            eq_block.get("post_min_max_force_warn_kj_per_mol_nm", _DEFAULT_MAX_FORCE_KJ_PER_MOL_NM)
        )
        if r_solute_max < warn_thr:
            print(
                f"[{STAGE}]   converged: solute-heavy max_force {r_solute_max:.1f} "
                f"< warn threshold {warn_thr}"
            )
            break
        # Plateau detection on the SOLUTE-HEAVY max: <5% improvement over a round
        if prev_max is not None and r_solute_max > 0.95 * prev_max:
            print(
                f"[{STAGE}]   plateau: solute-heavy max_force improved <5% "
                f"({prev_max:.1f} → {r_solute_max:.1f}); stopping rounds"
            )
            break
        prev_max = r_solute_max

    # ---- Post-minimization energy + forces ----
    state1 = sim.context.getState(getPositions=True, getForces=True, getEnergy=True)
    pe1 = state1.getPotentialEnergy().value_in_unit(kilojoules_per_mole)
    print(f"[{STAGE}] post-min potential energy: {pe1:+.3e} kJ/mol  (delta = {pe1 - pe0:+.3e})")

    (max_solute_force, mean_solute_force, max_all_force, mean_all_force, force_magnitudes) = (
        _force_stats()
    )
    # The gate uses solute heavy atoms. All-atom values
    # include rigid-water constraint forces and are logged for reference.
    #    print(f"[{STAGE}] GATE  max solute-heavy force:  {max_solute_force:.2e} kJ/mol/nm")
    print(f"[{STAGE}] GATE  mean solute-heavy force: {mean_solute_force:.2e} kJ/mol/nm")
    print(
        f"[{STAGE}] (ref) max all-atom force:      {max_all_force:.2e} kJ/mol/nm "
        f"(rigid-water SETTLE artifact - NOT gated)"
    )
    print(
        f"[{STAGE}] (ref) mean all-atom force:     {mean_all_force:.2e} kJ/mol/nm "
        f"(rigid-water SETTLE artifact - NOT gated)"
    )

    # ---- Diagnostic: top-15 highest-force SOLUTE-HEAVY atoms (chain/res/atom) ----
    # Tells us whether the residual is localised (a clash;
    # high max, low mean) or GLOBAL (system under-minimised; high mean). This is
    # the data we need to decide between "let stage 04 dt=1fs absorb it" and
    # "the system has a real geometry problem". Restricted to the solute-heavy
    # set so the list isn't swamped by ~constant high-force water oxygens.
    atoms = topo_atoms
    solute_idx = np.flatnonzero(solute_heavy_mask)
    # Rank the solute-heavy atoms by force, take the top 15 (highest first).
    order = solute_idx[np.argsort(force_magnitudes[solute_idx])[::-1]]
    top_idx = order[:15]
    print(f"[{STAGE}] top-15 highest-force SOLUTE-HEAVY atoms:")
    high_force_atoms = []
    for i in top_idx:
        a = atoms[int(i)]
        rec = {
            "atom_index": int(i),
            "force_kj_per_mol_nm": float(force_magnitudes[i]),
            "chain": a.residue.chain.id,
            "resname": a.residue.name,
            "resid": a.residue.id,
            "atom_name": a.name,
        }
        high_force_atoms.append(rec)
        print(
            f"[{STAGE}]   {force_magnitudes[i]:9.1f}  chain {a.residue.chain.id} "
            f"{a.residue.name}{a.residue.id}:{a.name}"
        )

    # Apply warning and abort limits to the solute-heavy maximum force.
    warn_threshold = float(
        eq_block.get("post_min_max_force_warn_kj_per_mol_nm", _DEFAULT_MAX_FORCE_KJ_PER_MOL_NM)
    )
    abort_threshold = float(eq_block.get("post_min_max_force_abort_kj_per_mol_nm", 1.0e5))

    # ---- Invariants ----
    positions = np.array([(p.x, p.y, p.z) for p in state1.getPositions().value_in_unit(nanometer)])
    if np.any(np.isnan(positions)):
        raise SystemExit("FATAL: NaN in positions after minimisation.")
    if pe1 > -1e5:
        raise SystemExit(
            f"FATAL: post-min energy {pe1:.3e} kJ/mol is implausibly high "
            f"(expected < -1e5 for solvated proteins)."
        )
    if pe1 > pe0:
        raise SystemExit(
            f"FATAL: minimisation INCREASED energy ({pe0:.3e} → {pe1:.3e}). "
            f"Something is fundamentally wrong with the system."
        )
    if max_solute_force > abort_threshold:
        raise SystemExit(
            f"FATAL: max SOLUTE-HEAVY per-atom force {max_solute_force:.1f} > ABORT "
            f"threshold {abort_threshold:.0f} kJ/mol/nm - un-relaxable clash / explosion. "
            f"Highest-force solute atom: chain {high_force_atoms[0]['chain']} "
            f"{high_force_atoms[0]['resname']}{high_force_atoms[0]['resid']}:"
            f"{high_force_atoms[0]['atom_name']}. Inspect stage 02 system build."
        )
    if max_solute_force > warn_threshold:
        print(
            f"[{STAGE}] ⚠ WARNING: max SOLUTE-HEAVY per-atom force {max_solute_force:.1f} "
            f"> warn threshold {warn_threshold:.0f} kJ/mol/nm."
        )
        print(
            f"[{STAGE}]   Continuing: stage 04 starts at dt=1 fs with "
            f"restraints. "
            f"The stage-04 checks remain active."
        )
        print(
            f"[{STAGE}]   If stage 04 NaNs, the top-15 high-force solute atoms above identify "
            f"the source."
        )

    # ---- Write outputs ----
    out_pdb = out_dir / "minimized.pdb"
    with open(out_pdb, "w") as f:
        PDBFile.writeFile(sim.topology, state1.getPositions(), f)

    # Portable state XML (cross-platform archival, ~150 MB).
    out_state = out_dir / "minimized_state.xml"
    out_state.write_text(XmlSerializer.serialize(state1))

    # Binary checkpoint (fast resume; same OpenMM build + same GPU + same driver).
    # Save both checkpoint formats for resume and archival use.
    out_chk = out_dir / "minimized.chk"
    sim.saveCheckpoint(str(out_chk))

    log_csv = out_dir / "minimization_log.csv"
    log_csv.write_text(
        "step,potential_energy_kj_per_mol,"
        "max_solute_heavy_force_kj_per_mol_nm,max_all_atom_force_kj_per_mol_nm\n"
        f"pre,{pe0:.6e},,\n"
        f"post,{pe1:.6e},{max_solute_force:.6e},{max_all_force:.6e}\n"
    )

    for p in (out_pdb, out_chk, out_state, log_csv):
        m.add_output(p, repo=REPO)
    m.invariants["pre_min_energy_kj_per_mol"] = pe0
    m.invariants["post_min_energy_kj_per_mol"] = pe1
    m.invariants["energy_decreased"] = bool(pe1 < pe0)
    m.invariants["no_nan_in_positions"] = True
    # GATE basis: solute heavy atoms only (protein, no water/ion/metal/H).
    m.invariants["n_atoms_total"] = n_atoms_total
    m.invariants["n_solute_heavy_atoms"] = n_solute_heavy
    m.invariants["max_solute_heavy_force_kj_per_mol_nm"] = max_solute_force
    m.invariants["mean_solute_heavy_force_kj_per_mol_nm"] = mean_solute_force
    # All-atom (rigid-water SETTLE artifact): reported for reference, NOT gated.
    m.invariants["max_all_atom_force_kj_per_mol_nm"] = max_all_force
    m.invariants["mean_all_atom_force_kj_per_mol_nm"] = mean_all_force
    m.invariants["max_force_warn_threshold_kj_per_mol_nm"] = warn_threshold
    m.invariants["max_force_abort_threshold_kj_per_mol_nm"] = abort_threshold
    # Warn/abort decisions are made on the SOLUTE-HEAVY force.
    m.invariants["max_force_warn_exceeded"] = bool(max_solute_force > warn_threshold)
    m.invariants["force_gate_basis"] = "solute_heavy_atoms"
    m.invariants["top_high_force_atoms"] = high_force_atoms
    m.mark_done()
    m.write(out_dir / "manifest_03_minimize.json")
    print(f"[{STAGE}] ✓ wrote {out_pdb.relative_to(REPO)}, {out_chk.name}, {out_state.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
