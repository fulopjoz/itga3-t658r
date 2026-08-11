"""Stage 06: production molecular dynamics.

The stage starts from ``npt.chk`` so the barostat state is retained. Hydrogen
mass repartitioning is optional and is applied only when enabled. Each replica
writes a trajectory, checkpoints, a final PDB, and a manifest.

References: Hopkins et al. (2015), Feng et al. (2023), and Zhang et al.
(2019).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "06_produce"

# Default HMR settings. Configuration values take precedence.
_DEFAULT_HMR_FACTOR_AMU = 2.016
_DEFAULT_DT_FS_WITH_HMR = 3.0
_DEFAULT_DT_FS_WITHOUT_HMR = 2.0

# Residue names whose H masses should NOT be repartitioned. Waters are
# constrained by SETTLE and have fixed mass distributions; ions never have H.
_HMR_SKIP_RESIDUES = {
    "HOH",
    "WAT",
    "TIP",
    "TIP3",
    "TIP4",
    "TP3",
    "NA",
    "NA+",
    "CL",
    "CL-",
    "K",
    "K+",
    "MG",
    "MG2",
    "CA",
    "CA2",
    "ZN",
    "ZN2",
    "MN",
    "MN2",
    "FE",
    "FE2",
    "FE3",
}

_BACKBONE_HEAVY = {"CA", "C", "N", "O"}


def _add_zero_strength_restraints(system, positions, atoms):
    """Add two zero-strength CustomExternalForces matching stage 05's layout.

    Required so that `loadCheckpoint(npt.chk)` finds an identical System.
    Anchors are populated from `positions` (the npt.pdb post-NPT frame);
    since both global parameters k_bb and k_sc start at 0, the anchor
    coordinates have no physical effect.

    Returns (n_backbone, n_sidechain).
    """
    from openmm import CustomExternalForce
    from openmm.unit import kilojoules_per_mole, nanometer

    # periodicdistance() = minimum-image distance, matching stages 04/05. These are
    # zero-strength in production (k stays 0) but kept image-safe for consistency and
    # in case a caller ever activates them.
    f_bb = CustomExternalForce("0.5*k_bb*periodicdistance(x, y, z, x0, y0, z0)^2")
    f_bb.addGlobalParameter("k_bb", 0.0 * kilojoules_per_mole / nanometer**2)
    f_bb.addPerParticleParameter("x0")
    f_bb.addPerParticleParameter("y0")
    f_bb.addPerParticleParameter("z0")

    f_sc = CustomExternalForce("0.5*k_sc*periodicdistance(x, y, z, x0, y0, z0)^2")
    f_sc.addGlobalParameter("k_sc", 0.0 * kilojoules_per_mole / nanometer**2)
    f_sc.addPerParticleParameter("x0")
    f_sc.addPerParticleParameter("y0")
    f_sc.addPerParticleParameter("z0")

    n_bb = 0
    n_sc = 0
    for atom in atoms:
        if atom.residue.chain.id not in ("A", "B"):
            continue
        if atom.residue.name.upper() in _HMR_SKIP_RESIDUES:
            continue
        if atom.element is not None and atom.element.symbol == "H":
            continue
        x, y, z = positions[atom.index].value_in_unit(nanometer)
        if atom.name in _BACKBONE_HEAVY:
            f_bb.addParticle(atom.index, [x, y, z])
            n_bb += 1
        else:
            f_sc.addParticle(atom.index, [x, y, z])
            n_sc += 1

    system.addForce(f_bb)
    system.addForce(f_sc)
    return n_bb, n_sc


def _apply_hmr(system, topology, hmr_factor_amu):
    """Apply Hopkins-2015 Hydrogen Mass Repartitioning to an existing System.

    For every covalent H-X bond in the topology where the residue is solute
    (not water, not a monatomic ion):
      - transfer `hmr_factor_amu` from the heavy parent to the H
      - this preserves the total mass but slows the H-mode vibration enough
        to use 4 fs without violating the harmonic Nyquist limit

    Returns the number of H atoms repartitioned.

    Note: this manipulates `system` in place. After the Context is built,
    a `reinitialize(preserveState=True)` is required to propagate the
    modified masses into the kernel.
    """
    from openmm.unit import amu

    n_repartitioned = 0
    seen = set()

    for bond in topology.bonds():
        atom1, atom2 = bond
        if atom1.element is None or atom2.element is None:
            continue

        if atom1.element.symbol == "H" and atom2.element.symbol != "H":
            h, parent = atom1, atom2
        elif atom2.element.symbol == "H" and atom1.element.symbol != "H":
            h, parent = atom2, atom1
        else:
            continue

        if parent.residue.name.upper() in _HMR_SKIP_RESIDUES:
            continue
        if h.index in seen:
            continue
        seen.add(h.index)

        p_mass = system.getParticleMass(parent.index).value_in_unit(amu)
        h_mass = system.getParticleMass(h.index).value_in_unit(amu)
        system.setParticleMass(parent.index, (p_mass - hmr_factor_amu) * amu)
        system.setParticleMass(h.index, (h_mass + hmr_factor_amu) * amu)
        n_repartitioned += 1

    return n_repartitioned


def _is_bulk_solvent_or_counterion(atom):
    """Return True for atoms omitted from visualization-oriented dry snapshots."""
    resname = atom.residue.name.upper()
    if resname in {"HOH", "WAT", "TIP", "TIP3", "TIP4", "TP3"}:
        return True
    if atom.element is not None and atom.element.symbol in {"Na", "Cl", "K"}:
        return True
    return False


def _write_joined_dry_pdb(topology, positions, box_vectors, out_path):
    """Write a PBC-reimaged dry PDB for visualization.

    OpenMM reporters may image separate molecules into different periodic copies.
    That is valid physics, but it makes final PDBs look as if domains or metals
    separated. This joins every non-anchor solute chain to the minimum image
    nearest chain A, then removes water/counterions before writing.
    """
    import numpy as np
    from openmm import Vec3
    from openmm.app import Modeller, PDBFile
    from openmm.unit import nanometer

    pos_nm = np.array([(p.x, p.y, p.z) for p in positions.value_in_unit(nanometer)], dtype=float)
    box_nm = np.array([(v.x, v.y, v.z) for v in box_vectors.value_in_unit(nanometer)], dtype=float)
    if box_nm.shape != (3, 3) or abs(np.linalg.det(box_nm)) < 1e-12:
        joined = pos_nm
    else:
        solute_groups = {}
        for atom in topology.atoms():
            if _is_bulk_solvent_or_counterion(atom):
                continue
            chain_id = atom.residue.chain.id or f"chain_{atom.residue.chain.index}"
            solute_groups.setdefault(chain_id, []).append(atom.index)

        if solute_groups:
            anchor_id = (
                "A"
                if "A" in solute_groups
                else max(solute_groups, key=lambda k: len(solute_groups[k]))
            )
            anchor = np.asarray(solute_groups[anchor_id], dtype=int)
            anchor_com = pos_nm[anchor].mean(axis=0)
            inv_box = np.linalg.inv(box_nm)
            joined = pos_nm.copy()
            for chain_id, indices in solute_groups.items():
                if chain_id == anchor_id:
                    continue
                idx = np.asarray(indices, dtype=int)
                delta = joined[idx].mean(axis=0) - anchor_com
                shift = np.round(delta @ inv_box) @ box_nm
                joined[idx] -= shift
        else:
            joined = pos_nm

    joined_positions = [Vec3(float(x), float(y), float(z)) for x, y, z in joined] * nanometer
    modeller = Modeller(topology, joined_positions)
    modeller.delete(
        [atom for atom in modeller.topology.atoms() if _is_bulk_solvent_or_counterion(atom)]
    )
    with open(out_path, "w") as handle:
        PDBFile.writeFile(modeller.topology, modeller.positions, handle, keepIds=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replica", type=int, required=True, help="1-indexed replica number")
    args = parser.parse_args()

    cfg = config.load_config()
    eq_dir = config.resolve_path(cfg, "paths.output_root") / "equilibration"
    sys_dir = config.resolve_path(cfg, "paths.output_root") / "system"
    out_dir = config.ensure_dir(
        config.resolve_path(cfg, "paths.output_root") / "production" / f"rep_{args.replica}"
    )

    seeds = config.must_get(cfg, "replicas.seeds")
    n_replicas = config.must_get(cfg, "replicas.count")
    if not (1 <= args.replica <= n_replicas):
        raise SystemExit(f"FATAL: --replica must be 1..{n_replicas}, got {args.replica}")
    seed = seeds[args.replica - 1]

    m = manifest.make_manifest(f"{STAGE}_rep{args.replica}", cfg["_text"], REPO)
    for f in ("npt.pdb",):
        m.add_input(eq_dir / f, repo=REPO)
    m.add_input(sys_dir / "system.xml", repo=REPO)

    import numpy as np
    from openmm import (
        LangevinMiddleIntegrator,
        MonteCarloBarostat,
        Platform,
        XmlSerializer,
    )
    from openmm.app import CheckpointReporter, DCDReporter, PDBFile, Simulation, StateDataReporter
    from openmm.unit import bar, femtosecond, kelvin, nanometer, picosecond

    # ---- Load system + topology ----
    system = XmlSerializer.deserialize((sys_dir / "system.xml").read_text())
    pdb = PDBFile(str(eq_dir / "npt.pdb"))

    T = config.must_get(cfg, "production.temperature_K") * kelvin
    P = config.must_get(cfg, "production.pressure_bar") * bar

    # ---- HMR config (Hopkins 2015) ----
    prod_cfg = cfg.get("production", {})
    use_hmr = bool(prod_cfg.get("use_hmr", False))
    hmr_factor = float(prod_cfg.get("hmr_factor_amu", _DEFAULT_HMR_FACTOR_AMU))

    # ---- Pick timestep ----
    if "timestep_fs" in prod_cfg:
        dt_fs = float(prod_cfg["timestep_fs"])
    else:
        dt_fs = _DEFAULT_DT_FS_WITH_HMR if use_hmr else _DEFAULT_DT_FS_WITHOUT_HMR
        print(
            f"[{STAGE}] no production.timestep_fs in config; defaulting to {dt_fs} fs "
            f"(use_hmr={use_hmr})"
        )
    if dt_fs > 3.0 and not use_hmr:
        print(
            f"[{STAGE}] WARNING: dt={dt_fs} fs without HMR exceeds the 3 fs limit; this may fail."
        )
    dt = dt_fs * femtosecond

    # ---- Determine resume vs fresh-start ----
    rolling_chks = sorted(out_dir.glob("prod_ns*.chk"))
    legacy_chk = out_dir / "checkpoint.chk"  # Legacy single-file checkpoint
    resume_chk = None
    if rolling_chks:
        resume_chk = rolling_chks[-1]
    elif legacy_chk.exists():
        resume_chk = legacy_chk

    npt_state_xml = eq_dir / "npt_state.xml"

    # ---- Build System structure matching stage 05's layout ----
    # Stage 05 wrote npt.chk against [clean system.xml] + CEF_bb + CEF_sc +
    # MonteCarloBarostat (no HMR). Build that same shape now.
    n_bb_dummy, n_sc_dummy = _add_zero_strength_restraints(
        system, pdb.positions, list(pdb.topology.atoms())
    )
    system.addForce(MonteCarloBarostat(P, T, 25))
    print(
        f"[{STAGE}] System composition: clean + CEF_bb (n={n_bb_dummy}) + "
        f"CEF_sc (n={n_sc_dummy}) + MonteCarloBarostat"
    )

    # ---- HMR pre-load handling ----
    # For RESUME: apply HMR before building Sim so the System matches the
    # on-disk prod_ns{N:04d}.chk's expected System shape (which had HMR
    # masses, since this stage wrote it after applying HMR).
    # For FRESH: defer HMR until AFTER loadCheckpoint(npt.chk) - npt.chk was
    # written with standard (non-HMR) masses by stage 05.
    pre_load_hmr_applied = False
    if resume_chk is not None and use_hmr:
        n_h_repartitioned = _apply_hmr(system, pdb.topology, hmr_factor)
        pre_load_hmr_applied = True
        print(
            f"[{STAGE}] HMR applied PRE-load for resume: {n_h_repartitioned} H atoms "
            f"repartitioned, factor = {hmr_factor} amu"
        )
    else:
        n_h_repartitioned = 0

    # ---- Platform ----
    platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    if config.must_get(cfg, "resources.gpu_required") and "CUDA" not in platforms:
        raise SystemExit("FATAL: GPU required but CUDA platform not available for production.")
    plat_name = "CUDA" if "CUDA" in platforms else "CPU"
    platform = Platform.getPlatformByName(plat_name)
    props = {"Precision": "mixed"} if plat_name == "CUDA" else {}
    print(f"[{STAGE}] replica {args.replica}, seed {seed}, platform {plat_name}, dt {dt_fs} fs")

    # ---- Integrator (seeded) ----
    integrator = LangevinMiddleIntegrator(T, 1.0 / picosecond, dt)
    integrator.setRandomNumberSeed(seed)

    sim = Simulation(pdb.topology, system, integrator, platform, props)

    # ---- Load checkpoint ----
    if resume_chk is not None:
        print(f"[{STAGE}] resuming production from {resume_chk.relative_to(REPO)}")
        sim.loadCheckpoint(str(resume_chk))
        steps_done = sim.currentStep
        # HMR already applied above (pre-load) if use_hmr.
    else:
        # A fresh run uses the portable state XML. It carries positions,
        # velocities, and the periodic box without tying the run to a GPU
        # checkpoint format. The barostat trial-volume history is not stored.
        if not npt_state_xml.exists():
            raise SystemExit(
                f"FATAL: stage 05 state XML missing at {npt_state_xml}. "
                f"Re-run stage 05 to regenerate npt_state.xml."
            )
        m.add_input(npt_state_xml, repo=REPO)
        print(f"[{STAGE}] loading stage-05 state (portable XML): {npt_state_xml.relative_to(REPO)}")
        sim.loadState(str(npt_state_xml))

        # FRESH-start: apply HMR after load + reinitialize.
        if use_hmr:
            n_h_repartitioned = _apply_hmr(system, pdb.topology, hmr_factor)
            sim.context.reinitialize(preserveState=True)
            print(
                f"[{STAGE}] HMR applied POST-load: {n_h_repartitioned} H atoms "
                f"repartitioned, factor = {hmr_factor} amu (Hopkins 2015)"
            )
        else:
            print(f"[{STAGE}] HMR disabled (production.use_hmr=false)")

        # Re-seed velocities for this replica (deterministic per seed).
        sim.context.setVelocitiesToTemperature(T, seed)
        steps_done = 0

    # ---- Reporters ----
    dcd_interval_ps = config.must_get(cfg, "production.dcd_interval_ps")
    chk_interval_ns = config.must_get(cfg, "production.checkpoint_interval_ns")
    dt_ps = dt.value_in_unit(picosecond)
    dcd_interval_steps = max(1, int(round(dcd_interval_ps / dt_ps)))
    chk_interval_steps = max(1, int(round(chk_interval_ns * 1000.0 / dt_ps)))

    rolling_latest = out_dir / "checkpoint.chk"
    is_resume = resume_chk is not None
    sim.reporters.append(
        DCDReporter(str(out_dir / "traj.dcd"), dcd_interval_steps, append=is_resume)
    )
    sim.reporters.append(
        StateDataReporter(
            str(out_dir / "log.csv"),
            dcd_interval_steps,
            step=True,
            time=True,
            potentialEnergy=True,
            kineticEnergy=True,
            totalEnergy=True,
            temperature=True,
            volume=True,
            density=True,
            speed=True,
            append=is_resume,
        )
    )
    sim.reporters.append(CheckpointReporter(str(rolling_latest), chk_interval_steps))

    # ---- Run ----
    total_ns = config.must_get(cfg, "production.duration_ns")
    n_total_steps = int(round(total_ns * 1000.0 / dt_ps))
    n_remaining = n_total_steps - steps_done
    if n_remaining <= 0:
        print(
            f"[{STAGE}] replica {args.replica} already at {steps_done} steps "
            f"(target {n_total_steps}); skipping"
        )
    else:
        print(f"[{STAGE}] running {n_remaining} steps ({n_remaining * dt_ps / 1000.0:.2f} ns)")

    # Step in chunks of chk_interval_ns; at each boundary write a numbered
    # archival checkpoint (prod_ns{N:04d}.chk) and check invariants.
    chunk_steps = chk_interval_steps
    done_this_run = 0
    while done_this_run < n_remaining:
        to_do = min(chunk_steps, n_remaining - done_this_run)
        sim.step(to_do)
        done_this_run += to_do

        # Invariant checks
        st = sim.context.getState(getPositions=True, getEnergy=True)
        pos = np.array([(p.x, p.y, p.z) for p in st.getPositions().value_in_unit(nanometer)])
        if np.any(np.isnan(pos)):
            raise SystemExit(
                f"FATAL: NaN in production replica {args.replica} after "
                f"{done_this_run} additional steps."
            )
        max_dist = float(np.max(np.abs(pos)))
        max_allowed = config.must_get(cfg, "invariants.max_atom_distance_from_origin_nm")
        if max_dist > max_allowed:
            raise SystemExit(
                f"FATAL: atom {max_dist:.1f} nm from origin (limit {max_allowed} nm) - fly-away."
            )

        # Save numbered archival checkpoint at this boundary.
        cumulative_ns = (steps_done + done_this_run) * dt_ps / 1000.0
        ns_int = int(round(cumulative_ns))
        archival_chk = out_dir / f"prod_ns{ns_int:04d}.chk"
        sim.saveCheckpoint(str(archival_chk))

    # ---- Final state + outputs ----
    final_state = sim.context.getState(getPositions=True, getVelocities=True, getEnergy=True)
    final_pdb = out_dir / "prod_final.pdb"
    with open(final_pdb, "w") as f:
        PDBFile.writeFile(sim.topology, final_state.getPositions(), f)
    final_joined_dry_pdb = out_dir / "prod_final_joined_dry.pdb"
    _write_joined_dry_pdb(
        sim.topology,
        final_state.getPositions(),
        final_state.getPeriodicBoxVectors(),
        final_joined_dry_pdb,
    )
    final_state_xml = out_dir / "prod_state.xml"
    final_state_xml.write_text(XmlSerializer.serialize(final_state))

    # Hash everything we wrote.
    outputs_to_hash = [
        out_dir / "traj.dcd",
        out_dir / "log.csv",
        final_pdb,
        final_joined_dry_pdb,
        final_state_xml,
        rolling_latest,
    ]
    outputs_to_hash.extend(sorted(out_dir.glob("prod_ns*.chk")))
    for p in outputs_to_hash:
        if p.exists():
            m.add_output(p, repo=REPO)

    m.invariants["seed"] = int(seed)
    m.invariants["timestep_fs"] = float(dt_fs)
    m.invariants["use_hmr"] = bool(use_hmr)
    m.invariants["hmr_factor_amu"] = float(hmr_factor)
    m.invariants["n_hydrogens_repartitioned"] = int(n_h_repartitioned)
    m.invariants["hmr_applied_pre_load"] = bool(pre_load_hmr_applied)
    m.invariants["n_dummy_backbone_restraints"] = int(n_bb_dummy)
    m.invariants["n_dummy_sidechain_restraints"] = int(n_sc_dummy)
    m.invariants["duration_ns"] = float(total_ns)
    m.invariants["steps_completed"] = int(n_total_steps)
    m.invariants["no_nan"] = True
    m.mark_done()
    m.write(out_dir / "manifest.json")
    print(f"[{STAGE}] ✓ replica {args.replica} done, wrote {out_dir.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
