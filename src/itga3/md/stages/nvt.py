"""Stage 04: NVT equilibration.

Two restrained substages run at 1 fs. Backbone and side-chain restraints use
the independent global parameters ``k_bb`` and ``k_sc``. The stage writes a
checkpoint, an XML state, and a manifest.

References: Asthagiri et al. (2025), Feng et al. (2023), and Zhang et al.
(2019).
"""

from __future__ import annotations

import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "04_equilibrate_nvt"

# Defaults used when the configuration omits the NVT substages.
_DEFAULT_SUBSTAGES = {
    "4a": {
        "duration_ps": 125.0,
        "dt_fs": 1.0,
        "k_bb_kj_per_mol_nm2": 4000.0,
        "k_sc_kj_per_mol_nm2": 2000.0,
    },
    "4b": {
        "duration_ps": 125.0,
        "dt_fs": 1.0,
        "k_bb_kj_per_mol_nm2": 2000.0,
        "k_sc_kj_per_mol_nm2": 1000.0,
    },
}


# Names of heavy backbone atoms in protein residues
_BACKBONE_HEAVY = {"CA", "C", "N", "O"}
# Dedicated force group for the position restraints, so their energy can be read in
# isolation for the t=0 anchor sanity check. Group 0 holds all the physical forces;
# nothing else in NVT uses group 1.
_RESTRAINT_FORCE_GROUP = 1
# Residue names we should NOT restrain (waters and common monatomic ions)
_NON_SOLUTE_RESIDUES = {
    # Water
    "HOH",
    "WAT",
    "TIP",
    "TIP3",
    "TIP4",
    "TP3",
    # Common ions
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


def _add_solute_restraints(system, positions, atoms):
    """Add TWO harmonic-position-restraint CustomExternalForces: one for backbone
    heavy atoms (global parameter `k_bb`), one for sidechain heavy atoms (`k_sc`).

    Initial values of k_bb and k_sc are set to 0; callers must
    `sim.context.setParameter("k_bb", ...)` / `setParameter("k_sc", ...)` to
    activate the restraints before stepping.

    Returns (n_backbone_restrained, n_sidechain_restrained).

    Notes:
      - Restrains atoms on chains "A" and "B" (the solute heterodimer) only.
      - Skips waters, common ions, and hydrogens (only heavy atoms).
      - Anchors at the *current* positions (post-minimisation typically).
    """
    from openmm import CustomExternalForce
    from openmm.unit import kilojoules_per_mole, nanometer

    # periodicdistance() uses the minimum-image distance for PBC restraints.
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
        # Skip waters + monatomic ions
        if atom.residue.name.upper() in _NON_SOLUTE_RESIDUES:
            continue
        # Skip hydrogens
        if atom.element is not None and atom.element.symbol == "H":
            continue

        x, y, z = positions[atom.index].value_in_unit(nanometer)
        if atom.name in _BACKBONE_HEAVY:
            f_bb.addParticle(atom.index, [x, y, z])
            n_bb += 1
        else:
            f_sc.addParticle(atom.index, [x, y, z])
            n_sc += 1

    # Put both restraints in a dedicated force group so the t=0 anchor energy can be
    # read in isolation (see _assert_restraints_anchored). Default getState() still
    # sums all groups, so total-energy reporting is unaffected.
    f_bb.setForceGroup(_RESTRAINT_FORCE_GROUP)
    f_sc.setForceGroup(_RESTRAINT_FORCE_GROUP)
    system.addForce(f_bb)
    system.addForce(f_sc)
    return n_bb, n_sc


def _assert_restraints_anchored(sim, n_restrained, k_bb, label):
    """Check the restraint-only energy after activating restraints."""
    from openmm.unit import kilojoules_per_mole

    if n_restrained == 0 or k_bb <= 0:
        return
    e = (
        sim.context.getState(getEnergy=True, groups={_RESTRAINT_FORCE_GROUP})
        .getPotentialEnergy()
        .value_in_unit(kilojoules_per_mole)
    )
    per_atom = e / max(1, n_restrained)
    print(
        f"[{STAGE}]   restraint anchor check @ {label}: "
        f"E_restraint={e:.3e} kJ/mol ({per_atom:.2f}/atom, n={n_restrained})"
    )
    if per_atom > 500.0:
        raise SystemExit(
            f"FATAL: restraint anchor energy {per_atom:.1f} kJ/mol/atom at '{label}' "
            f"(total {e:.3e}) - references are NOT image-consistent with positions. "
            f"This is the periodic-image restraint bug; verify the CustomExternalForce "
            f"uses periodicdistance(x,y,z,x0,y0,z0)^2, not naive (x-x0)^2."
        )


def _step_with_invariants(sim, n_steps, check_interval, label="step", max_dist_nm=1000.0):
    """Step in chunks of check_interval; abort on NaN / fly-away.

    This is a safety net - if it ever fires, the substage parameters are
    wrong (k too high, dt too coarse, or the minimisation gate failed).

    max_dist_nm comes from invariants.max_atom_distance_from_origin_nm (default
    1000, matching stage 06): a SMALL hardcoded limit false-fires on PBC because
    getState returns unwrapped coords that diffuse past it (documented bug).
    """
    import numpy as np
    from openmm.unit import nanometer

    done = 0
    while done < n_steps:
        chunk = min(check_interval, n_steps - done)
        sim.step(chunk)
        done += chunk
        st = sim.context.getState(getPositions=True)
        pos = np.array([(p.x, p.y, p.z) for p in st.getPositions().value_in_unit(nanometer)])
        if np.any(np.isnan(pos)):
            raise SystemExit(f"FATAL: NaN detected during {label} after {done} steps.")
        if np.max(np.abs(pos)) > max_dist_nm:
            raise SystemExit(
                f"FATAL: atom > {max_dist_nm} nm from origin during {label} after {done} steps (fly-away)."
            )


def _resolve_substages(cfg):
    """Read substage schedule from config; fall back to CHARMM-GUI defaults.

    Looks for `equilibration.nvt.substage_4a` and `..._4b`. If either is
    missing, uses the defaults above.
    """
    nvt_cfg = cfg.get("equilibration", {}).get("nvt", {})
    out = []
    for key in ("substage_4a", "substage_4b"):
        spec = nvt_cfg.get(key)
        if spec is None:
            spec = _DEFAULT_SUBSTAGES[key.split("_")[-1]]
            print(f"[{STAGE}] no equilibration.nvt.{key} in config; using default {spec}")
        # Coerce to floats - config may have ints
        out.append(
            {
                "label": key,
                "duration_ps": float(spec["duration_ps"]),
                "dt_fs": float(spec["dt_fs"]),
                "k_bb_kj_per_mol_nm2": float(spec["k_bb_kj_per_mol_nm2"]),
                "k_sc_kj_per_mol_nm2": float(spec["k_sc_kj_per_mol_nm2"]),
            }
        )
    return out


def main() -> int:
    cfg = config.load_config()
    eq_dir = config.resolve_path(cfg, "paths.output_root") / "equilibration"
    sys_dir = config.resolve_path(cfg, "paths.output_root") / "system"

    if not (eq_dir / "minimized.pdb").exists():
        raise SystemExit(f"FATAL: stage 03 output missing at {eq_dir}/minimized.pdb")

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)
    m.add_input(eq_dir / "minimized.pdb", repo=REPO)
    m.add_input(sys_dir / "system.xml", repo=REPO)

    import numpy as np
    from openmm import LangevinMiddleIntegrator, Platform, XmlSerializer
    from openmm.app import PDBFile, Simulation, StateDataReporter
    from openmm.unit import femtosecond, kelvin, kilojoules_per_mole, nanometer, picosecond

    # ---- Load system + topology + minimised positions ----
    print(f"[{STAGE}] loading system + minimised state")
    system = XmlSerializer.deserialize((sys_dir / "system.xml").read_text())
    pdb = PDBFile(str(eq_dir / "minimized.pdb"))

    chk_path = eq_dir / "minimized.chk"
    state_xml_path = eq_dir / "minimized_state.xml"
    use_chk = chk_path.exists()
    if use_chk:
        print(f"[{STAGE}] will resume from binary checkpoint: {chk_path.name}")
        m.add_input(chk_path, repo=REPO)
    elif state_xml_path.exists():
        print(
            f"[{STAGE}] no binary checkpoint; falling back to portable state XML: {state_xml_path.name}"
        )
        m.add_input(state_xml_path, repo=REPO)
    else:
        raise SystemExit(
            f"FATAL: stage 03 left neither {chk_path.name} nor {state_xml_path.name} in {eq_dir}. "
            f"Re-run stage 03 to produce a resumable state."
        )

    # ---- Platform ----
    platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    if config.must_get(cfg, "resources.gpu_required") and "CUDA" not in platforms:
        raise SystemExit("FATAL: GPU required but CUDA platform not available.")
    plat_name = "CUDA" if "CUDA" in platforms else "CPU"
    platform = Platform.getPlatformByName(plat_name)
    print(f"[{STAGE}] platform: {plat_name}")

    # ---- Protocol - CHARMM-GUI 2-substage gentle release ----
    T = config.must_get(cfg, "equilibration.temperature_K") * kelvin
    substages = _resolve_substages(cfg)
    nvt_cfg = cfg.get("equilibration", {}).get("nvt", {})
    report_interval = int(nvt_cfg.get("report_interval_steps", 5000))

    # Integrator dt is set from the FIRST substage. Substages with the same
    # dt run in one Simulation; if a substage has a different dt, the
    # integrator dt has to be updated (handled below per substage).
    initial_dt = substages[0]["dt_fs"] * femtosecond
    integrator = LangevinMiddleIntegrator(T, 1.0 / picosecond, initial_dt)
    sim = Simulation(pdb.topology, system, integrator, platform)

    # ---- Load the post-minimisation state (positions + box) ----
    # Use position anchors from the loaded state (NOT from the PDB, which may
    # have been written without sub-Angstrom precision).
    if use_chk:
        sim.loadCheckpoint(str(chk_path))
    else:
        min_state = XmlSerializer.deserialize(state_xml_path.read_text())
        sim.context.setState(min_state)

    # ---- Add solute restraints (anchored at the loaded positions) ----
    pos_now = sim.context.getState(getPositions=True).getPositions()
    n_bb, n_sc = _add_solute_restraints(system, pos_now, list(pdb.topology.atoms()))
    # CustomExternalForce was added AFTER Simulation construction - must rebuild
    # the Context so the new force is in scope. preserveState=True keeps the
    # positions and box vectors.
    sim.context.reinitialize(preserveState=True)
    print(f"[{STAGE}] solute restraints added: backbone n={n_bb}, sidechain n={n_sc}")

    # ---- Set Langevin to TARGET T = 310 K from step 1 (no 5 K pre-therm) ----
    integrator.setTemperature(T)
    # The minimized state has zero velocity. Langevin dynamics thermalizes it at
    # the target temperature without a separate low-temperature phase.

    # An optional restrained pre-minimisation can be enabled in the NVT config.
    # It relaxes residual local contacts while the backbone and side-chain
    # anchors keep the starting model near its deposited coordinates.
    pre_min_iters = int(nvt_cfg.get("pre_minimization_iters", 0))
    if pre_min_iters > 0:
        first = substages[0]
        sim.context.setParameter(
            "k_bb", first["k_bb_kj_per_mol_nm2"] * kilojoules_per_mole / nanometer**2
        )
        sim.context.setParameter(
            "k_sc", first["k_sc_kj_per_mol_nm2"] * kilojoules_per_mole / nanometer**2
        )
        _assert_restraints_anchored(
            sim, n_bb + n_sc, first["k_bb_kj_per_mol_nm2"], "pre-minimization"
        )
        print(f"[{STAGE}] restrained pre-minimization: {pre_min_iters} iterations")
        sim.minimizeEnergy(
            tolerance=config.must_get(cfg, "equilibration.minimization_tolerance_kj_per_mol_nm")
            * kilojoules_per_mole
            / nanometer,
            maxIterations=pre_min_iters,
        )
        pre_min_state = sim.context.getState(getPositions=True)
        pre_min_positions = np.asarray(pre_min_state.getPositions().value_in_unit(nanometer))
        if np.any(np.isnan(pre_min_positions)):
            raise SystemExit("FATAL: NaN after restrained NVT pre-minimization.")

    # ---- Reporters ----
    log_csv = eq_dir / "nvt_log.csv"
    sim.reporters.append(
        StateDataReporter(
            str(log_csv),
            report_interval,
            step=True,
            time=True,
            potentialEnergy=True,
            kineticEnergy=True,
            totalEnergy=True,
            temperature=True,
            volume=True,
            density=True,
            speed=True,
        )
    )

    # ---- Run substages ----
    current_dt_fs = substages[0]["dt_fs"]
    for sub in substages:
        label = sub["label"]
        duration_ps = sub["duration_ps"]
        dt_fs = sub["dt_fs"]
        k_bb = sub["k_bb_kj_per_mol_nm2"]
        k_sc = sub["k_sc_kj_per_mol_nm2"]

        # If the substage dt differs from the integrator's current dt, update.
        # (Both 4a and 4b use 1 fs in the default schedule, so this rarely fires.)
        if abs(dt_fs - current_dt_fs) > 1e-9:
            integrator.setStepSize(dt_fs * femtosecond)
            current_dt_fs = dt_fs
            print(f"[{STAGE}]   integrator dt updated to {dt_fs} fs")

        n_steps = int(round(duration_ps / dt_fs * 1000.0))
        # ^ duration_ps × 1000 fs/ps  / dt_fs  = number of steps

        sim.context.setParameter("k_bb", k_bb * kilojoules_per_mole / nanometer**2)
        sim.context.setParameter("k_sc", k_sc * kilojoules_per_mole / nanometer**2)
        print(
            f"[{STAGE}]   substage {label}: dt={dt_fs} fs, duration={duration_ps} ps "
            f"({n_steps} steps), k_bb={k_bb}, k_sc={k_sc}"
        )
        # Fail loudly NOW if the restraint references are image-inconsistent
        # (historical NaN root cause) rather than producing a NaN mid-step.
        _assert_restraints_anchored(sim, n_bb + n_sc, k_bb, label)
        _step_with_invariants(
            sim,
            n_steps,
            report_interval,
            label=label,
            max_dist_nm=config.must_get(cfg, "invariants.max_atom_distance_from_origin_nm"),
        )

    # ---- Final state + invariants ----
    final_state = sim.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
        getForces=False,
    )
    final_positions = np.array(
        [(p.x, p.y, p.z) for p in final_state.getPositions().value_in_unit(nanometer)]
    )
    if np.any(np.isnan(final_positions)):
        raise SystemExit("FATAL: NaN in positions after NVT equilibration.")

    # ---- Write outputs ----
    out_pdb = eq_dir / "nvt.pdb"
    with open(out_pdb, "w") as f:
        PDBFile.writeFile(sim.topology, final_state.getPositions(), f)

    out_state = eq_dir / "nvt_state.xml"
    out_state.write_text(XmlSerializer.serialize(final_state))

    out_chk = eq_dir / "nvt.chk"
    sim.saveCheckpoint(str(out_chk))

    for p in (out_pdb, out_chk, out_state, log_csv):
        m.add_output(p, repo=REPO)
    m.invariants["n_backbone_restrained"] = n_bb
    m.invariants["n_sidechain_restrained"] = n_sc
    m.invariants["nvt_total_duration_ps"] = float(sum(s["duration_ps"] for s in substages))
    m.invariants["nvt_substages"] = [
        {k: v for k, v in s.items() if k != "label"} | {"label": s["label"]} for s in substages
    ]
    m.invariants["final_kinetic_energy_kj_per_mol"] = float(
        final_state.getKineticEnergy().value_in_unit(kilojoules_per_mole)
    )
    m.invariants["no_nan_in_positions"] = True
    m.mark_done()
    m.write(eq_dir / "manifest_04_nvt.json")
    print(f"[{STAGE}] ✓ NVT complete, wrote {out_pdb.name}, {out_chk.name}, {out_state.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
