"""Stage 05: NPT equilibration.

Five substages release the backbone and side-chain restraints at 2 fs. The
Monte Carlo barostat state is passed to stage 06 through ``npt.chk``.

Reference: Feng et al. (2023).
"""

from __future__ import annotations

import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "05_equilibrate_npt"

# Defaults used when the configuration omits the NPT substages.
_DEFAULT_SUBSTAGES = {
    "5a": {
        "duration_ps": 125.0,
        "dt_fs": 2.0,
        "k_bb_kj_per_mol_nm2": 1000.0,
        "k_sc_kj_per_mol_nm2": 500.0,
    },
    "5b": {
        "duration_ps": 250.0,
        "dt_fs": 2.0,
        "k_bb_kj_per_mol_nm2": 500.0,
        "k_sc_kj_per_mol_nm2": 200.0,
    },
    "5c": {
        "duration_ps": 250.0,
        "dt_fs": 2.0,
        "k_bb_kj_per_mol_nm2": 200.0,
        "k_sc_kj_per_mol_nm2": 50.0,
    },
    "5d": {
        "duration_ps": 250.0,
        "dt_fs": 2.0,
        "k_bb_kj_per_mol_nm2": 50.0,
        "k_sc_kj_per_mol_nm2": 0.0,
    },
    "5e": {
        "duration_ps": 250.0,
        "dt_fs": 2.0,
        "k_bb_kj_per_mol_nm2": 0.0,
        "k_sc_kj_per_mol_nm2": 0.0,
    },
}

# Density bounds used when the configuration omits them.
_DEFAULT_DENSITY_MIN_G_PER_CM3 = 0.985
_DEFAULT_DENSITY_MAX_G_PER_CM3 = 1.015

_BACKBONE_HEAVY = {"CA", "C", "N", "O"}
_NON_SOLUTE_RESIDUES = {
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


def _add_solute_restraints(system, positions, atoms):
    """Add backbone (`k_bb`) + sidechain (`k_sc`) position restraints - same
    structure as stage 04. Anchored at the *current* positions (post-NVT).
    Returns (n_backbone, n_sidechain).
    """
    from openmm import CustomExternalForce
    from openmm.unit import kilojoules_per_mole, nanometer

    # periodicdistance() = minimum-image distance - REQUIRED in a PBC box (see stage 04
    # note; naive ((x-x0)^2+...) gives a spurious ~box-vector displacement -> NaN).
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
        if atom.residue.name.upper() in _NON_SOLUTE_RESIDUES:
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


def _step_with_invariants(sim, n_steps, check_interval, label="step", max_dist_nm=1000.0):
    """Step in chunks and abort on NaN positions or runaway coordinates.

    ``max_dist_nm`` comes from the configured coordinate limit.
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

    Looks for `equilibration.npt.substage_5a` through `..._5e`. If any is
    missing, uses the documented default for that substage.
    """
    npt_cfg = cfg.get("equilibration", {}).get("npt", {})
    out = []
    for key in ("substage_5a", "substage_5b", "substage_5c", "substage_5d", "substage_5e"):
        spec = npt_cfg.get(key)
        if spec is None:
            spec = _DEFAULT_SUBSTAGES[key.split("_")[-1]]
            print(f"[{STAGE}] no equilibration.npt.{key} in config; using default {spec}")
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

    if not (eq_dir / "nvt.pdb").exists():
        raise SystemExit(
            f"FATAL: stage 04 output missing at {eq_dir}/nvt.pdb. "
            f"Older runs may use {eq_dir}/nvt_equilibrated.pdb."
        )

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)
    m.add_input(eq_dir / "nvt.pdb", repo=REPO)
    m.add_input(sys_dir / "system.xml", repo=REPO)

    import numpy as np
    from openmm import (
        LangevinMiddleIntegrator,
        MonteCarloBarostat,
        Platform,
        XmlSerializer,
    )
    from openmm.app import PDBFile, Simulation, StateDataReporter
    from openmm.unit import (
        amu,
        bar,
        femtosecond,
        kelvin,
        kilojoules_per_mole,
        nanometer,
        picosecond,
    )

    # ---- Load system + topology ----
    system = XmlSerializer.deserialize((sys_dir / "system.xml").read_text())
    pdb = PDBFile(str(eq_dir / "nvt.pdb"))

    # ---- Pick checkpoint vs state.xml ----
    chk_path = eq_dir / "nvt.chk"
    state_xml_path = eq_dir / "nvt_state.xml"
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
            f"FATAL: stage 04 left neither {chk_path.name} nor {state_xml_path.name} in {eq_dir}. "
            f"Re-run stage 04 to produce a resumable state."
        )

    # ---- Platform ----
    platforms = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
    if config.must_get(cfg, "resources.gpu_required") and "CUDA" not in platforms:
        raise SystemExit("FATAL: GPU required but CUDA platform not available.")
    plat_name = "CUDA" if "CUDA" in platforms else "CPU"
    platform = Platform.getPlatformByName(plat_name)
    print(f"[{STAGE}] platform: {plat_name}")

    # ---- Protocol - CHARMM-GUI 5-substage gradual release ----
    T = config.must_get(cfg, "equilibration.temperature_K") * kelvin
    P = config.must_get(cfg, "equilibration.pressure_bar") * bar
    npt_cfg = cfg.get("equilibration", {}).get("npt", {})
    barostat_freq = int(npt_cfg.get("barostat_freq", 25))
    report_interval = int(npt_cfg.get("report_interval_steps", 5000))
    substages = _resolve_substages(cfg)

    # ---- Mirror stage 04's force layout BEFORE loadCheckpoint ----
    # Stage 04 saved nvt.chk against a System with [clean] + CEF_bb + CEF_sc.
    # For loadCheckpoint to accept the binary, this stage's System must
    # present the same structural force composition at load time. Barostat
    # is added AFTER load + reinitialize.
    pos_for_anchors = pdb.positions  # the post-NVT positions as anchors
    n_bb, n_sc = _add_solute_restraints(system, pos_for_anchors, list(pdb.topology.atoms()))
    print(f"[{STAGE}] solute restraints added (pre-load): backbone n={n_bb}, sidechain n={n_sc}")

    # ---- Build sim at substage 5a's dt ----
    initial_dt = substages[0]["dt_fs"] * femtosecond
    integrator = LangevinMiddleIntegrator(T, 1.0 / picosecond, initial_dt)
    sim = Simulation(pdb.topology, system, integrator, platform)

    # ---- Load post-NVT state (positions, velocities, box) ----
    if use_chk:
        sim.loadCheckpoint(str(chk_path))
    else:
        nvt_state = XmlSerializer.deserialize(state_xml_path.read_text())
        sim.context.setState(nvt_state)

    # ---- Add barostat AFTER load, then reinitialize ----
    # The barostat starts fresh - its MC trial state is not inherited from
    # NVT (there was none). preserveState=True keeps positions, velocities,
    # box vectors, and the loaded CEF parameter values.
    system.addForce(MonteCarloBarostat(P, T, barostat_freq))
    sim.context.reinitialize(preserveState=True)
    print(f"[{STAGE}] added MonteCarloBarostat post-load: P={P}, T={T}, freq={barostat_freq}")
    integrator.setTemperature(T)

    # ---- Reporters ----
    log_csv = eq_dir / "npt_log.csv"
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

        if abs(dt_fs - current_dt_fs) > 1e-9:
            integrator.setStepSize(dt_fs * femtosecond)
            current_dt_fs = dt_fs
            print(f"[{STAGE}]   integrator dt updated to {dt_fs} fs")

        n_steps = int(round(duration_ps / dt_fs * 1000.0))
        sim.context.setParameter("k_bb", k_bb * kilojoules_per_mole / nanometer**2)
        sim.context.setParameter("k_sc", k_sc * kilojoules_per_mole / nanometer**2)
        print(
            f"[{STAGE}]   substage {label}: dt={dt_fs} fs, duration={duration_ps} ps "
            f"({n_steps} steps), k_bb={k_bb}, k_sc={k_sc}"
        )
        _step_with_invariants(
            sim,
            n_steps,
            report_interval,
            label=label,
            max_dist_nm=config.must_get(cfg, "invariants.max_atom_distance_from_origin_nm"),
        )

    # ---- Density invariant ----
    final_state = sim.context.getState(
        getPositions=True,
        getVelocities=True,
        getEnergy=True,
    )
    box_vec = final_state.getPeriodicBoxVectors().value_in_unit(nanometer)
    volume_nm3 = abs(np.linalg.det(np.array([(v.x, v.y, v.z) for v in box_vec])))
    total_mass_amu = sum(
        system.getParticleMass(i).value_in_unit(amu) for i in range(system.getNumParticles())
    )
    density_g_cm3 = (total_mass_amu * 1.66054e-24) / (volume_nm3 * 1e-21)

    # Prefer explicit NPT bounds when present.

    inv_cfg = cfg.get("invariants", {})
    min_d = float(
        inv_cfg.get(
            "min_density_g_per_cm3_npt_v2",
            inv_cfg.get("min_density_g_per_cm3", _DEFAULT_DENSITY_MIN_G_PER_CM3),
        )
    )
    max_d = float(
        inv_cfg.get(
            "max_density_g_per_cm3_npt_v2",
            inv_cfg.get("max_density_g_per_cm3", _DEFAULT_DENSITY_MAX_G_PER_CM3),
        )
    )
    # Do not allow bounds looser than the NPT defaults.
    if min_d < _DEFAULT_DENSITY_MIN_G_PER_CM3:
        min_d = _DEFAULT_DENSITY_MIN_G_PER_CM3
    if max_d > _DEFAULT_DENSITY_MAX_G_PER_CM3:
        max_d = _DEFAULT_DENSITY_MAX_G_PER_CM3
    print(f"[{STAGE}] final density: {density_g_cm3:.4f} g/cm^3  (must be {min_d:.3f}-{max_d:.3f})")
    if not (min_d <= density_g_cm3 <= max_d):
        raise SystemExit(
            f"FATAL: NPT density {density_g_cm3:.4f} g/cm^3 outside [{min_d:.3f}, {max_d:.3f}] "
            f"after {sum(s['duration_ps'] for s in substages):.0f} ps NPT."
        )

    # ---- Write outputs (npt.pdb / npt.chk / npt_state.xml) ----
    out_pdb = eq_dir / "npt.pdb"
    with open(out_pdb, "w") as f:
        PDBFile.writeFile(sim.topology, final_state.getPositions(), f)
    out_state = eq_dir / "npt_state.xml"
    out_state.write_text(XmlSerializer.serialize(final_state))
    # IMPORTANT: barostat MC state lives only in .chk. Stage 06 MUST load from .chk.
    out_chk = eq_dir / "npt.chk"
    sim.saveCheckpoint(str(out_chk))

    for p in (out_pdb, out_chk, out_state, log_csv):
        m.add_output(p, repo=REPO)
    m.invariants["n_backbone_restrained"] = n_bb
    m.invariants["n_sidechain_restrained"] = n_sc
    m.invariants["npt_total_duration_ps"] = float(sum(s["duration_ps"] for s in substages))
    m.invariants["npt_substages"] = [
        {k: v for k, v in s.items() if k != "label"} | {"label": s["label"]} for s in substages
    ]
    m.invariants["final_density_g_per_cm3"] = float(density_g_cm3)
    m.invariants["box_volume_nm3"] = float(volume_nm3)
    m.invariants["density_bounds_used"] = [min_d, max_d]
    m.invariants["no_nan"] = True
    m.mark_done()
    m.write(eq_dir / "manifest_05_npt.json")
    print(f"[{STAGE}] ✓ NPT complete, wrote {out_pdb.name}, {out_chk.name}, {out_state.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
