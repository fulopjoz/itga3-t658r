"""Stage 02: build the solvated, ionised ectodomain system.

Input: ``paths.input_complex_pdb``. Outputs are ``system.xml``,
``topology.pdb``, ``positions.npy``, ``box.npy``, and a manifest. Input
hydrogens are removed and rebuilt. Same-chain Cys SG pairs within 2.35 A are
restored as disulfides. When enabled, structural Mg/Ca ions are retained and
checked through solvation and system creation.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "02_build_system"


def _add_close_disulfides(topology, positions, cutoff_angstrom: float = 2.35) -> int:
    """Add missing same-chain Cys--Cys bonds supported by SG geometry.

    Parameters
    ----------
    topology
        OpenMM topology after input hydrogens have been removed.
    positions
        OpenMM positions corresponding to ``topology``.
    cutoff_angstrom
        Maximum SG--SG distance used for disulfide recognition.

    Returns
    -------
    int
        Number of bonds added. Existing bonds are left unchanged.
    """
    import numpy as np
    from openmm.unit import nanometer

    coordinates = np.asarray(positions.value_in_unit(nanometer), dtype=float)
    cys_sg = [
        atom
        for atom in topology.atoms()
        if atom.residue.name.upper() == "CYS" and atom.name == "SG"
    ]
    existing = {frozenset((atom_a.index, atom_b.index)) for atom_a, atom_b in topology.bonds()}
    added = 0
    for index, atom_a in enumerate(cys_sg):
        for atom_b in cys_sg[index + 1 :]:
            if atom_a.residue.chain.id != atom_b.residue.chain.id:
                continue
            pair = frozenset((atom_a.index, atom_b.index))
            if pair in existing:
                continue
            distance_angstrom = float(
                np.linalg.norm(coordinates[atom_a.index] - coordinates[atom_b.index]) * 10.0
            )
            if distance_angstrom <= cutoff_angstrom:
                topology.addBond(atom_a, atom_b)
                existing.add(pair)
                added += 1
    return added


def main() -> int:
    cfg = config.load_config()
    complex_pdb = config.resolve_path(cfg, "paths.input_complex_pdb")
    out_dir = config.ensure_dir(config.resolve_path(cfg, "paths.output_root") / "system")

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)
    m.add_input(complex_pdb, repo=REPO)
    build_seed = int(config.must_get(cfg, "system.build_seed"))
    random.seed(build_seed)
    import numpy as np
    from openmm import XmlSerializer
    from openmm.app import PME, ForceField, HBonds, Modeller, PDBFile
    from openmm.unit import dalton, molar, nanometer
    from pdbfixer import PDBFixer

    # ---- Metals (config-gated, additive) ----
    # When system.metals.enabled is True, the input PDB carries structural metal
    # ions (Mg/Ca) as single-atom HETATM records. They
    # flow through PDBFixer + Modeller naturally (no H, not waters → not stripped).
    # We register the Li-Merz 2013 IOD ffxml so MG/CA get parameters during
    # addSolvent + createSystem. Default OFF preserves the legacy no-metal path.
    _metals_block = cfg.get("system", {}).get("metals", {}) or {}
    metals_enabled = bool(_metals_block.get("enabled", False))
    default_iod_xml = str(
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "openmmforcefields"
        / "ffxml"
        / "amber"
        / "tip3p_IOD_multivalent.xml"
    )
    metal_iod_xml = _metals_block.get("iod_xml", default_iod_xml) if metals_enabled else None
    if metal_iod_xml == "auto":
        metal_iod_xml = default_iod_xml
    if metals_enabled:
        if not Path(metal_iod_xml).exists():
            raise SystemExit(
                f"FATAL: system.metals.enabled=True but IOD xml not found: {metal_iod_xml}"
            )
        print(f"[{STAGE}] metals ENABLED - IOD ffxml: {metal_iod_xml}")
    else:
        print(f"[{STAGE}] metals disabled (system.metals.enabled absent/False)")

    def _metal_atoms(top):
        """List (element_symbol, resName, chainId) for Mg/Ca ions in a topology."""
        out = []
        for a in top.atoms():
            sym = a.element.symbol if a.element is not None else None
            if sym in ("Mg", "Ca"):
                out.append((sym, a.residue.name, a.residue.chain.id))
        return out

    print(f"[{STAGE}] [1/7] PDBFixer preparation")
    fixer = PDBFixer(filename=str(complex_pdb))
    fixer.findMissingResidues()
    fixer.findNonstandardResidues()
    fixer.replaceNonstandardResidues()
    fixer.findMissingAtoms()
    fixer.addMissingAtoms()

    chains_after_fixer = [c.id for c in fixer.topology.chains()]
    print(
        f"[{STAGE}]   protein chains: {chains_after_fixer}, atoms: {fixer.topology.getNumAtoms()}"
    )
    if not ("A" in chains_after_fixer and "B" in chains_after_fixer):
        raise SystemExit(f"FATAL: expected protein chains A and B, got {chains_after_fixer}")

    # ---- Metal accounting (after PDBFixer) ----
    metals_after_fixer = _metal_atoms(fixer.topology)
    if metals_enabled:
        print(
            f"[{STAGE}]   metals after PDBFixer: {len(metals_after_fixer)} → {metals_after_fixer}"
        )
        if not metals_after_fixer:
            raise SystemExit(
                "FATAL: system.metals.enabled=True but PDBFixer produced 0 Mg/Ca "
                "ions. Check the released coordinate input."
            )
    elif metals_after_fixer:
        print(
            f"[{STAGE}]   NOTE: {len(metals_after_fixer)} metal ions present in input "
            f"but system.metals.enabled is False - they will lack FF parameters and "
            f"createSystem will fail. Set system.metals.enabled=True."
        )

    # ---- [2] Strip all H atoms (will be re-added with AMBER nomenclature) ----
    print(f"[{STAGE}] [2/7] strip H atoms (input H names may not match AMBER templates)")
    modeller = Modeller(fixer.topology, fixer.positions)
    h_atoms = [
        a for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"
    ]
    n_h_stripped = len(h_atoms)
    modeller.delete(h_atoms)
    print(
        f"[{STAGE}]   stripped {n_h_stripped} H atoms; heavy-atom topology has "
        f"{modeller.topology.getNumAtoms()} atoms"
    )
    # Metals carry no H, so the H-strip must leave them untouched.
    if metals_enabled:
        metals_after_hstrip = _metal_atoms(modeller.topology)
        if len(metals_after_hstrip) != len(metals_after_fixer):
            raise SystemExit(
                f"FATAL: H-strip changed metal count "
                f"({len(metals_after_fixer)} → {len(metals_after_hstrip)})."
            )

    # PDBFixer recognises disulfides from topology connectivity.  Coordinate
    # exports that include legacy hydrogens can lose that connectivity before
    # the hydrogen strip, so restore only geometrically supported same-chain
    # Cys--SG pairs before AMBER hydrogen assignment.
    n_disulfides_added = _add_close_disulfides(modeller.topology, modeller.positions)
    if n_disulfides_added:
        print(f"[{STAGE}]   added {n_disulfides_added} disulfide bonds from SG geometry")

    # ---- [3] Add H to protein only with AMBER protein FF ----
    print(
        f"[{STAGE}] [3/7] Modeller.addHydrogens(pH={config.must_get(cfg, 'system.ph')}) - protein FF only"
    )
    ph = config.must_get(cfg, "system.ph")
    # Base FF xml list = protein + water; append the metal IOD xml when enabled
    # so MG/CA single-atom residues resolve to templates downstream.
    base_ff_xmls = [
        config.must_get(cfg, "forcefield.protein"),
        config.must_get(cfg, "forcefield.water"),
    ]
    if metals_enabled:
        base_ff_xmls.append(metal_iod_xml)
    protein_ff = ForceField(*base_ff_xmls)
    modeller.addHydrogens(protein_ff, pH=ph)
    n_h_now = sum(
        1 for a in modeller.topology.atoms() if a.element is not None and a.element.symbol == "H"
    )
    print(f"[{STAGE}]   added {n_h_now} H atoms (AMBER-compliant names)")

    # ---- [4] Retain the prepared protein and structural ions ----
    print(f"[{STAGE}] [4/7] prepared ectodomain")

    # ---- [5] Build the force field ----
    print(
        f"[{STAGE}] [5/7] build forcefield (AMBER"
        f"{' + Li-Merz IOD metals' if metals_enabled else ''})"
    )
    combined_ff_xmls = [
        config.must_get(cfg, "forcefield.protein"),
        config.must_get(cfg, "forcefield.water"),
    ]
    if metals_enabled:
        # Li-Merz 2013 IOD (12-6) divalent params, matched to TIP3P water.
        combined_ff_xmls.append(metal_iod_xml)
    forcefield = ForceField(*combined_ff_xmls)
    # ---- [6] Solvate + ionise ----
    print(f"[{STAGE}] [6/7] addSolvent (TIP3P + padding + NaCl)")
    padding_nm = config.must_get(cfg, "system.solvent_padding_nm")
    ionic_strength_M = config.must_get(cfg, "system.ionic_strength_M")
    water_model = config.must_get(cfg, "system.water_model_for_addsolvent")
    # Read the configured box shape.
    system_block = cfg.get("system", {}) if isinstance(cfg.get("system", {}), dict) else {}
    box_shape = system_block.get("box_shape", "dodecahedron")
    if "box_shape" not in system_block:
        print(
            f"[{STAGE}]   system.box_shape absent from config - defaulting to "
            f"'{box_shape}' (default)"
        )
    else:
        print(f"[{STAGE}]   system.box_shape = '{box_shape}' (from config)")
    # A dodecahedron reduces solvent volume for this elongated ectodomain.
    modeller.addSolvent(
        forcefield,
        model=water_model,
        boxShape=box_shape,
        padding=padding_nm * nanometer,
        ionicStrength=ionic_strength_M * molar,
    )
    n_atoms = modeller.topology.getNumAtoms()
    print(f"[{STAGE}]   solvated: {n_atoms:,} atoms (boxShape='{box_shape}')")

    # ---- Metals must survive addSolvent (not displaced by water/ions) ----
    metals_after_solvent = _metal_atoms(modeller.topology)
    if metals_enabled and len(metals_after_solvent) != len(metals_after_fixer):
        raise SystemExit(
            f"FATAL: addSolvent changed metal count "
            f"({len(metals_after_fixer)} → {len(metals_after_solvent)})."
        )

    # ---- Verify dodecahedron sizing: each box vector ≥ 22.0 nm ----
    box_vectors_unit = modeller.topology.getPeriodicBoxVectors()
    box_vectors_nm = np.array([(v.x, v.y, v.z) for v in box_vectors_unit.value_in_unit(nanometer)])
    box_vector_lengths_nm = [float(np.linalg.norm(v)) for v in box_vectors_nm]
    print(f"[{STAGE}]   box vectors (nm):")
    for i, (vec, length) in enumerate(zip(box_vectors_nm, box_vector_lengths_nm)):
        print(
            f"[{STAGE}]     v{i + 1}: ({vec[0]:+.4f}, {vec[1]:+.4f}, {vec[2]:+.4f})  "
            f"|v{i + 1}|={length:.4f}"
        )
    min_box_vector_nm = float(cfg.get("system", {}).get("min_box_vector_nm", 22.0))
    for i, length in enumerate(box_vector_lengths_nm):
        if length < min_box_vector_nm:
            raise SystemExit(
                f"FATAL: box vector v{i + 1} length {length:.4f} nm < "
                f"{min_box_vector_nm} nm (boxShape='{box_shape}', "
                f"padding={padding_nm} nm). Protein extent likely "
                f"under-estimated or box shape regressed."
            )

    if n_atoms < 200_000:
        raise SystemExit(
            f"FATAL: solvated system too small ({n_atoms} atoms < 200,000). "
            f"Solvation likely failed."
        )
    if n_atoms > 2_500_000:
        raise SystemExit(
            f"FATAL: solvated system unexpectedly large ({n_atoms} atoms > 2.5M). "
            f"Check protein extent / box shape (expected ~1.46M for dodecahedron)."
        )

    # ---- [7] createSystem ----
    print(f"[{STAGE}] [7/7] createSystem (PME, HBonds constraints)")
    cutoff_nm = config.must_get(cfg, "forcefield.nonbonded_cutoff_nm")
    system = forcefield.createSystem(
        modeller.topology,
        nonbondedMethod=PME,
        nonbondedCutoff=cutoff_nm * nanometer,
        constraints=HBonds,
        rigidWater=True,
    )

    # ---- Metal accounting on the final System + coordination check ----
    final_metal_atoms = [
        a
        for a in modeller.topology.atoms()
        if a.element is not None and a.element.symbol in ("Mg", "Ca")
    ]
    n_metals = len(final_metal_atoms)
    metal_elements = sorted({a.element.symbol for a in final_metal_atoms})
    metal_coordination_ok = True
    if metals_enabled:
        if n_metals != len(metals_after_fixer):
            raise SystemExit(
                f"FATAL: System metal count {n_metals} != {len(metals_after_fixer)} (post-fixer)."
            )
        # createSystem assigns a particle per atom; verify the metals are real
        # particles with mass (not dropped).
        masses = [system.getParticleMass(a.index).value_in_unit(dalton) for a in final_metal_atoms]
        if any(mm <= 0 for mm in masses):
            raise SystemExit(
                f"FATAL: a metal particle has non-positive mass {masses} - "
                f"IOD template did not apply."
            )
        print(
            f"[{STAGE}]   System contains {n_metals} metal particles "
            f"({'+'.join(metal_elements)}); masses(Da)="
            f"{[round(x, 2) for x in masses]}"
        )
        # Coordination sanity on the final positions: each metal needs ≥2 heavy
        # protein coordinators within 3.0 Å.
        pos_nm = np.asarray(modeller.positions.value_in_unit(nanometer))
        if pos_nm.ndim == 1:
            pos_nm = np.array(
                [(p.x, p.y, p.z) for p in modeller.positions.value_in_unit(nanometer)]
            )
        prot_idx = np.array(
            [
                a.index
                for a in modeller.topology.atoms()
                if a.residue.chain.id in ("A", "B")
                and a.element is not None
                and a.element.symbol != "H"
            ]
        )
        prot_xyz = pos_nm[prot_idx]
        coord_report = []
        for a in final_metal_atoms:
            d = np.linalg.norm(prot_xyz - pos_nm[a.index], axis=1) * 10.0  # nm→Å
            n_coord = int(np.sum(d <= 3.0))
            coord_report.append((a.residue.chain.id, a.element.symbol, n_coord))
            if n_coord < 2:
                metal_coordination_ok = False
        print(f"[{STAGE}]   metal coordination (≤3.0 Å heavy protein atoms): {coord_report}")
        if not metal_coordination_ok:
            raise SystemExit(
                f"FATAL: a metal has <2 protein coordinators after build: "
                f"{coord_report}. Mis-placed metal."
            )

    # ---- Invariant: no NaN in initial positions ----
    positions = np.asarray(modeller.positions.value_in_unit(nanometer))
    if positions.ndim == 1:
        # Vec3-list fallback (older Modeller API)
        positions = np.array([(p.x, p.y, p.z) for p in modeller.positions.value_in_unit(nanometer)])
    if np.any(np.isnan(positions)):
        raise SystemExit("FATAL: NaN found in initial positions before any MD step.")
    if np.any(np.abs(positions) > 100):
        raise SystemExit("FATAL: atom > 100 nm from origin in initial positions.")

    # ---- Persist outputs ----
    sys_xml = out_dir / "system.xml"
    sys_xml.write_text(XmlSerializer.serialize(system))

    topo_pdb = out_dir / "topology.pdb"
    with open(topo_pdb, "w") as f:
        PDBFile.writeFile(modeller.topology, modeller.positions, f)

    positions_npy = out_dir / "positions.npy"
    np.save(positions_npy, positions)

    box = box_vectors_nm
    box_npy = out_dir / "box.npy"
    np.save(box_npy, box)

    for path in (sys_xml, topo_pdb, positions_npy, box_npy):
        m.add_output(path, repo=REPO)

    m.invariants["n_atoms"] = n_atoms
    m.invariants["build_seed"] = build_seed
    m.invariants["box_volume_nm3"] = float(np.abs(np.linalg.det(box)))
    m.invariants["box_shape"] = box_shape
    m.invariants["box_vector_lengths_nm"] = box_vector_lengths_nm
    m.invariants["no_nan_in_positions"] = True
    m.invariants["protein_chains"] = chains_after_fixer
    m.invariants["n_h_stripped"] = n_h_stripped
    m.invariants["n_h_after_addHydrogens"] = n_h_now
    # Metal invariants (additive; 0 / empty / True when metals disabled).
    m.invariants["metals_enabled"] = metals_enabled
    m.invariants["metal_iod_xml"] = metal_iod_xml if metals_enabled else None
    m.invariants["n_metals"] = n_metals
    m.invariants["metal_elements"] = metal_elements
    m.invariants["metal_coordination_ok"] = metal_coordination_ok
    m.mark_done()
    m.write(out_dir / "manifest.json")

    print(
        f"[{STAGE}] ✓ system built: {n_atoms:,} atoms, "
        f"box volume {m.invariants['box_volume_nm3']:.0f} nm³"
        + (f", {n_metals} metals ({'+'.join(metal_elements)})" if metals_enabled else "")
    )
    print(f"[{STAGE}] ✓ wrote system.xml, topology.pdb, positions.npy, box.npy")
    return 0


if __name__ == "__main__":
    sys.exit(main())
