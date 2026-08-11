"""Generate the manuscript result table from recomputed analysis outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterator

import numpy as np

from .alphamissense import extract_variant
from .foldx import parse_average

ResultRow = tuple[str, str, str, str, str]


def _load(directory: Path, name: str) -> dict[str, object]:
    return json.loads((directory / f"{name}_summary.json").read_text(encoding="utf-8"))


def md_rows(directory: Path) -> Iterator[ResultRow]:
    """Yield all manuscript/SI MD results from one recomputed directory."""
    genu = _load(directory, "genu_angle")
    rmsd = _load(directory, "rmsd")
    rmsf = _load(directory, "rmsf")
    contacts = _load(directory, "contacts")
    convergence = _load(directory, "convergence")
    wt_genu = genu["apoWT"]
    mutant_genu = genu["apoT"]
    yield "alpha_genu_angle", "wild type", f"{wt_genu['mean']:.1f}", "degree", "Results"
    yield "alpha_genu_angle", "T658R", f"{mutant_genu['mean']:.1f}", "degree", "Results"
    yield (
        "alpha_genu_angle_difference",
        "wild type minus T658R",
        f"{wt_genu['mean'] - mutant_genu['mean']:.1f}",
        "degree",
        "Results",
    )
    yield (
        "hedges_g",
        "T658R vs wild type",
        f"{genu['hedges_g_apoT_vs_apoWT']:.2f}",
        "dimensionless",
        "Results",
    )
    yield "permutation_p", "absolute mean difference", f"{genu['perm_p']:.6f}", "p", "SI"
    for arm, label in (("apoWT", "wild type"), ("apoT", "T658R")):
        means = ", ".join(f"{value:.1f}" for value in genu[arm]["per_rep_means"])
        yield "per_replica_genu", label, means, "degree", "SI Table"
        arm_rmsd = rmsd["arms"][arm]
        yield (
            "ectodomain_rmsd",
            label,
            f"{arm_rmsd['whole_rmsd_final_mean_A']:.2f}",
            "angstrom",
            "Results",
        )
        yield (
            "genu_domain_rmsd",
            label,
            f"{arm_rmsd['domain_rmsd_final_mean_A']['genu']:.2f}",
            "angstrom",
            "Results",
        )
    for arm, label in (("apoWT", "wild type"), ("apoT", "T658R")):
        yield "alpha3_mean_rmsf", label, f"{rmsf[arm]['a3_mean_rmsf_A']:.2f}", "angstrom", "Results"
        yield (
            "ectodomain_mean_rmsf",
            label,
            f"{rmsf[arm]['whole_mean_rmsf_A']:.2f}",
            "angstrom",
            "Results",
        )
    rmsf_arrays = np.load(directory / "rmsf.npz")
    residue_numbers = np.asarray(rmsf_arrays["a3_resseq"], dtype=int)
    delta_658 = float(rmsf_arrays["drmsf_a3"][residue_numbers == 658][0])
    yield (
        "delta_rmsf_residue_658",
        "T658R minus wild type",
        f"{delta_658:+.2f}",
        "angstrom",
        "Results",
    )
    environment = contacts["residue_658_environment"]["per_partner_occupancy_lt4A"]
    for partner in (626, 628):
        record = next(item for item in environment if int(item["partner_resseq"]) == partner)
        yield (
            f"contact_occupancy_{partner}",
            "wild type",
            f"{record['occ_lt4A_apoWT']:.2f}",
            "fraction",
            "Results",
        )
        yield (
            f"contact_occupancy_{partner}",
            "T658R",
            f"{record['occ_lt4A_apoT']:.2f}",
            "fraction",
            "Results",
        )
    block = convergence["block_sem_genu"]["per_arm"]
    yield "block_sem_genu", "wild type", f"{block['apoWT']['plateau_sem_deg']:.2f}", "degree", "SI"
    yield "block_sem_genu", "T658R", f"{block['apoT']['plateau_sem_deg']:.2f}", "degree", "SI"
    overlap = convergence["replica_subspace_overlap"]["covariance_overlap_omega"]
    yield (
        "covariance_overlap",
        "within wild type",
        f"{overlap['mean_within_apoWT']:.2f}",
        "omega",
        "SI",
    )
    yield "covariance_overlap", "within T658R", f"{overlap['mean_within_apoT']:.2f}", "omega", "SI"
    yield "covariance_overlap", "between arms", f"{overlap['mean_between_arm']:.2f}", "omega", "SI"


def write_results(
    md_directory: Path,
    output: Path,
    alphamissense_table: Path | None = None,
    foldx_monomer: Path | None = None,
    foldx_dimer: Path | None = None,
) -> int:
    """Write a combined, provenance-friendly results table."""
    rows = list(md_rows(md_directory))
    if alphamissense_table and alphamissense_table.is_file():
        prediction = extract_variant(alphamissense_table)
        rows.append(
            ("alphamissense_score", "T658R", f"{prediction.pathogenicity:.4f}", "score", "Results")
        )
        rows.append(("alphamissense_class", "T658R", prediction.classification, "class", "Results"))
    for label, path in (("monomer", foldx_monomer), ("heterodimer", foldx_dimer)):
        if path and path.is_file():
            result = parse_average(path)
            rows.append(
                (
                    "foldx_delta_delta_g",
                    label,
                    f"{result.delta_delta_g_kcal_per_mol:.3f}",
                    "kcal/mol",
                    "Results",
                )
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["quantity", "comparison", "value", "unit", "reported_in"])
        writer.writerows(rows)
    return len(rows)
