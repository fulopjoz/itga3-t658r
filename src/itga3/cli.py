"""Command-line interface for the ITGA3 T658R analysis."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .alphamissense import extract_variant, fetch_itga3
from .checksums import verify_manifest
from .compare import compare_md
from .fetch import fetch_zenodo_record
from .foldx import foldx_commands, parse_average, run_foldx
from .results import write_results
from .stage_data import inventory, stage
from .structures import validate_structure_pair
from .uniprot import read_cached_sequence

REPOSITORY = Path(__file__).resolve().parents[2]


def _run_module(module: str, environment: dict[str, str]) -> None:
    """Run one installed workflow module from the project root."""
    subprocess.run(
        [sys.executable, "-m", module],
        cwd=REPOSITORY,
        env=environment,
        check=True,
    )


def _verify_structures(args: argparse.Namespace) -> int:
    itga3_sequence = None
    itgb1_sequence = None
    if args.sequence_cache:
        cache = Path(args.sequence_cache)
        itga3_sequence = read_cached_sequence("P26006", cache)
        itgb1_sequence = read_cached_sequence("P05556", cache)
        if itga3_sequence is None or itgb1_sequence is None:
            raise SystemExit(f"missing cached UniProt FASTA files in {cache}")
    report = validate_structure_pair(
        Path(args.wt_pdb),
        Path(args.t658r_pdb),
        itga3_sequence,
        itgb1_sequence,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _fetch_data(args: argparse.Namespace) -> int:
    record_id = args.record_id
    if record_id is None:
        metadata = json.loads(Path(args.config).read_text(encoding="utf-8"))
        record_id = metadata.get("record_id")
    if not record_id:
        raise SystemExit(
            "Zenodo data record has not been reserved yet. Pass --record-id or update "
            "configs/data_record.json."
        )
    files = fetch_zenodo_record(str(record_id), Path(args.destination))
    print(f"downloaded {len(files)} Zenodo files to {args.destination}")
    return 0


def _inventory_data(args: argparse.Namespace) -> int:
    rows, errors = inventory(Path(args.source_root), Path(args.config))
    print(json.dumps({"files": rows, "errors": errors}, indent=2, sort_keys=True))
    return int(bool(errors))


def _stage_data(args: argparse.Namespace) -> int:
    checksum = stage(
        Path(args.source_root), Path(args.config), Path(args.destination), not args.copy
    )
    print(f"staged data record; checksums: {checksum}")
    return 0


def _verify_manifest(args: argparse.Namespace) -> int:
    errors = verify_manifest(Path(args.manifest), Path(args.root))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("all checksums match")
    return 0


def _compare_md(args: argparse.Namespace) -> int:
    errors = compare_md(Path(args.reference), Path(args.observed))
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("all recomputed MD arrays and summaries match the deposited reference")
    return 0


def _alphamissense(args: argparse.Namespace) -> int:
    output = Path(args.output)
    count = fetch_itga3(output)
    prediction = extract_variant(output, args.variant)
    print(f"downloaded {count} variants")
    print(json.dumps(prediction.__dict__, indent=2, sort_keys=True))
    return 0


def _foldx(args: argparse.Namespace) -> int:
    binary = Path(args.binary)
    input_pdb = Path(args.input_pdb)
    output = Path(args.output)
    if args.dry_run:
        for command in foldx_commands(binary, input_pdb, output):
            print(" ".join(command))
        return 0
    result_path = run_foldx(binary, input_pdb, output)
    print(json.dumps(parse_average(result_path).__dict__, indent=2, sort_keys=True))
    return 0


def _results(args: argparse.Namespace) -> int:
    count = write_results(
        Path(args.md),
        Path(args.output),
        Path(args.alphamissense) if args.alphamissense else None,
        Path(args.foldx_monomer) if args.foldx_monomer else None,
        Path(args.foldx_dimer) if args.foldx_dimer else None,
    )
    print(f"wrote {count} result rows to {args.output}")
    return 0


def _check(args: argparse.Namespace) -> int:
    """Validate the checksums and the two deposited MD input structures."""
    data = Path(args.data)
    checksum_status = verify_manifest(data / "CHECKSUMS.sha256", data)
    if checksum_status:
        print("\n".join(checksum_status), file=sys.stderr)
        return 1
    report = validate_structure_pair(data / "structures/wt.pdb", data / "structures/t658r.pdb")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _run(args: argparse.Namespace) -> int:
    """Run the open-data analyses, figures, comparison, and result table."""
    data = Path(args.data).resolve()
    output = Path(args.output).resolve()
    analysis = output / "md"
    figures = output / "figures"
    if _check(argparse.Namespace(data=data)) != 0:
        return 1

    base_environment = {**os.environ, "PYTHONPATH": str(REPOSITORY / "src")}
    analysis_environment = {
        **base_environment,
        "ITGA3_DRY": str(data / "trajectories"),
        "ITGA3_OUT": str(analysis),
    }
    for module in (
        "itga3.analysis.angle",
        "itga3.analysis.rmsd",
        "itga3.analysis.rmsf",
        "itga3.analysis.contacts",
        "itga3.analysis.convergence",
    ):
        environment = dict(analysis_environment)
        if module.endswith("rmsf"):
            environment["ITGA3_BFACTOR_PDB"] = "1"
        if module.endswith("convergence"):
            environment.update(
                OPENBLAS_NUM_THREADS="1",
                OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
        _run_module(module, environment)

    differences = compare_md(REPOSITORY / "reference/md", analysis)
    if differences:
        print("\n".join(differences), file=sys.stderr)
        return 1
    figure_environment = {
        **base_environment,
        "ITGA3_DATA": str(analysis),
        "ITGA3_FIGDIR": str(figures),
    }
    for module in (
        "itga3.figures.genu",
        "itga3.figures.rmsd",
        "itga3.figures.rmsf",
        "itga3.figures.mechanism",
        "itga3.figures.convergence",
    ):
        _run_module(module, figure_environment)

    data_paths = {
        "alphamissense": data / "alphamissense/itga3_variants.tsv",
        "foldx_monomer": data / "foldx/reference/Average_ITGA3_AF_P26006_Repair.fxout",
        "foldx_dimer": data / "foldx/reference/Average_dimer_wt_Repair.fxout",
    }
    count = write_results(
        analysis,
        output / "results.tsv",
        data_paths["alphamissense"] if data_paths["alphamissense"].is_file() else None,
        data_paths["foldx_monomer"] if data_paths["foldx_monomer"].is_file() else None,
        data_paths["foldx_dimer"] if data_paths["foldx_dimer"].is_file() else None,
    )
    print(f"wrote {count} result rows to {output / 'results.tsv'}")
    return 0


def _md_run(args: argparse.Namespace) -> int:
    source_path = str(REPOSITORY / "src")
    python_path = os.environ.get("PYTHONPATH")
    if python_path:
        source_path = f"{source_path}{os.pathsep}{python_path}"
    environment = {
        **os.environ,
        "ITGA3_CONFIG": str(Path(args.config).resolve()),
        "PYTHONPATH": source_path,
    }
    command = [
        sys.executable,
        "-m",
        "itga3.md.pipeline",
        "--stages",
        args.stages,
    ]
    if args.replica is not None:
        command += ["--replica", str(args.replica)]
    return subprocess.run(command, cwd=REPOSITORY, env=environment, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="itga3")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="validate data files and structures")
    check.add_argument("--data", default=REPOSITORY / "data")
    check.set_defaults(func=_check)

    run = subparsers.add_parser("run", help="run analyses, figures, and results")
    run.add_argument("--data", default=REPOSITORY / "data")
    run.add_argument("--output", default=REPOSITORY / "output")
    run.set_defaults(func=_run)

    structures = subparsers.add_parser("verify-structures")
    structures.add_argument("--wt-pdb", required=True)
    structures.add_argument("--t658r-pdb", required=True)
    structures.add_argument("--sequence-cache")
    structures.set_defaults(func=_verify_structures)

    fetch = subparsers.add_parser("fetch-data")
    fetch.add_argument("--record-id")
    fetch.add_argument("--config", default=REPOSITORY / "configs/data_record.json")
    fetch.add_argument("--destination", default=REPOSITORY / "data")
    fetch.set_defaults(func=_fetch_data)

    inventory_parser = subparsers.add_parser("inventory-data")
    inventory_parser.add_argument("--source-root", required=True)
    inventory_parser.add_argument("--config", default=REPOSITORY / "configs/data_sources.json")
    inventory_parser.set_defaults(func=_inventory_data)

    staging = subparsers.add_parser("stage-data")
    staging.add_argument("--source-root", required=True)
    staging.add_argument("--config", default=REPOSITORY / "configs/data_sources.json")
    staging.add_argument("--destination", required=True)
    staging.add_argument(
        "--copy", action="store_true", help="copy instead of hardlink where possible"
    )
    staging.set_defaults(func=_stage_data)

    checksums = subparsers.add_parser("verify-manifest")
    checksums.add_argument("--manifest", required=True)
    checksums.add_argument("--root", required=True)
    checksums.set_defaults(func=_verify_manifest)

    comparison = subparsers.add_parser("compare-md")
    comparison.add_argument("--reference", default=REPOSITORY / "reference/md")
    comparison.add_argument("--observed", default=REPOSITORY / "output/md")
    comparison.set_defaults(func=_compare_md)

    am = subparsers.add_parser("alphamissense")
    am.add_argument("--output", required=True)
    am.add_argument("--variant", default="T658R")
    am.set_defaults(func=_alphamissense)

    foldx = subparsers.add_parser("foldx")
    foldx.add_argument("--binary", required=True)
    foldx.add_argument("--input-pdb", required=True)
    foldx.add_argument("--output", required=True)
    foldx.add_argument("--dry-run", action="store_true")
    foldx.set_defaults(func=_foldx)

    results = subparsers.add_parser("results")
    results.add_argument("--md", required=True)
    results.add_argument("--output", required=True)
    results.add_argument("--alphamissense")
    results.add_argument("--foldx-monomer")
    results.add_argument("--foldx-dimer")
    results.set_defaults(func=_results)

    md = subparsers.add_parser("md", help="run OpenMM pipeline stages")
    md.add_argument("--config", required=True)
    md.add_argument("--stages", default="0,2-7")
    md.add_argument("--replica", type=int)
    md.set_defaults(func=_md_run)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
