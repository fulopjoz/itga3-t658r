"""Prepare, execute, and parse the licensed FoldX workflow."""

from __future__ import annotations

import csv
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FoldXResult:
    structure: str
    standard_deviation_kcal_per_mol: float
    delta_delta_g_kcal_per_mol: float


def parse_average(path: Path) -> FoldXResult:
    """Parse a FoldX `Average_*.fxout` BuildModel table."""
    lines = path.read_text(encoding="utf-8").splitlines()
    for index, line in enumerate(lines):
        if line.startswith("Pdb\tSD\ttotal energy"):
            fields = next(csv.reader([lines[index + 1]], delimiter="\t"))
            return FoldXResult(fields[0], float(fields[1]), float(fields[2]))
    raise ValueError(f"BuildModel table not found in {path}")


def foldx_commands(foldx_binary: Path, input_pdb: Path, output_dir: Path) -> list[list[str]]:
    """Return the exact RepairPDB and three-run T658R BuildModel commands."""
    repaired_name = f"{input_pdb.stem}_Repair.pdb"
    common = [f"--pdb-dir={input_pdb.parent.resolve()}", f"--output-dir={output_dir.resolve()}"]
    return [
        [
            str(foldx_binary),
            "--command=RepairPDB",
            f"--pdb={input_pdb.name}",
            *common,
        ],
        [
            str(foldx_binary),
            "--command=BuildModel",
            f"--pdb={repaired_name}",
            f"--pdb-dir={output_dir.resolve()}",
            f"--output-dir={output_dir.resolve()}",
            f"--mutant-file={(output_dir / 'individual_list.txt').resolve()}",
            "--numberOfRuns=3",
        ],
    ]


def run_foldx(foldx_binary: Path, input_pdb: Path, output_dir: Path) -> Path:
    """Run the licensed FoldX executable without redistributing it."""
    if not foldx_binary.is_file() and shutil.which(str(foldx_binary)) is None:
        raise FileNotFoundError(f"FoldX executable not found: {foldx_binary}")
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "individual_list.txt").write_text("TA658R;\n", encoding="utf-8")
    for command in foldx_commands(foldx_binary, input_pdb, output_dir):
        subprocess.run(command, check=True)
    result = output_dir / f"Average_{input_pdb.stem}_Repair.fxout"
    if not result.is_file():
        raise RuntimeError(f"expected FoldX output was not created: {result}")
    return result
