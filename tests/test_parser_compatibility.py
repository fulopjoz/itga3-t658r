from __future__ import annotations

import os
import warnings
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    "ITGA3_TEST_DATA" not in os.environ,
    reason="set ITGA3_TEST_DATA to a staged data-record directory",
)


def _paths() -> tuple[Path, Path]:
    root = Path(os.environ["ITGA3_TEST_DATA"]) / "structures"
    return root / "wt.pdb", root / "t658r.pdb"


def test_openmm_reads_md_inputs() -> None:
    app = pytest.importorskip("openmm.app")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="WARNING: duplicate atom.*")
        counts = [sum(1 for _ in app.PDBFile(str(path)).topology.atoms()) for path in _paths()]
    assert counts == [13_319, 26_089]


def test_mdtraj_reads_md_inputs() -> None:
    mdtraj = pytest.importorskip("mdtraj")
    counts = [mdtraj.load_pdb(str(path)).n_atoms for path in _paths()]
    assert counts == [13_319, 26_362]


def test_biopython_reads_md_inputs() -> None:
    parser_module = pytest.importorskip("Bio.PDB")
    parser = parser_module.PDBParser(QUIET=True)
    counts = [
        sum(1 for _ in parser.get_structure(path.stem, path).get_atoms()) for path in _paths()
    ]
    assert counts == [13_319, 26_089]


def test_biotite_reads_md_inputs() -> None:
    pdb_module = pytest.importorskip("biotite.structure.io.pdb")
    counts = []
    for path in _paths():
        pdb_file = pdb_module.PDBFile.read(path)
        counts.append(pdb_file.get_structure(model=1).array_length())
    assert counts == [13_319, 26_362]


def test_mdanalysis_reads_md_inputs() -> None:
    mdanalysis = pytest.importorskip("MDAnalysis")
    counts = [mdanalysis.Universe(str(path)).atoms.n_atoms for path in _paths()]
    assert counts == [13_319, 26_362]


def test_pymol_reads_md_inputs() -> None:
    pymol2 = pytest.importorskip("pymol2")
    counts: list[int] = []
    with pymol2.PyMOL() as session:
        for index, path in enumerate(_paths()):
            name = f"structure_{index}"
            session.cmd.load(str(path), name)
            counts.append(session.cmd.count_atoms(name))
    assert counts == [13_319, 26_362]
