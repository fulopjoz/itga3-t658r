from __future__ import annotations

from pathlib import Path

from itga3.foldx import foldx_commands, parse_average

FIXTURES = Path(__file__).parent / "fixtures"


def test_parse_foldx_average() -> None:
    result = parse_average(FIXTURES / "Average_example_Repair.fxout")
    assert result.structure == "example_Repair"
    assert result.standard_deviation_kcal_per_mol == 0.114
    assert result.delta_delta_g_kcal_per_mol == -0.370


def test_foldx_command_records_exact_mutation_inputs(tmp_path: Path) -> None:
    input_pdb = tmp_path / "input.pdb"
    commands = foldx_commands(Path("foldx"), input_pdb, tmp_path / "output")
    assert "--command=RepairPDB" in commands[0]
    assert "--command=BuildModel" in commands[1]
    assert "--numberOfRuns=3" in commands[1]
    assert any(part.startswith("--mutant-file=") for part in commands[1])
