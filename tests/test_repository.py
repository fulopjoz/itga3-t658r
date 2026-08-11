from __future__ import annotations

import re
from pathlib import Path

from itga3.compare import compare_md
from itga3.results import write_results
from itga3.stage_data import load_sources

REPOSITORY = Path(__file__).resolve().parents[1]


def test_reference_outputs_compare_to_themselves() -> None:
    reference = REPOSITORY / "reference/md"
    assert compare_md(reference, reference) == []


def test_result_manifest_can_be_generated(tmp_path: Path) -> None:
    output = tmp_path / "results.tsv"
    row_count = write_results(REPOSITORY / "reference/md", output)
    assert row_count == 25
    text = output.read_text(encoding="utf-8")
    assert "permutation_p\tabsolute mean difference\t0.006061" in text


def test_data_mapping_has_unique_safe_destinations() -> None:
    records = load_sources(REPOSITORY / "configs/data_sources.json")
    destinations = [Path(record["destination"]) for record in records]
    assert len(destinations) == len(set(destinations))
    assert all(not path.is_absolute() and ".." not in path.parts for path in destinations)


def test_repository_code_has_no_user_absolute_path() -> None:
    roots = [REPOSITORY / name for name in ("src", "scripts", "configs")]
    offenders: list[str] = []
    for root in roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix not in {".pyc"}:
                if re.search(r"/home/[^/\s]+/", path.read_text(encoding="utf-8", errors="ignore")):
                    offenders.append(str(path.relative_to(REPOSITORY)))
    assert offenders == []


def test_md_system_build_has_an_explicit_seed() -> None:
    stage = REPOSITORY / "src/itga3/md/stages/build_system.py"
    assert "random.seed(build_seed)" in stage.read_text(encoding="utf-8")
    for path in (REPOSITORY / "configs/md").glob("*.yml"):
        assert "build_seed: 658" in path.read_text(encoding="utf-8")
