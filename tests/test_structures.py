from __future__ import annotations

import os
from pathlib import Path

import pytest

from itga3.structures import validate_structure_pair


@pytest.mark.skipif(
    "ITGA3_TEST_DATA" not in os.environ,
    reason="set ITGA3_TEST_DATA to a staged data-record directory",
)
def test_staged_structures() -> None:
    data = Path(os.environ["ITGA3_TEST_DATA"])
    report = validate_structure_pair(
        data / "structures/wt.pdb",
        data / "structures/t658r.pdb",
    )
    assert report["wt"]["residue_658"] == "THR"
    assert report["t658r"]["residue_658"] == "ARG"
    for role in ("wt", "t658r"):
        assert report[role]["calcium"] == 6
        assert report[role]["magnesium"] == 1
