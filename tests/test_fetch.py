from __future__ import annotations

from pathlib import Path
from zipfile import ZipFile

import pytest

from itga3.fetch import _extract_archive, _extract_zip


def test_zip_extraction_writes_regular_members(tmp_path: Path) -> None:
    archive = tmp_path / "data.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("structures/wt.pdb", "ATOM\n")
        handle.writestr("DATA_INVENTORY.json", "[]\n")

    destination = tmp_path / "data"
    extracted = _extract_zip(archive, destination)

    assert {path.relative_to(destination).as_posix() for path in extracted} == {
        "structures/wt.pdb",
        "DATA_INVENTORY.json",
    }
    assert (destination / "structures/wt.pdb").read_text() == "ATOM\n"


def test_zip_extraction_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as handle:
        handle.writestr("../outside.txt", "not allowed")

    with pytest.raises(ValueError, match="outside"):
        _extract_zip(archive, tmp_path / "data")


def test_archive_type_hint_handles_zenodo_temp_name(tmp_path: Path) -> None:
    archive = tmp_path / "file-0"
    with ZipFile(archive, "w") as handle:
        handle.writestr("DATA_INVENTORY.json", "[]\n")

    destination = tmp_path / "data"
    extracted = _extract_archive(archive, destination, "itga3-t658r-data.zip")

    assert [path.name for path in extracted] == ["DATA_INVENTORY.json"]
