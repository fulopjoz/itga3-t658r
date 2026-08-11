from __future__ import annotations

import hashlib
import json
from pathlib import Path

from itga3.stage_data import inventory, stage, strip_pdb_metadata


def test_strip_pdb_metadata_changes_only_record_selection(tmp_path: Path) -> None:
    source = tmp_path / "source.pdb"
    atom = b"ATOM      1  N   THR A   1      10.000  11.000  12.000  1.00 20.00           N  \n"
    hetatm = b"HETATM    2 MG    MG C   1      13.000  14.000  15.000  1.00 20.00          MG  \n"
    source.write_bytes(b"HEADER    01-JAN-00\nREMARK date and tag\n" + atom + hetatm + b"END\n")

    assert strip_pdb_metadata(source) == atom + hetatm + b"END\n"


def test_stage_records_transformed_checksum(tmp_path: Path) -> None:
    source_root = tmp_path / "source"
    source_root.mkdir()
    source = source_root / "original.pdb"
    source.write_bytes(b"REMARK remove\nATOM      1  N   GLY A   1\nEND\n")
    config = tmp_path / "sources.json"
    config.write_text(
        json.dumps(
            {
                "files": [
                    {
                        "source": "original.pdb",
                        "destination": "structures/wt.pdb",
                        "transform": "strip_pdb_metadata",
                        "role": "test",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    rows, errors = inventory(source_root, config)
    assert errors == []
    expected = b"ATOM      1  N   GLY A   1\nEND\n"
    assert rows[0]["sha256"] == hashlib.sha256(expected).hexdigest()

    destination = tmp_path / "staged"
    stage(source_root, config, destination)
    assert (destination / "structures/wt.pdb").read_bytes() == expected
    public_inventory = json.loads((destination / "DATA_INVENTORY.json").read_text())
    assert public_inventory == [
        {
            "path": "structures/wt.pdb",
            "role": "test",
            "size_bytes": len(expected),
            "sha256": hashlib.sha256(expected).hexdigest(),
        }
    ]
