"""Build the small Zenodo data record from a prepared source directory."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any

from .checksums import sha256_path, write_manifest

RESTRICTED_SUFFIXES = {".bam", ".cram", ".fastq", ".fq", ".vcf", ".gvcf"}
PDB_RECORD_PREFIXES = (b"ATOM  ", b"HETATM", b"TER   ", b"CONECT", b"END")


def strip_pdb_metadata(path: Path) -> bytes:
    """Keep only PDB records needed by structure readers and MD setup."""
    lines = path.read_bytes().splitlines(keepends=True)
    retained = [line for line in lines if line.startswith(PDB_RECORD_PREFIXES)]
    if not retained or not any(line.startswith((b"ATOM  ", b"HETATM")) for line in retained):
        raise ValueError(f"no coordinate records found in {path}")
    return b"".join(retained)


def transformed_bytes(path: Path, transform: str | None) -> bytes:
    """Read a source file and apply its declared deterministic transform."""
    if transform is None:
        return path.read_bytes()
    if transform == "strip_pdb_metadata":
        return strip_pdb_metadata(path)
    raise ValueError(f"unsupported data transform: {transform}")


def load_sources(config: Path) -> list[dict[str, str]]:
    """Load a source mapping and reject duplicate output paths."""
    document: dict[str, Any] = json.loads(config.read_text(encoding="utf-8"))
    records = document.get("files")
    if not isinstance(records, list) or not records:
        raise ValueError("data source config contains no files")
    destinations = [record["destination"] for record in records]
    if len(destinations) != len(set(destinations)):
        raise ValueError("duplicate destination in data source config")
    return records


def inventory(source_root: Path, config: Path) -> tuple[list[dict[str, object]], list[str]]:
    """Resolve source files and return metadata plus validation errors."""
    rows: list[dict[str, object]] = []
    errors: list[str] = []
    for record in load_sources(config):
        source = source_root / record["source"]
        if source.suffix.lower() in RESTRICTED_SUFFIXES:
            errors.append(f"restricted file type: {source}")
            continue
        if not source.is_file():
            errors.append(f"missing: {source}")
            continue
        content = transformed_bytes(source, record.get("transform"))
        rows.append({**record, "size_bytes": len(content), "sha256": _sha256_bytes(content)})
    return rows, errors


def _sha256_bytes(content: bytes) -> str:
    """Return a SHA-256 digest for in-memory staged content."""
    return hashlib.sha256(content).hexdigest()


def stage(source_root: Path, config: Path, destination: Path, hardlink: bool = True) -> Path:
    """Stage mapped files and write the public inventory and checksum list."""
    rows, errors = inventory(source_root, config)
    if errors:
        raise FileNotFoundError("\n".join(errors))

    staged: list[Path] = []
    for record in rows:
        source = source_root / str(record["source"])
        target = destination / str(record["destination"])
        target.parent.mkdir(parents=True, exist_ok=True)
        transform = str(record["transform"]) if record.get("transform") else None
        if target.exists():
            if sha256_path(target) != record["sha256"]:
                raise FileExistsError(f"existing staged file has wrong checksum: {target}")
        elif transform:
            target.write_bytes(transformed_bytes(source, transform))
        elif hardlink:
            try:
                os.link(source, target)
            except OSError:
                shutil.copy2(source, target)
        else:
            shutil.copy2(source, target)
        staged.append(target)

    public_rows = [
        {
            "path": str(record["destination"]),
            "role": record.get("role", ""),
            "size_bytes": record["size_bytes"],
            "sha256": record["sha256"],
        }
        for record in rows
    ]
    inventory_path = destination / "DATA_INVENTORY.json"
    inventory_path.write_text(
        json.dumps(public_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    staged.append(inventory_path)
    checksum_path = destination / "CHECKSUMS.sha256"
    write_manifest(staged, destination, checksum_path)
    return checksum_path
