"""Checksum and manifest helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterable

READ_SIZE_BYTES = 1024 * 1024


def sha256_path(path: Path) -> str:
    """Return the SHA-256 digest of *path* without loading it into memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(READ_SIZE_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(paths: Iterable[Path], root: Path, output: Path) -> None:
    """Write a sorted GNU-compatible SHA-256 manifest."""
    rows = [f"{sha256_path(path)}  {path.relative_to(root)}" for path in sorted(paths)]
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")


def verify_manifest(manifest: Path, root: Path) -> list[str]:
    """Return human-readable errors for missing or checksum-mismatched files."""
    errors: list[str] = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            expected, relative = line.split(maxsplit=1)
        except ValueError:
            errors.append(f"line {line_number}: malformed checksum entry")
            continue
        path = root / relative.lstrip("* ")
        if not path.is_file():
            errors.append(f"missing: {relative}")
        elif sha256_path(path) != expected:
            errors.append(f"checksum mismatch: {relative}")
    return errors
