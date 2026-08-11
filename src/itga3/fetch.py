"""Fetch the separately deposited data record from Zenodo."""

from __future__ import annotations

import hashlib
import json
import shutil
import stat
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Any
from zipfile import ZipFile

ZENODO_API = "https://zenodo.org/api/records/{record_id}"


def _download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": "itga3-t658r/0.1"})
    with urllib.request.urlopen(request, timeout=300) as response, output.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)


def _verify_md5(path: Path, advertised: str) -> None:
    """Verify the MD5 checksum returned by Zenodo for one file."""
    if not advertised.startswith("md5:"):
        return
    digest = hashlib.md5()  # nosec B324 - Zenodo advertises MD5 file integrity
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    observed = digest.hexdigest()
    expected = advertised.removeprefix("md5:")
    if observed != expected:
        raise ValueError(f"Zenodo checksum mismatch: {path} (expected {expected}, got {observed})")


def _safe_path(root: Path, member_name: str) -> Path:
    """Resolve an archive member and reject paths outside ``root``."""
    normalized = member_name.replace("\\", "/")
    member = Path(normalized)
    if member.is_absolute():
        raise ValueError(f"archive contains an absolute path: {member_name!r}")
    root = root.resolve()
    target = (root / member).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"archive contains a path outside the destination: {member_name!r}")
    return target


def _extract_zip(archive: Path, destination: Path) -> list[Path]:
    """Extract regular ZIP members without allowing links or path traversal."""
    extracted: list[Path] = []
    with ZipFile(archive) as handle:
        members = handle.infolist()
        targets = [_safe_path(destination, member.filename) for member in members]
        for member, target in zip(members, targets):
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            mode = (member.external_attr >> 16) & 0o170000
            if mode == stat.S_IFLNK:
                raise ValueError(f"archive contains a symbolic link: {member.filename!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with handle.open(member) as source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted.append(target)
    return extracted


def _extract_tar(archive: Path, destination: Path) -> list[Path]:
    """Extract regular tar members without allowing links or path traversal."""
    extracted: list[Path] = []
    with tarfile.open(archive, mode="r:*") as handle:
        members = handle.getmembers()
        targets = [_safe_path(destination, member.name) for member in members]
        for member, target in zip(members, targets):
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if not member.isfile():
                raise ValueError(f"archive contains a non-regular member: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            source = handle.extractfile(member)
            if source is None:
                raise ValueError(f"could not read archive member: {member.name!r}")
            with source, target.open("wb") as output:
                shutil.copyfileobj(source, output)
            extracted.append(target)
    return extracted


def _extract_archive(archive: Path, destination: Path, archive_type: str = "") -> list[Path]:
    """Extract a supported archive into ``destination`` and return its files."""
    suffix = archive.name.lower()
    hint = archive_type.lower()
    if archive_type == "zip" or suffix.endswith(".zip") or hint.endswith(".zip"):
        return _extract_zip(archive, destination)
    if (
        archive_type in {"tar", "tar.gz", "tgz"}
        or hint.endswith((".tar", ".tar.gz", ".tgz"))
        or suffix.endswith((".tar", ".tar.gz", ".tgz"))
    ):
        return _extract_tar(archive, destination)
    raise ValueError(f"unsupported Zenodo archive format: {archive.name}")


def _is_archive(key: str, file_type: str) -> bool:
    """Return whether a Zenodo file should be extracted after download."""
    name = key.lower()
    return file_type.lower() in {"zip", "tar", "tar.gz", "tgz"} or name.endswith(
        (".zip", ".tar", ".tar.gz", ".tgz")
    )


def fetch_zenodo_record(record_id: str, destination: Path) -> list[Path]:
    """Download and extract every file in a Zenodo record.

    Archive files such as ``itga3-t658r-data.zip`` are extracted into
    ``destination``. Plain files are copied to their advertised relative paths.
    Zenodo's advertised MD5 is checked before either operation.
    """
    request = urllib.request.Request(
        ZENODO_API.format(record_id=record_id),
        headers={"User-Agent": "itga3-t658r/0.1"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        metadata: dict[str, Any] = json.load(response)
    destination.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    with tempfile.TemporaryDirectory(prefix=".zenodo-") as temporary:
        temporary_root = Path(temporary)
        for index, record in enumerate(metadata.get("files", [])):
            key = str(record["key"])
            temporary_file = temporary_root / f"file-{index}"
            _download(str(record["links"]["self"]), temporary_file)
            _verify_md5(temporary_file, str(record.get("checksum", "")))
            file_type = str(record.get("type", ""))
            if _is_archive(key, file_type):
                # Zenodo may omit ``type``. Keep the key as a format hint
                # because the temporary download has no filename suffix.
                archive_type = file_type or key
                downloaded.extend(_extract_archive(temporary_file, destination, archive_type))
                continue
            target = _safe_path(destination, key)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(temporary_file, target)
            downloaded.append(target)
    (destination / "ZENODO_RECORD.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return downloaded
