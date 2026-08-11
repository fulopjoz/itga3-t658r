"""Write a JSON manifest for each pipeline stage.

The manifest records inputs, outputs, hashes, software versions, host details,
and the configuration used for the run.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

# ----------------------------------------------------------------------
# Hashing utilities
# ----------------------------------------------------------------------


def sha256_file(path: Path, chunk: int = 1 << 16) -> str:
    """SHA-256 hex digest of a file's contents (streaming, no full read)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_str(s: str) -> str:
    return sha256_bytes(s.encode("utf-8"))


# ----------------------------------------------------------------------
# Provenance dataclasses
# ----------------------------------------------------------------------


@dataclass
class FileRecord:
    path: str  # repo-relative if possible, else absolute
    sha256: str
    size_bytes: int

    @classmethod
    def from_path(cls, path: Path, repo: Optional[Path] = None) -> "FileRecord":
        path = path.resolve()
        display = str(path.relative_to(repo)) if repo and repo in path.parents else str(path)
        return cls(path=display, sha256=sha256_file(path), size_bytes=path.stat().st_size)


@dataclass
class HostInfo:
    type: str  # "pbs" | "slurm" | "local"
    node: str
    os: str
    python: str
    openmm_platform: Optional[str] = None  # filled by stages that touch OpenMM
    cuda_version: Optional[str] = None
    gpu: Optional[str] = None

    @classmethod
    def detect(cls) -> "HostInfo":
        """Detect the runtime without selecting a scheduler."""
        host_type = "local"
        if os.environ.get("PBS_JOBID"):
            host_type = "pbs"
        elif os.environ.get("SLURM_JOB_ID"):
            host_type = "slurm"
        # GPU detection (best-effort, won't fail if no nvidia-smi)
        gpu = None
        cuda = None
        try:
            out = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if out.returncode == 0:
                gpu = out.stdout.strip().splitlines()[0]
        except Exception:
            pass
        try:
            out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=5)
            if out.returncode == 0:
                for line in out.stdout.splitlines():
                    if "release" in line.lower():
                        cuda = line.strip()
                        break
        except Exception:
            pass
        return cls(
            type=host_type,
            node=socket.gethostname(),
            os=platform.platform(),
            python=sys.version.split()[0],
            gpu=gpu,
            cuda_version=cuda,
        )


@dataclass
class Manifest:
    pipeline_version: str
    stage: str  # e.g. "00_validate"
    git_sha: str
    config_hash: str  # SHA-256 of the config.yaml content used
    conda_env_hash: str  # SHA-256 of the env lockfile content
    started_utc: str
    finished_utc: Optional[str] = None
    host: Optional[HostInfo] = None
    inputs: list[FileRecord] = field(default_factory=list)
    outputs: list[FileRecord] = field(default_factory=list)
    config: dict = field(default_factory=dict)
    invariants: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=False, default=str)

    def write(self, path: Path) -> None:
        path.write_text(self.to_json() + "\n")

    def add_input(self, path: Path, repo: Optional[Path] = None) -> None:
        self.inputs.append(FileRecord.from_path(path, repo))

    def add_output(self, path: Path, repo: Optional[Path] = None) -> None:
        self.outputs.append(FileRecord.from_path(path, repo))

    def mark_done(self) -> None:
        self.finished_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()


# ----------------------------------------------------------------------
# Helpers used by every stage
# ----------------------------------------------------------------------

PIPELINE_VERSION = "itga3-t658r-md/1.0.0"


def git_sha(repo: Path) -> str:
    """Current git HEAD SHA (short) of the repo. Returns 'unknown' if not a git repo."""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return out.stdout.strip()
    except Exception:
        return "unknown"


def env_lockfile_hash(repo: Path) -> str:
    """SHA-256 of the env lockfile, so any env change invalidates downstream manifests."""
    lock = repo / "environment-md.yml"
    if not lock.exists():
        return "missing"
    return sha256_file(lock)


def make_manifest(stage: str, config_yaml_text: str, repo: Path) -> Manifest:
    """Initialise a manifest with run-time details."""
    return Manifest(
        pipeline_version=PIPELINE_VERSION,
        stage=stage,
        git_sha=git_sha(repo),
        config_hash=sha256_str(config_yaml_text),
        conda_env_hash=env_lockfile_hash(repo),
        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        host=HostInfo.detect(),
    )


def verify_input(path: Path, expected_sha256: str) -> None:
    """Stop if the input file does not match the expected hash."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise SystemExit(
            f"FATAL: input hash mismatch for {path}\n"
            f"  expected: {expected_sha256}\n"
            f"  actual:   {actual}\n"
            f"  Refusing to run on a different input. Update manifest or fix the file."
        )
