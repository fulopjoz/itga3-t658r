"""Stage 00: validate inputs and write a manifest."""

from __future__ import annotations

import sys
from pathlib import Path

from itga3.md.lib import config, manifest

REPO = Path(__file__).resolve().parents[4]

STAGE = "00_validate"


def main() -> int:
    cfg = config.load_config()
    output_dir = config.ensure_dir(config.resolve_path(cfg, "paths.output_root") / "00_validate")

    m = manifest.make_manifest(STAGE, cfg["_text"], REPO)

    # ---- Required inputs (hard-fail if missing) ----
    required = ["input_complex_pdb"]
    print(f"[{STAGE}] validating {len(required)} required inputs...")
    for key in required:
        path = config.resolve_path(cfg, f"paths.{key}")
        if not path.exists():
            raise SystemExit(f"FATAL: missing required input: {path} (config key paths.{key})")
        m.add_input(path, repo=REPO)
        print(f"  ✓ {path.relative_to(REPO)}  ({path.stat().st_size:,} bytes)")

    # ---- Required Python packages (hard-fail if missing) ----
    required_pkgs: list[tuple[str, str | None]] = [
        ("openmm", "8.4"),
        ("openmmforcefields", "0.15"),
        ("pdbfixer", None),
        ("MDAnalysis", "2.10"),
        ("numpy", "2"),
    ]
    print(f"[{STAGE}] validating {len(required_pkgs)} required packages...")
    for pkg, min_version_prefix in required_pkgs:
        try:
            mod = __import__(pkg)
            v = getattr(mod, "__version__", "?")
            if min_version_prefix and not v.startswith(min_version_prefix):
                print(f"  ⚠ {pkg} {v}  (expected to start with {min_version_prefix})")
                m.notes.append(
                    f"package version drift: {pkg} {v} vs expected {min_version_prefix}*"
                )
            else:
                print(f"  ✓ {pkg} {v}")
        except ImportError as e:
            raise SystemExit(f"FATAL: missing required package: {pkg} ({e})")

    # ---- Write manifest ----
    m.outputs.append(
        manifest.FileRecord(
            path=str((output_dir / "manifest.json").relative_to(REPO)),
            sha256="(self)",
            size_bytes=0,
        )
    )
    m.mark_done()
    m.write(output_dir / "manifest.json")
    print(f"[{STAGE}] ✓ wrote {output_dir.relative_to(REPO)}/manifest.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
