"""OpenMM pipeline orchestrator for the deposited apo systems.

Dispatches stages in order. Each stage is its own Python script in stages/.
This script:
  - Parses --stages 1-7 / --stages 4 / --stages 1,3,5 style ranges
  - Verifies preconditions (config.yaml exists, conda env active)
  - Runs each stage script in a subprocess
  - Aborts the moment any stage exits non-zero (no continuation, no retry)
  - Production stage runs N times (one per replica) if included

Usage:
  python src/itga3/md/pipeline.py                         # apo stages 0,2-7
  python src/itga3/md/pipeline.py --stages 0,2-3          # validate, build, minimize
  python src/itga3/md/pipeline.py --stages 6 --replica 1  # one production replica
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PYTHON = sys.executable

STAGES = {
    0: "validate",
    2: "build_system",
    3: "minimize",
    4: "nvt",
    5: "npt",
    6: "produce",  # special: replicates
    7: "analyze",
}


def parse_stages(s: str) -> list[int]:
    """Parse '0-7' / '4' / '1,3,5' → list of stage indices."""
    out: set[int] = set()
    for chunk in s.split(","):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(chunk))
    return sorted(s for s in out if s in STAGES)


def run_stage(idx: int, extra_args: list[str]) -> None:
    module = f"itga3.md.stages.{STAGES[idx]}"
    cmd = [PYTHON, "-m", module, *extra_args]
    print(f"\n{'─' * 78}")
    print(f">>> Stage {idx}: {module}  (extra args: {extra_args})")
    print(f"{'─' * 78}")
    result = subprocess.run(cmd, cwd=REPO)
    if result.returncode != 0:
        sys.exit(f"FATAL: stage {idx} ({module}) exited {result.returncode}. Aborting pipeline.")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stages", default="0,2-7", help="stage range, e.g. 0,2-7 / 4 / 2,3,5")
    parser.add_argument(
        "--replica",
        type=int,
        default=None,
        help="for stage 6 only: replica index (1-N). If omitted, runs all N replicas serially.",
    )
    args = parser.parse_args()

    # Pre-flight: are we in the right conda env?
    expected_env = "itga3-t658r-md"
    if os.environ.get("CONDA_DEFAULT_ENV", "") != expected_env:
        print(
            f"WARNING: CONDA_DEFAULT_ENV='{os.environ.get('CONDA_DEFAULT_ENV', '')}', expected '{expected_env}'."
        )
        print(
            f"         Cluster wrappers normally `conda activate {expected_env}` first. If you're running locally,"
        )
        print(
            "         activate the env before re-running. Proceeding only because some HPC setups don't export this var..."
        )

    stages_to_run = parse_stages(args.stages)
    print(f"Running stages: {stages_to_run}")

    # Load config + count replicas (needed for stage 6 fan-out)
    from itga3.md.lib import config

    cfg = config.load_config()
    n_replicas = config.must_get(cfg, "replicas.count")

    for s in stages_to_run:
        if s == 6:
            # Production: fan out across replicas
            if args.replica is not None:
                run_stage(6, ["--replica", str(args.replica)])
            else:
                for r in range(1, n_replicas + 1):
                    run_stage(6, ["--replica", str(r)])
        else:
            run_stage(s, [])

    print("\n" + "=" * 78)
    print(">>> ALL STAGES COMPLETED SUCCESSFULLY")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
