"""Load the protocol parameters used by the MD stages.

The selected YAML file is included in each stage manifest.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:
    yaml = None  # type: ignore


REPO = Path(__file__).resolve().parents[4]
DEFAULT_CONFIG_PATH = REPO / "configs/md/apo-t658r.yml"


def _active_config_path() -> Path:
    """Return the config path selected by ``ITGA3_CONFIG``.

    Relative overrides are resolved from the repository root. A configured but
    missing path is an error rather than a request to use the default.
    """
    override = os.environ.get("ITGA3_CONFIG")
    if override:
        p = Path(override)
        if not p.is_absolute():
            p = (REPO / p).resolve()
        if not p.exists():
            raise ConfigError(f"FATAL: ITGA3_CONFIG points to a non-existent file: {p}")
        return p
    return DEFAULT_CONFIG_PATH


CONFIG_PATH = DEFAULT_CONFIG_PATH


class ConfigError(SystemExit):
    """Configuration error."""


def _require_yaml() -> None:
    if yaml is None:
        raise ConfigError("FATAL: PyYAML not installed. Activate the itga3-struct conda env first.")


def load_config(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the pipeline YAML file.

    Resolution order:
      1. explicit `path` argument (callers may pin a specific file)
      2. ITGA3_CONFIG environment variable (resolved via _active_config_path)
      3. configs/md/apo-t658r.yml
    """
    _require_yaml()
    if path is None:
        path = _active_config_path()
    if not path.exists():
        raise ConfigError(f"FATAL: config not found at {path}")
    text = path.read_text()
    try:
        cfg = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise ConfigError(f"FATAL: config YAML parse error in {path}: {e}")
    if not isinstance(cfg, dict):
        raise ConfigError(f"FATAL: config root is not a dict: got {type(cfg).__name__}")
    cfg["_text"] = text  # for hashing in manifest.py
    cfg["_path"] = str(path)
    return cfg


def must_get(cfg: dict[str, Any], dotted_key: str) -> Any:
    """Get a config value by dotted key (e.g. 'equilibration.nvt.duration_ps').
    Raise an error if the key is missing.
    """
    cur = cfg
    for part in dotted_key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ConfigError(f"FATAL: required config key missing: {dotted_key}")
        cur = cur[part]
    return cur


def resolve_path(cfg: dict[str, Any], dotted_key: str) -> Path:
    """Resolve a config path key against the repository root."""
    rel = must_get(cfg, dotted_key)
    if not isinstance(rel, str):
        raise ConfigError(f"FATAL: config key {dotted_key} must be a string path")
    path = (REPO / rel).resolve()
    return path


def ensure_dir(path: Path) -> Path:
    """Create a directory if missing; return the path."""
    path.mkdir(parents=True, exist_ok=True)
    return path
