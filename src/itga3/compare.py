"""Compare recomputed molecular-dynamics outputs with deposited references."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

UNORDERED_DIAGNOSTIC_LISTS = {
    "contacts_summary.hbonds_differential_top",
    "contacts_summary.saltbridges_differential_top",
    "contacts_summary.saltbridges_involving_658",
}
# Small BLAS and CPU differences are expected across servers. This is below
# the precision used in the reported values.
NUMERIC_RTOL = 5e-6
NUMERIC_ATOL = 1e-7


def _compare_json(expected: Any, observed: Any, location: str, errors: list[str]) -> None:
    if location in UNORDERED_DIAGNOSTIC_LISTS:
        return
    if isinstance(expected, dict) and isinstance(observed, dict):
        if set(expected) != set(observed):
            errors.append(f"{location}: JSON keys differ")
            return
        for key in sorted(expected):
            _compare_json(expected[key], observed[key], f"{location}.{key}", errors)
    elif isinstance(expected, list) and isinstance(observed, list):
        if len(expected) != len(observed):
            errors.append(f"{location}: list lengths differ")
            return
        for index, (expected_item, observed_item) in enumerate(zip(expected, observed)):
            _compare_json(expected_item, observed_item, f"{location}[{index}]", errors)
    elif isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        if not np.isclose(expected, observed, rtol=NUMERIC_RTOL, atol=NUMERIC_ATOL, equal_nan=True):
            errors.append(f"{location}: expected {expected!r}, observed {observed!r}")
    elif expected != observed:
        errors.append(f"{location}: expected {expected!r}, observed {observed!r}")


def compare_md(reference: Path, observed: Path) -> list[str]:
    """Return comparison differences for the five deposited MD analyses."""
    errors: list[str] = []
    analyses = ("genu_angle", "rmsd", "rmsf", "contacts", "convergence")
    for stem in analyses:
        expected_npz = np.load(reference / f"{stem}.npz", allow_pickle=True)
        observed_npz = np.load(observed / f"{stem}.npz", allow_pickle=True)
        if set(expected_npz.files) != set(observed_npz.files):
            errors.append(f"{stem}.npz: array names differ")
        else:
            for name in expected_npz.files:
                expected_array = expected_npz[name]
                observed_array = observed_npz[name]
                if expected_array.dtype.kind in "OUS" or observed_array.dtype.kind in "OUS":
                    matches = np.array_equal(expected_array, observed_array)
                elif stem == "convergence" and name == "overlap_omega_matrix":
                    matches = np.allclose(
                        expected_array,
                        observed_array,
                        rtol=NUMERIC_RTOL,
                        atol=NUMERIC_ATOL,
                        equal_nan=True,
                    )
                else:
                    matches = np.allclose(
                        expected_array,
                        observed_array,
                        rtol=NUMERIC_RTOL,
                        atol=NUMERIC_ATOL,
                        equal_nan=True,
                    )
                if not matches:
                    errors.append(f"{stem}.npz:{name}: values differ")
        expected_json = json.loads((reference / f"{stem}_summary.json").read_text(encoding="utf-8"))
        observed_json = json.loads((observed / f"{stem}_summary.json").read_text(encoding="utf-8"))
        _compare_json(expected_json, observed_json, f"{stem}_summary", errors)
    return errors
