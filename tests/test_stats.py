from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from itga3.stats import exact_permutation_p, hedges_g

REPOSITORY = Path(__file__).resolve().parents[1]


def test_reported_permutation_is_exhaustive() -> None:
    arrays = np.load(REPOSITORY / "reference/md/genu_angle.npz", allow_pickle=True)
    result = exact_permutation_p(arrays["apoT_half_means"], arrays["apoWT_half_means"])
    assert result == (1 / 165, 1, 165)


def test_reported_hedges_g() -> None:
    arrays = np.load(REPOSITORY / "reference/md/genu_angle.npz", allow_pickle=True)
    summary = json.loads((REPOSITORY / "reference/md/genu_angle_summary.json").read_text())
    observed = hedges_g(arrays["apoT_half_means"], arrays["apoWT_half_means"])
    assert np.isclose(observed, summary["hedges_g_apoT_vs_apoWT"])
