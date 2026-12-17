"""Tests unitaires du module significativité — .

Déterminisme vérifié (seed fixe), cas dégénérés gérés sans exception.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "evaluation"))

import significance as sig  # noqa: E402


def test_bootstrap_ci_deterministic_and_contains_mean():
    values = [0.8, 1.0, 0.6, 0.9, 0.7, 0.5, 1.0, 0.4]
    low1, high1, mean1 = sig.bootstrap_mean_ci(values)
    low2, high2, mean2 = sig.bootstrap_mean_ci(values)
    assert (low1, high1, mean1) == (low2, high2, mean2)  # seed fixe
    assert low1 <= mean1 <= high1
    assert mean1 == pytest.approx(sum(values) / len(values))
    assert low1 < high1  # IC non dégénéré sur des valeurs variées


def test_bootstrap_constant_values_zero_width():
    low, high, mean = sig.bootstrap_mean_ci([0.5] * 10)
    assert low == high == mean == 0.5


def test_bootstrap_single_value_degenerate():
    assert sig.bootstrap_mean_ci([0.7]) == (0.7, 0.7, 0.7)


def test_bootstrap_empty_rejected():
    with pytest.raises(ValueError):
        sig.bootstrap_mean_ci([])


def test_wilcoxon_clear_difference_significant():
    a = [1.0, 1.0, 0.9, 1.0, 0.8, 1.0, 0.9, 1.0]  # hybrid
    b = [0.2, 0.3, 0.1, 0.4, 0.2, 0.3, 0.1, 0.2]  # sparse très en dessous
    res = sig.wilcoxon_paired(a, b, metric="recall@5", mode_a="hybrid", mode_b="sparse")
    assert res.n_pairs == 8
    assert res.p_value is not None and res.p_value < 0.05
    assert res.significant is True


def test_wilcoxon_identical_values_not_significant():
    a = [0.5, 0.6, 0.4, 0.7]
    res = sig.wilcoxon_paired(
        a, list(a), metric="ndcg@5", mode_a="hybrid", mode_b="hybrid"
    )
    assert res.significant is False
    assert res.p_value == 1.0
    assert "nulles" in res.note


def test_wilcoxon_mismatched_lengths_handled():
    res = sig.wilcoxon_paired(
        [1.0, 2.0], [1.0], metric="recall@5", mode_a="x", mode_b="y"
    )
    assert res.significant is None
    assert "longueurs" in res.note


def test_wilcoxon_empty_handled():
    res = sig.wilcoxon_paired([], [], metric="recall@5", mode_a="x", mode_b="y")
    assert res.significant is None
    assert res.n_pairs == 0


def test_best_single_mode():
    scores = {"dense": 0.7454, "sparse": 0.7824, "hybrid": 0.8287}
    assert sig.best_single_mode(scores, ["dense", "sparse"]) == "sparse"
    scores2 = {"dense": 0.9, "sparse": 0.5}
    assert sig.best_single_mode(scores2, ["dense", "sparse"]) == "dense"
