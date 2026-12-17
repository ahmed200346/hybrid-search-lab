"""Tests unitaires des métriques —  + protocole d'évaluation.

Inclut les cas de référence (recall parfait, NDCG gradué ≈ 1.0) et des valeurs
recalculées à la main pour vérifier les formules log2(pos+1) et les cas
limites documentées dans metrics.py.
"""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "evaluation"))

import metrics  # noqa: E402
from metrics import dcg_at_k, ndcg_at_k, recall_at_k  # noqa: E402


def test_recall_at_k_perfect():
    # cas de référence
    assert recall_at_k({1, 2, 3}, [1, 2, 3, 4, 5], k=5) == 1.0


def test_recall_at_k_partial_and_cutoff():
    assert recall_at_k({"c1", "c2"}, ["c3", "c1", "c4", "c5", "c2"], k=5) == 1.0
    # c2 hors du top-5 -> 1/2
    assert recall_at_k({"c1", "c2"}, ["c1", "a", "b", "c", "d", "c2"], k=5) == 0.5


def test_recall_empty_relevant_is_zero():
    assert recall_at_k(set(), ["c1"], k=5) == 0.0


def test_ndcg_at_k_graded():
    # cas de référence : DCG = 2/log2(2) + 1/log2(3) + 0 ≈ 2.63 ; IDCG identique
    relevant = {"c1": 2, "c2": 1, "c3": 0}
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    expected_dcg = 2 / math.log2(2) + 1 / math.log2(3)
    assert dcg_at_k(relevant, retrieved, k=5) == pytest.approx(expected_dcg)
    assert abs(ndcg_at_k(relevant, retrieved, k=5) - 1.0) < 0.01


def test_ndcg_at_k_hand_computed_suboptimal():
    # ordre inverse : DCG = 1/log2(2) + 2/log2(3) = 1 + 1.26186... = 2.26186
    # IDCG = 2/log2(2) + 1/log2(3) = 2.63093 ; NDCG ≈ 0.8597
    scores = {"a": 2, "b": 1}
    value = ndcg_at_k(scores, ["b", "a"], k=5)
    expected = (1 / math.log2(2) + 2 / math.log2(3)) / (
        2 / math.log2(2) + 1 / math.log2(3)
    )
    assert value == pytest.approx(expected)
    assert 0.85 < value < 0.87


def test_ndcg_all_zero_scores_is_zero():
    assert ndcg_at_k({"a": 0, "b": 0}, ["a", "b"], k=5) == 0.0
    assert ndcg_at_k({}, ["a", "b"], k=5) == 0.0


def test_ndcg_unknown_and_duplicate_ids():
    scores = {"a": 2}
    # doublon : seule la 1re occurrence compte -> pas de 2e gain en position 2
    assert ndcg_at_k(scores, ["a", "a", "b"], k=5) == pytest.approx(1.0)
    # id inconnu des scores -> gain 0, ne décale pas la position de "a"
    assert ndcg_at_k(scores, ["a", "x"], k=5) == pytest.approx(1.0)


def test_ndcg_retrieved_shorter_than_k():
    # un seul chunk récupéré (le bon) : DCG = 2/log2(2) = 2 ; IDCG (k=5) = 2.63093
    scores = {"a": 2, "b": 1}
    value = ndcg_at_k(scores, ["a"], k=5)
    assert value == pytest.approx(2 / (2 + 1 / math.log2(3)))


def test_invalid_k_rejected():
    with pytest.raises(ValueError):
        recall_at_k({"a"}, ["a"], k=0)
    with pytest.raises(ValueError):
        ndcg_at_k({"a": 1}, ["a"], k=-1)
    with pytest.raises(ValueError):
        dcg_at_k({"a": 1}, ["a"], k=0)


def test_evaluate_question_ground_truth_format():
    gt = {
        "id": "Q001",
        "relevant_chunks": ["c1", "c2"],
        "relevance_scores": {"c1": 2, "c2": 2, "c3": 1},
    }
    perfect = metrics.evaluate_question(gt, ["c1", "c2", "c3"], k=5)
    assert perfect.id == "Q001"
    assert perfect.recall == 1.0
    assert perfect.ndcg == pytest.approx(1.0)

    partial = metrics.evaluate_question(gt, ["c3", "x", "y"], k=5)
    assert partial.recall == 0.0
    # DCG = 1/log2(2) (c3 en position 1) ; IDCG = 2/log2(2) + 2/log2(3) + 1/log2(4)
    assert partial.ndcg == pytest.approx(
        (1 / math.log2(2)) / (2 / math.log2(2) + 2 / math.log2(3) + 1 / math.log2(4))
    )
