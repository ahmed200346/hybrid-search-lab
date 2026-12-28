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
from metrics import (
    dcg_at_k,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    ndcg_curve,
    precision_at_k,
    recall_at_k,
    recall_curve,
)  # noqa: E402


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


# --- Precision@k ---


def test_precision_at_k_perfect():
    assert precision_at_k({"c1", "c2"}, ["c1", "c2", "c3"], k=2) == 1.0


def test_precision_at_k_partial():
    # 2 pertinents sur 5 -> 2/5 = 0.4
    assert precision_at_k({"c1", "c2"}, ["c1", "x", "c2"], k=5) == 0.4


def test_precision_at_k_cutoff():
    # c2 hors top-3 -> 1/3
    assert precision_at_k({"c1", "c2"}, ["c1", "a", "b", "c2"], k=3) == pytest.approx(
        1 / 3
    )


def test_precision_empty_relevant_is_zero():
    assert precision_at_k(set(), ["c1"], k=5) == 0.0


# --- MRR@k ---


def test_mrr_at_k_first_position():
    assert mrr_at_k({"c1", "c2"}, ["c2", "c1"], k=5) == 1.0


def test_mrr_at_k_second_position():
    # premier pertinent en rang 2 -> 1/2 = 0.5
    assert mrr_at_k({"c2"}, ["c1", "c2", "c3"], k=5) == 0.5


def test_mrr_at_k_none_relevant():
    assert mrr_at_k({"c9"}, ["c1", "c2", "c3"], k=5) == 0.0


def test_mrr_empty_relevant_is_zero():
    assert mrr_at_k(set(), ["c1"], k=5) == 0.0


def test_mrr_at_k_cutoff():
    # pertinent en rang 6, hors top-5 -> 0.0
    assert mrr_at_k({"c2"}, ["c1", "a", "b", "c", "d", "c2"], k=5) == 0.0


# --- Hit Rate@k ---


def test_hit_rate_at_k_hit():
    assert hit_rate_at_k({"c2"}, ["c1", "c2", "c3"], k=5) == 1.0


def test_hit_rate_at_k_miss():
    assert hit_rate_at_k({"c9"}, ["c1", "c2", "c3"], k=5) == 0.0


def test_hit_rate_empty_relevant_is_zero():
    assert hit_rate_at_k(set(), ["c1"], k=5) == 0.0


# --- Courbes Recall@k / NDCG@k ---


def test_recall_curve():
    relevant = {"c1", "c2", "c3"}
    retrieved = ["c3", "x", "c1", "y", "c2"]
    curve = recall_curve(relevant, retrieved, ks=(1, 3, 5, 10))
    assert curve == {1: 1 / 3, 3: 2 / 3, 5: 1.0, 10: 1.0}


def test_recall_curve_default_ks():
    relevant = {"c1"}
    retrieved = ["x", "c1"]
    curve = recall_curve(relevant, retrieved)
    assert set(curve.keys()) == {1, 3, 5, 10}
    assert curve[1] == 0.0
    assert curve[3] == 1.0


def test_ndcg_curve():
    scores = {"c1": 2, "c2": 1, "c3": 0}
    retrieved = ["c1", "c2", "c3"]
    curve = ndcg_curve(scores, retrieved, ks=(1, 3, 5))
    # ndcg@1 : seul c1 en position 1, idcg sur le meilleur seul (2) -> 1.0
    assert curve[1] == pytest.approx(1.0)
    # ndcg@3 : ordre parfait, idcg sur 3 meilleurs -> 1.0
    assert curve[3] == pytest.approx(1.0)
    # ndcg@5 : seulement 3 docs, même idcg -> 1.0
    assert curve[5] == pytest.approx(1.0)


def test_ndcg_curve_suboptimal_rank1():
    # document non pertinent (score 0) en position 1 : ndcg@1 = 0,
    # ndcg@3 < 1 car ordre sous-optimal (c2 avant c1)
    scores = {"c1": 2, "c2": 1, "c3": 0}
    retrieved = ["c3", "c2", "c1"]
    curve = ndcg_curve(scores, retrieved, ks=(1, 3, 5))
    assert curve[1] == pytest.approx(0.0)
    idcg = 2 / math.log2(2) + 1 / math.log2(3)
    dcg3 = 0 + 1 / math.log2(3) + 2 / math.log2(4)
    assert curve[3] == pytest.approx(dcg3 / idcg)
    assert 0.6 < curve[3] < 0.8
