"""Tests unitaires de la fusion hybride RRF — .

Les cas de référence sont adaptés à l'API réelle (FusedHit + alias rrf_fuse).
Note : dans l'exemple historique de référence, A et B ont des scores RRF
arithmétiquement égaux (1/61 + 1/62 des deux côtés) — le test vérifie
l'égalité des scores et le départage déterministe plutôt qu'un vainqueur
arbitraire.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))

import hybrid  # noqa: E402
from hybrid import reciprocal_rank_fusion, rrf_fuse  # noqa: E402


def test_rrf_basic_tie_scores_and_deterministic_order():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("B", 0.95), ("A", 0.6), ("D", 0.5)]
    fused = rrf_fuse([dense, sparse], k=60)
    scores = dict(fused)
    expected_ab = 1 / 61 + 1 / 62
    assert scores["A"] == pytest.approx(expected_ab)
    assert scores["B"] == pytest.approx(expected_ab)
    assert {fused[0][0], fused[1][0]} == {"A", "B"}
    # Départage déterministe : meilleur rang égal (1), puis 1re apparition (dense d'abord).
    assert fused[0][0] == "A"
    assert fused[-1][0] == "D"
    assert scores["D"] == pytest.approx(1 / 63)


def test_rrf_empty_list():
    assert rrf_fuse([[], [("A", 1.0)]]) == [("A", 1 / 61)]


def test_clear_winner_when_present_in_both_top():
    fused = reciprocal_rank_fusion([["A", "B"], ["A", "C"]], k=60)
    assert fused[0].chunk_id == "A"
    assert fused[0].ranks == (1, 1)
    assert fused[0].score == pytest.approx(2 / 61)
    by_id = {h.chunk_id: h for h in fused}
    assert by_id["B"].ranks == (2, None)
    assert by_id["C"].ranks == (None, 2)
    assert by_id["B"].score == pytest.approx(1 / 62)


def test_weighted_variant_can_tip_the_balance():
    # Dense seul mettrait A devant ; pondérer la sparse x2 fait gagner B.
    fused = reciprocal_rank_fusion([["A", "B"], ["B"]], k=60, weights=[1.0, 2.0])
    assert fused[0].chunk_id == "B"
    assert fused[0].score == pytest.approx(1 / 62 + 2 / 61)
    assert fused[1].chunk_id == "A"
    assert fused[1].score == pytest.approx(1 / 61)


def test_duplicate_in_one_ranking_counted_once():
    fused = reciprocal_rank_fusion([["A", "A", "B"], ["B"]], k=60)
    by_id = {h.chunk_id: h for h in fused}
    assert by_id["A"].score == pytest.approx(1 / 61)  # pas de double comptage
    assert by_id["A"].ranks == (1, None)
    assert by_id["B"].ranks == (3, 1)
    assert fused[0].chunk_id == "B"


def test_fuse_two_shortcut():
    fused = hybrid.fuse_two(["A", "B"], ["B", "C"], k=60)
    assert fused[0].chunk_id == "B"
    assert fused[0].ranks == (2, 1)


def test_invalid_params_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"]], k=-1)
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"], ["B"]], weights=[1.0])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"]], weights=[-0.5])
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["A"]], weights=[float("inf")])


def test_no_rankings_no_hits():
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([[], []]) == []
