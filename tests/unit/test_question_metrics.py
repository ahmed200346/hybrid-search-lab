"""Tests unitaires du service de métriques par question + endpoint `/question-metrics`.

search_fn injectée (aucun index, aucun Ollama) ; vérités terrain dans tmp_path ;
métriques recalculées à la main ; normalisation conservatrice vérifiée.
"""

import json
import math
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
import question_metrics as qm  # noqa: E402


def _write_gt(path: Path) -> None:
    rows = [
        {
            "id": "Q1",
            "question": "À quelle heure le taux est-il publié ?",
            "category": "keyword",
            "relevant_chunks": ["a"],
            "relevance_scores": {"a": 2, "b": 1},
        },
        {
            "id": "Q2",
            "question": "question deux",
            "category": "semantic",
            "relevant_chunks": ["c"],
            "relevance_scores": {"c": 2},
        },
    ]
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )


def _search(question: str, mode: str, top_k: int) -> list[str]:
    return {"dense": ["a"], "sparse": ["c"], "hybrid": ["a", "c"]}[mode][:top_k]


def _service(tmp_path: Path, search_fn=_search) -> qm.QuestionMetricsService:
    gt = tmp_path / "gt.jsonl"
    _write_gt(gt)
    return qm.QuestionMetricsService(
        search_fn=search_fn, gt_paths=(("frozen", gt),), max_retries=1, retry_sleep=0.0
    )


def test_normalize_conservative():
    assert qm.normalize_question("  À  Quelle Heure ?? ") == "à quelle heure"
    assert qm.normalize_question("l’apostrophe") == qm.normalize_question(
        "l'apostrophe"
    )
    # pas de fuzzy : une variante lexicale ne correspond PAS
    assert qm.normalize_question("heure publication taux") != qm.normalize_question(
        "À quelle heure le taux est-il publié ?"
    )


def test_match_normalise_sans_ponctuation_finale(tmp_path: Path):
    svc = _service(tmp_path)
    match = svc.match("à quelle heure le taux est-il publié")  # sans « ? »
    assert match is not None
    assert match.question_id == "Q1"
    assert match.source_set == "frozen"
    assert svc.match("question inconnue ?") is None


def test_run_hand_computed(tmp_path: Path):
    result = _service(tmp_path).run(
        "À quelle heure le taux est-il publié ?", mode="hybrid"
    )
    assert result.matched
    assert result.question_id == "Q1"
    assert result.k == 5  # figé par le protocole
    # hybrid -> ["a", "c"] : recall = 1/1 = 1.0 ;
    # ndcg = (2/log2(2)) / (2 + 1/log2(3))
    assert result.recall_at_5 == 1.0
    assert result.ndcg_at_5 == pytest.approx(2 / (2 + 1 / math.log2(3)), abs=1e-3)
    # precision = 1/5 = 0.2 ; mrr = 1/1 = 1.0 ; hit_rate = 1.0
    assert result.precision_at_5 == pytest.approx(0.2)
    assert result.mrr_at_5 == pytest.approx(1.0)
    assert result.hit_rate_at_5 == pytest.approx(1.0)
    assert result.retrieved_chunk_ids == ["a", "c"]
    assert result.duration_s >= 0


def test_run_unmatched(tmp_path: Path):
    result = _service(tmp_path).run("autre question", mode="hybrid")
    assert not result.matched
    assert result.question_id is None
    assert result.recall_at_5 is None
    assert result.precision_at_5 is None
    assert result.mrr_at_5 is None
    assert result.hit_rate_at_5 is None


def test_endpoint_matched_and_unmatched(tmp_path: Path):
    main.app.state.question_metrics_service = _service(tmp_path)
    try:
        with TestClient(main.app) as client:
            r = client.post(
                "/question-metrics",
                json={"question": "question deux", "mode": "dense"},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["matched"] is True
            assert body["question_id"] == "Q2"
            assert body["recall_at_5"] == 0.0  # dense=["a"], relevant=["c"]
            assert body["ndcg_at_5"] == 0.0
            assert body["precision_at_5"] == 0.0
            assert body["mrr_at_5"] == 0.0
            assert body["hit_rate_at_5"] == 0.0
            assert body["k"] == 5
            r2 = client.post("/question-metrics", json={"question": "hors jeu"})
            assert r2.status_code == 200
            assert r2.json()["matched"] is False
    finally:
        main.app.state.question_metrics_service = None


def test_endpoint_search_failure_502(tmp_path: Path):
    def boom(question: str, mode: str, top_k: int) -> list[str]:
        raise RuntimeError("ollama down")

    main.app.state.question_metrics_service = _service(tmp_path, search_fn=boom)
    try:
        with TestClient(main.app) as client:
            r = client.post(
                "/question-metrics",
                json={"question": "question deux", "mode": "dense"},
            )
            assert r.status_code == 502
            assert "retrieval" in r.json()["detail"]
    finally:
        main.app.state.question_metrics_service = None
