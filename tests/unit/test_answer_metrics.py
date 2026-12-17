"""Tests unitaires du service de métriques RAGAS par réponse + endpoint `/evaluate-answer`.

runner injecté (aucun ragas, aucun Ollama) ; chunks dans tmp_path ; retry NaN,
consignation honnête et cas dégénérés (aucune source / ids inconnus) vérifiés.
"""

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import answer_metrics as am  # noqa: E402
import main  # noqa: E402


def _chunks(path: Path) -> Path:
    rows = [
        {"chunk_id": "c1", "text": "texte un"},
        {"chunk_id": "c2", "text": "texte deux"},
    ]
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    return path


def test_evaluate_happy_path(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    calls: list[list[str]] = []

    def runner(question: str, answer: str, contexts: list[str]):
        calls.append(contexts)
        return 0.8, 0.7, []

    svc = am.AnswerMetricsService(runner=runner, chunks_path=chunks)
    result = svc.evaluate("question", "réponse", ["c1", "c2", "inconnu"])
    assert result.faithfulness == 0.8
    assert result.answer_relevancy == 0.7
    assert result.n_contexts == 2  # l'id inconnu est ignoré, pas fatal
    assert result.error == ""
    assert result.duration_s >= 0
    assert calls == [["texte un", "texte deux"]]


def test_nan_retry_unique_then_honest(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    calls: list[int] = []

    def runner(question: str, answer: str, contexts: list[str]):
        calls.append(1)
        return None, 0.5, []  # faithfulness toujours NaN

    svc = am.AnswerMetricsService(runner=runner, chunks_path=chunks)
    result = svc.evaluate("q", "r", ["c1"])
    assert result.faithfulness is None
    assert result.answer_relevancy == 0.5  # la relevancy non-None est conservée
    assert len(calls) == 2  # retry UNIQUE puis consignation honnête
    assert "NaN après retry" in result.error


def test_nan_retry_recovers(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    values = [(None, None, []), (0.9, 0.6, [])]

    def runner(question: str, answer: str, contexts: list[str]):
        return values.pop(0)

    svc = am.AnswerMetricsService(runner=runner, chunks_path=chunks)
    result = svc.evaluate("q", "r", ["c1"])
    assert result.faithfulness == 0.9
    assert result.answer_relevancy == 0.6
    assert "retry" in result.error


def test_runner_exception_recorded(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")

    def runner(question: str, answer: str, contexts: list[str]):
        raise ValueError("boom")

    svc = am.AnswerMetricsService(runner=runner, chunks_path=chunks)
    result = svc.evaluate("q", "r", ["c1"])
    assert result.faithfulness is None
    assert result.answer_relevancy is None
    assert "ValueError" in result.error


def test_no_sources_or_unknown_ids(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    svc = am.AnswerMetricsService(
        runner=lambda q, a, c: (1.0, 1.0, []), chunks_path=chunks
    )
    result = svc.evaluate("q", "r", [])
    assert result.n_contexts == 0
    assert "aucune source" in result.error
    result2 = svc.evaluate("q", "r", ["inconnu"])
    assert result2.n_contexts == 0
    assert "inconnu" in result2.error


def test_endpoint(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    main.app.state.answer_metrics_service = am.AnswerMetricsService(
        runner=lambda q, a, c: (0.9, 0.8, []), chunks_path=chunks
    )
    try:
        with TestClient(main.app) as client:
            r = client.post(
                "/evaluate-answer",
                json={
                    "question": "q",
                    "answer": "r",
                    "source_chunk_ids": ["c1"],
                },
            )
            assert r.status_code == 200
            body = r.json()
            assert body["faithfulness"] == 0.9
            assert body["answer_relevancy"] == 0.8
            assert body["n_contexts"] == 1
            assert body["error"] == ""
    finally:
        main.app.state.answer_metrics_service = None
