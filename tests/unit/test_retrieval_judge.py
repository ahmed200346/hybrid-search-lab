"""Tests unitaires — métriques de retrieval jugées LLM + embeddings.

Couvrez :
1. Formules PURES (precision/hit/MRR/NDCG/cosinus) — valeurs calculées à la main.
2. Service avec runner injecté (aucun Ollama) : métriques, retry unique puis
   null honnête, ids inconnus, absence de source.
3. Runner réel par défaut via MockTransport : embeddings batch + juge
   `format="json"` / `think=false` / temp 0 — JSON invalide → erreur honnête.
4. Endpoint `/evaluate-retrieval` avec service injecté.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
import retrieval_judge as rj  # noqa: E402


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


def _v(rank: int, rel: int) -> rj.ChunkVerdict:
    return rj.ChunkVerdict(rank=rank, chunk_id=f"c{rank}", relevance=rel)


# =====================================================================
# 1. Formules pures (normalisées [0, 1])
# =====================================================================


def test_cosine():
    assert rj.cosine([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert rj.cosine([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert rj.cosine([0.0, 0.0], [1.0, 1.0]) == 0.0  # vecteur nul → 0.0


def test_precision_and_hit():
    vs = [_v(1, 2), _v(2, 0), _v(3, 1), _v(4, 0), _v(5, 0)]
    assert rj.precision_at_k(vs) == pytest.approx(0.4)  # 2 pertinents / 5
    assert rj.hit_rate_at_k(vs) == 1.0
    assert rj.hit_rate_at_k([_v(1, 0), _v(2, 0)]) == 0.0
    assert rj.precision_at_k([]) == 0.0


def test_mrr_first_relevant():
    assert rj.mrr_at_k([_v(1, 0), _v(2, 2), _v(3, 1)]) == pytest.approx(0.5)
    assert rj.mrr_at_k([_v(1, 1)]) == pytest.approx(1.0)
    assert rj.mrr_at_k([_v(1, 0), _v(2, 0)]) == 0.0


def test_ndcg_graded():
    """rel [2,0,1,0,0] : DCG = 3/log2(2) + 1/log2(4) ; IDCG = 3 + 1/log2(3)."""
    vs = [_v(1, 2), _v(2, 0), _v(3, 1), _v(4, 0), _v(5, 0)]
    dcg = 3 / math.log2(2) + 1 / math.log2(4)
    idcg = 3 / math.log2(2) + 1 / math.log2(3)
    assert rj.ndcg_at_k(vs) == pytest.approx(dcg / idcg)
    # Tous non pertinents → IDCG nul → 0.0 (convention, pas d'imputation)
    assert rj.ndcg_at_k([_v(1, 0), _v(2, 0)]) == 0.0


# =====================================================================
# 2. Service (runner injecté — aucun Ollama)
# =====================================================================


def test_service_metrics_from_verdicts(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    verdicts = [
        rj.ChunkVerdict(rank=1, chunk_id="c1", relevance=2, similarity=0.9),
        rj.ChunkVerdict(rank=2, chunk_id="c2", relevance=1, similarity=0.4),
    ]
    svc = rj.RetrievalJudgeService(
        runner=lambda q, c, i: (verdicts, ""), chunks_path=chunks
    )
    res = svc.evaluate("Q ?", ["c1", "c2"])
    assert res.error == ""
    assert res.n_chunks == 2
    assert res.precision_at_k == pytest.approx(1.0)
    assert res.hit_rate_at_k == 1.0
    assert res.mrr_at_k == pytest.approx(1.0)
    assert res.ndcg_at_k == pytest.approx(1.0)  # [2,1] déjà trié → 1.0
    assert res.similarity_mean == pytest.approx(0.65)
    assert res.similarity_max == pytest.approx(0.9)
    assert res.judge_model  # défaut 9b ou override env — jamais vide
    assert len(res.verdicts) == 2


def test_service_retry_once_then_honest_error(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    calls: list[int] = []

    def flaky(q, c, i):
        calls.append(1)
        return None, "juge : JSON invalide"

    svc = rj.RetrievalJudgeService(runner=flaky, chunks_path=chunks)
    res = svc.evaluate("Q ?", ["c1"])
    assert len(calls) == 2  # retry UNIQUE (protocole /evaluate-answer)
    assert res.precision_at_k is None  # jamais d'imputation
    assert res.mrr_at_k is None
    assert res.verdicts == []
    assert "JSON invalide" in res.error


def test_service_retry_recovers(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    verdicts = [rj.ChunkVerdict(rank=1, chunk_id="c1", relevance=1, similarity=0.5)]
    values: list[tuple] = [(None, "échec 1"), (verdicts, "")]

    def runner(q, c, i):
        return values.pop(0)

    svc = rj.RetrievalJudgeService(runner=runner, chunks_path=chunks)
    res = svc.evaluate("Q ?", ["c1"])
    assert res.precision_at_k == pytest.approx(1.0)
    assert "retry OK" in res.error


def test_service_no_sources(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    svc = rj.RetrievalJudgeService(runner=lambda q, c, i: ([], ""), chunks_path=chunks)
    res = svc.evaluate("Q ?", [])
    assert "aucune source" in res.error


def test_service_unknown_ids_ignored(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    verdicts = [rj.ChunkVerdict(rank=1, chunk_id="c1", relevance=2, similarity=0.8)]
    svc = rj.RetrievalJudgeService(
        runner=lambda q, c, i: (verdicts, ""), chunks_path=chunks
    )
    res = svc.evaluate("Q ?", ["c1", "inconnu"])
    assert res.n_chunks == 1
    assert "ids inconnus ignorés" in res.error
    assert res.precision_at_k == pytest.approx(1.0)


# =====================================================================
# 3. Runner réel (MockTransport — aucune GPU, release VRAM neutralisée)
# =====================================================================


def test_default_runner_pipeline(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(rj, "release_generation_models", lambda keep: [])
    embed = {"embeddings": [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]}
    verdicts_json = json.dumps(
        {
            "verdicts": [
                {"rank": 1, "relevance": 2, "reason": "contient la réponse"},
                {"rank": 2, "relevance": 0, "reason": "hors sujet"},
            ]
        }
    )
    chat = {"message": {"role": "assistant", "content": verdicts_json}}
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            seen["embed"] = json.loads(request.content)
            return httpx.Response(200, json=embed)
        if request.url.path == "/api/chat":
            seen["chat"] = json.loads(request.content)
            return httpx.Response(200, json=chat)
        raise AssertionError(f"chemin inattendu : {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    verdicts, error = rj.default_runner(
        "Q ?", ["texte un", "texte deux"], ["c1", "c2"], client=client
    )
    assert error == ""
    assert verdicts is not None
    assert [v.relevance for v in verdicts] == [2, 0]
    assert verdicts[0].similarity == pytest.approx(1.0)
    assert verdicts[1].similarity == pytest.approx(0.0)
    assert verdicts[0].chunk_id == "c1"
    # Discipline du juge : JSON contraint par grammaire + pas de thinking + temp 0
    assert seen["chat"]["format"] == "json"
    assert seen["chat"]["think"] is False
    assert seen["chat"]["options"]["temperature"] == 0
    assert len(seen["embed"]["input"]) == 3  # question + 2 chunks (batch)


def test_default_runner_bad_json(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(rj, "release_generation_models", lambda keep: [])

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/embed":
            return httpx.Response(200, json={"embeddings": [[1.0], [1.0], [0.0]]})
        return httpx.Response(200, json={"message": {"content": "pas du JSON {"}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    verdicts, error = rj.default_runner("Q ?", ["a", "b"], ["c1", "c2"], client=client)
    assert verdicts is None
    assert "JSON invalide" in error


# =====================================================================
# 4. Endpoint /evaluate-retrieval (service injecté)
# =====================================================================


def test_endpoint(tmp_path: Path):
    chunks = _chunks(tmp_path / "chunks.jsonl")
    verdicts = [
        rj.ChunkVerdict(
            rank=1, chunk_id="c1", relevance=2, reason="ok", similarity=0.9
        ),
    ]
    main.app.state.retrieval_judge_service = rj.RetrievalJudgeService(
        runner=lambda q, c, i: (verdicts, ""), chunks_path=chunks
    )
    try:
        with TestClient(main.app) as client:
            r = client.post(
                "/evaluate-retrieval",
                json={"question": "q", "source_chunk_ids": ["c1"]},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["n_chunks"] == 1
            assert body["precision_at_k"] == 1.0
            assert body["verdicts"][0]["relevance"] == 2
            assert body["verdicts"][0]["chunk_id"] == "c1"
            assert body["error"] == ""
    finally:
        main.app.state.retrieval_judge_service = None
