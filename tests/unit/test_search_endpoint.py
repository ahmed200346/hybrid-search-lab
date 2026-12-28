"""Tests unitaires endpoint `/search` — §4.

Ollama et Qdrant mockés via httpx.MockTransport ; le mode sparse utilise un
vrai mini-index BM25 en mémoire (chunks synthétiques valides au schéma 2.3).
Aucun service réel requis.
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))
sys.path.insert(0, str(_ROOT / "backend" / "ingestion"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
import sparse  # noqa: E402
from chunk_schema import Chunk  # noqa: E402
from search_service import MODES, SearchConfig, SearchService  # noqa: E402


def _make_chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id="bct_2024_01",
        page=1,
        chunk_index=0,
        text=text,
        token_count=len(text.split()),
        char_start=0,
        char_end=len(text),
        type="circulaire",
        circulaire_num="2024-01",
        numero="2024-01",
        file="bct_2024_01.pdf",
    )


TEXT_C1 = "règles de contrôle interne blanchiment argent"
TEXT_C2 = "TUNIBOR contributions sous-jacentes horaire limite"
# 4 chunks distractor : sans eux, l'IDF BM25 dégénère sur un corpus de 2 docs
# (terme dans 1 doc/2 -> idf = log(1) = 0 -> score nul pour tout).
DISTRACTORS = [
    "gouvernance des risques comités spécialisés",
    "microfinance établissements de crédit agrément",
    "paiement mobile services de paiement",
    "fraude conformité reporting prudentiel",
]
CHUNKS = [_make_chunk("c1", TEXT_C1), _make_chunk("c2", TEXT_C2)] + [
    _make_chunk(f"d{i}", text) for i, text in enumerate(DISTRACTORS)
]
MINI_INDEX = sparse.build_index(CHUNKS)


def _point(chunk_id: str, text: str, score: float) -> dict[str, Any]:
    return {
        "id": "uuid-" + chunk_id,
        "score": score,
        "payload": {
            "chunk_id": chunk_id,
            "doc_id": "bct_2024_01",
            "page": 1,
            "text": text,
            "article_num": None,
            "circulaire_num": "2024-01",
        },
    }


def _mock_client(fail_query: bool = False) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        host = request.url.host
        # Reranker sur 8081 : réponse vide OK pour le healthcheck
        if port == 8081 and host in ("127.0.0.1", "localhost"):
            if request.url.path == "/v1/rerank":
                return httpx.Response(200, json={"results": []})
            raise AssertionError(f"chemin reranker inattendu : {request.url.path}")
        # Ollama ou Qdrant
        if port in (11434, 6333):
            path = request.url.path
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3, 0.4]})
            if path == "/collections/bct_chunks":
                return httpx.Response(200, json={"result": {"points_count": 2}})
            if path == "/collections/bct_chunks/points/query":
                limit = json.loads(request.content)["limit"]
                assert 1 <= limit <= 50
                main.app.state.query_limits = getattr(
                    main.app.state, "query_limits", []
                )
                main.app.state.query_limits.append(limit)
                if fail_query:
                    return httpx.Response(500, json={"error": "boom"})
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                _point("c2", TEXT_C2, 0.70),
                                _point("c1", TEXT_C1, 0.60),
                            ]
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")
        raise AssertionError(f"hôte/port inattendu : {host}:{port}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def _mock_client_with_reranker(
    rerank_results: list[dict] | None = None,
) -> httpx.Client:
    """Mock unifié : Ollama/Qdrant sur 11434/6333, reranker sur 8081."""
    if rerank_results is None:
        # llama-server renvoie des LOGITS BRUTS — reranker.py les normalise
        # via sigmoid en [0,1]. Le mock simule donc les logits correspondant
        # aux scores finaux 0.95 / 0.30 (logit(p) = ln(p / (1-p))).
        rerank_results = [
            {"index": 0, "relevance_score": math.log(0.95 / 0.05)},
            {"index": 1, "relevance_score": math.log(0.30 / 0.70)},
        ]

    def handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        host = request.url.host
        # Ollama ou Qdrant
        if port in (11434, 6333):
            path = request.url.path
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3, 0.4]})
            if path == "/collections/bct_chunks":
                return httpx.Response(200, json={"result": {"points_count": 2}})
            if path == "/collections/bct_chunks/points/query":
                limit = json.loads(request.content)["limit"]
                assert 1 <= limit <= 50
                main.app.state.query_limits = getattr(
                    main.app.state, "query_limits", []
                )
                main.app.state.query_limits.append(limit)
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                _point("c2", TEXT_C2, 0.70),
                                _point("c1", TEXT_C1, 0.60),
                            ]
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")
        # Reranker sur 8081
        if port == 8081 and host in ("127.0.0.1", "localhost"):
            if request.url.path == "/v1/rerank":
                return httpx.Response(200, json={"results": rerank_results})
            raise AssertionError(f"chemin reranker inattendu : {request.url.path}")
        raise AssertionError(f"hôte/port inattendu : {host}:{port}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def _client(fail_query: bool = False) -> TestClient:
    service = SearchService(
        client=_mock_client(fail_query=fail_query),
        config=SearchConfig(bm25_index=Path("inert.json")),
    )
    service._sparse_index = MINI_INDEX  # court-circuite le chargement JSON
    main.app.state.service = service
    return TestClient(main.app)


def _client_with_reranker(
    rerank_results: list[dict] | None = None,
) -> TestClient:
    service = SearchService(
        client=_mock_client_with_reranker(rerank_results),
        config=SearchConfig(
            bm25_index=Path("inert.json"),
            reranker_url="http://127.0.0.1:8081",
        ),
    )
    service._sparse_index = MINI_INDEX
    main.app.state.service = service
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_state():
    main.app.state.service = None
    main.app.state.query_limits = []
    yield
    main.app.state.service = None
    main.app.state.query_limits = []


def test_health_reports_modes_and_points():
    resp = _client().get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["modes"] == list(MODES)
    assert body["qdrant_points"] == 2


def test_search_dense_mode_returns_qdrant_order():
    resp = _client().post("/search", json={"query": "blanchiment", "mode": "dense"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "dense"
    assert [r["chunk_id"] for r in body["results"]] == ["c2", "c1"]
    assert body["results"][0]["score"] == pytest.approx(0.70)
    assert body["results"][0]["ranks"] is None
    assert body["results"][0]["text"] == TEXT_C2


def test_search_sparse_mode_uses_bm25():
    resp = _client().post(
        "/search", json={"query": "TUNIBOR horaire", "mode": "sparse"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert [r["chunk_id"] for r in body["results"]] == ["c2"]
    assert body["results"][0]["score"] > 0


def test_search_hybrid_mode_fuses_and_reports_ranks():
    # Dense : [c2, c1] ; sparse : [c1] -> la fusion place c1 (rang 1,1->(2,1)) devant c2.
    resp = _client().post("/search", json={"query": "blanchiment", "mode": "hybrid"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["mode"] == "hybrid"
    assert body["results"][0]["chunk_id"] == "c1"
    assert body["results"][0]["ranks"] == {"dense": 2, "sparse": 1}
    assert body["results"][1]["chunk_id"] == "c2"
    assert body["results"][1]["ranks"] == {"dense": 1}
    assert body["results"][0]["score"] > body["results"][1]["score"]

    # contrat propre : la réponse hybrid est tronquée à top_k (<= 1 ici)
    resp_k1 = _client().post(
        "/search", json={"query": "blanchiment", "mode": "hybrid", "top_k": 1}
    )
    assert len(resp_k1.json()["results"]) == 1


def test_hybrid_uses_deeper_candidate_pool():
    """Correctif pool profond : l'hybride interroge chaque source avec un pool
    profond (max(10, 4×top_k)) et non top_k — la troncature finale reste top_k."""
    client = _client()
    main.app.state.query_limits = []
    client.post("/search", json={"query": "blanchiment", "mode": "hybrid", "top_k": 3})
    assert main.app.state.query_limits == [12]  # 4 × 3 = 12 > minimum 10

    main.app.state.query_limits = []
    client.post("/search", json={"query": "blanchiment", "mode": "hybrid", "top_k": 1})
    assert main.app.state.query_limits == [10]  # plancher du pool

    main.app.state.query_limits = []
    client.post("/search", json={"query": "blanchiment", "mode": "dense", "top_k": 3})
    assert main.app.state.query_limits == [3]  # dense/sparse : top_k direct


def test_search_service_errors_are_mapped():
    client = _client()
    # mode invalide et top_k hors bornes -> validation FastAPI 422
    assert (
        client.post("/search", json={"query": "x", "mode": "magic"}).status_code == 422
    )
    assert client.post("/search", json={"query": "x", "top_k": 0}).status_code == 422
    # query blanche (passe min_length) -> ValueError service -> 400
    assert client.post("/search", json={"query": "   "}).status_code == 400


def test_search_upstream_failure_maps_to_502():
    client = _client(fail_query=True)
    resp = client.post("/search", json={"query": "blanchiment", "mode": "dense"})
    assert resp.status_code == 502
    assert "retrieval" in resp.json()["detail"]


def test_service_rejects_invalid_inputs_directly():
    service = SearchService(
        client=_mock_client(), config=SearchConfig(bm25_index=Path("inert.json"))
    )
    service._sparse_index = MINI_INDEX
    with pytest.raises(ValueError):
        service.search("x", mode="magic")
    with pytest.raises(ValueError):
        service.search("", mode="hybrid")
    with pytest.raises(ValueError):
        service.search("x", mode="hybrid", top_k=0)


def test_search_hybrid_rerank_reorders_by_cross_encoder():
    """hybrid_rerank fusionne RRF puis réordonne par score cross-encoder."""
    resp = _client_with_reranker().post(
        "/search", json={"query": "blanchiment", "mode": "hybrid_rerank", "top_k": 5}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["mode"] == "hybrid_rerank"
    # Logits bruts → sigmoid [0,1] : c1 (0.95) devant c2 (0.30)
    assert body["results"][0]["chunk_id"] == "c1"
    assert body["results"][0]["rerank_score"] == pytest.approx(0.95)
    assert body["results"][1]["chunk_id"] == "c2"
    assert body["results"][1]["rerank_score"] == pytest.approx(0.30)
    # Le score RRF original est conservé dans le champ score... non : dans hybrid_rerank,
    # le champ score est remplacé par rerank_score. Vérifier que rerank_score est présent.
    assert "rerank_score" in body["results"][0]


def test_search_hybrid_rerank_down_maps_to_502():
    """Reranker indisponible → 502 explicite, pas de fallback silencieux."""

    def reranker_down(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "reranker down"})

    def unified_handler(request: httpx.Request) -> httpx.Response:
        port = request.url.port
        host = request.url.host
        if port in (11434, 6333):
            path = request.url.path
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1, 0.2, 0.3, 0.4]})
            if path == "/collections/bct_chunks":
                return httpx.Response(200, json={"result": {"points_count": 2}})
            if path == "/collections/bct_chunks/points/query":
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                _point("c2", TEXT_C2, 0.70),
                                _point("c1", TEXT_C1, 0.60),
                            ]
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")
        if port == 8081 and host in ("127.0.0.1", "localhost"):
            return reranker_down(request)
        raise AssertionError(f"hôte/port inattendu : {host}:{port}")

    service = SearchService(
        client=httpx.Client(transport=httpx.MockTransport(unified_handler)),
        config=SearchConfig(
            bm25_index=Path("inert.json"),
            reranker_url="http://127.0.0.1:8081",
        ),
    )
    service._sparse_index = MINI_INDEX
    main.app.state.service = service
    resp = TestClient(main.app).post(
        "/search", json={"query": "blanchiment", "mode": "hybrid_rerank"}
    )
    assert resp.status_code == 502
    assert "échec" in resp.json()["detail"].lower()
