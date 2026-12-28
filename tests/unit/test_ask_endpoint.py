"""Tests unitaires endpoint `/ask` —  + .

Retrieval et génération mockés (httpx.MockTransport) ; le log d'audit et la
rétention 30 jours sont testés sur un fichier tmp — aucune écriture réelle
dans logs/ pendant les tests.
"""

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))
sys.path.insert(0, str(_ROOT / "backend" / "ingestion"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
import sparse  # noqa: E402
from ask_service import AskConfig, AskService, purge_expired_lines  # noqa: E402
from chunk_schema import Chunk  # noqa: E402
from search_service import SearchConfig, SearchService  # noqa: E402

TEXT_C1 = "règles de contrôle interne blanchiment argent TEXTSECRET"
TEXT_C2 = "TUNIBOR contributions sous-jacentes horaire limite"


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


LOCAL_TAGS = {
    "models": [
        {"name": "qwen3.5:9b"},
        {"name": "qwen-16k:latest"},
        {"name": "bge-m3:latest"},
        {"name": "qllama/bge-reranker-v2-m3:q8_0"},
        {"name": "gpt-oss:120b-cloud"},
    ]
}


def _mock_client(qdrant_fail: bool = False) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json=LOCAL_TAGS)
        if path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [0.1] * 1024})
        if path == "/collections/bct_chunks/points/query":
            if qdrant_fail:
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [
                            {
                                "id": "u1",
                                "score": 0.7,
                                "payload": {
                                    "chunk_id": "c1",
                                    "doc_id": "bct_2024_01",
                                    "page": 1,
                                    "text": TEXT_C1,
                                    "article_num": "3",
                                    "circulaire_num": "2024-01",
                                },
                            }
                        ]
                    }
                },
            )
        if path == "/api/chat":
            body = json.loads(request.content)
            assert body["messages"][0]["role"] == "system"
            seen_models = getattr(main.app.state, "chat_models", [])
            seen_models.append(body["model"])
            main.app.state.chat_models = seen_models
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "Selon la circulaire n°2024-01 [S1] ...",
                    }
                },
            )
        raise AssertionError(f"chemin inattendu : {path}")

    return httpx.Client(transport=httpx.MockTransport(handler))


def _client(tmp_path: Path, qdrant_fail: bool = False) -> TestClient:
    search = SearchService(
        client=_mock_client(qdrant_fail), config=SearchConfig(bm25_index=Path("inert"))
    )
    search._sparse_index = MINI_INDEX
    config = AskConfig(log_path=tmp_path / "logs" / "rag_queries.jsonl")
    main.app.state.service = search
    main.app.state.ask_service = AskService(search_service=search, config=config)
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_state():
    main.app.state.service = None
    main.app.state.ask_service = None
    main.app.state.ingest_service = None
    main.app.state.chat_models = []
    yield
    main.app.state.service = None
    main.app.state.ask_service = None
    main.app.state.ingest_service = None


def test_ask_happy_path_with_sources_and_audit(tmp_path: Path):
    client = _client(tmp_path)
    resp = client.post(
        "/ask", json={"question": "règles blanchiment ?", "mode": "hybrid"}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["refused"] is False
    assert "[S1]" in body["answer"]
    assert body["sources"][0]["chunk_id"] == "c1"
    assert body["sources"][0]["circulaire_num"] == "2024-01"
    assert body["latency_ms"] == body["retrieval_ms"] + body["generation_ms"]
    assert body["model"] == "qwen3.5:9b"

    # Log d'audit : champs imposés, ids de chunks uniquement.
    log_lines = (
        (tmp_path / "logs" / "rag_queries.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(log_lines) == 1
    entry = json.loads(log_lines[0])
    for field in (
        "timestamp",
        "question",
        "mode",
        "retrieved_chunks",
        "answer",
        "latency_ms",
        "model",
    ):
        assert field in entry
    assert entry["retrieved_chunks"][0] == "c1"
    assert "TEXTSECRET" not in log_lines[0]  # §2 : aucun texte de chunk loggé


def test_ask_without_context_refuses_immediately(tmp_path: Path):
    # Requête sans aucun terme matché : sparse vide ; dense mocké renvoie c1 ->
    # on teste le refus via un service sparse sans hit ET dense vide.
    def empty_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=LOCAL_TAGS)
        if request.url.path == "/api/embeddings":
            return httpx.Response(200, json={"embedding": [0.1] * 1024})
        if request.url.path == "/collections/bct_chunks/points/query":
            return httpx.Response(200, json={"result": {"points": []}})
        raise AssertionError("aucun appel /api/chat attendu sans contexte")

    search = SearchService(
        client=httpx.Client(transport=httpx.MockTransport(empty_handler)),
        config=SearchConfig(bm25_index=Path("inert")),
    )
    search._sparse_index = sparse.build_index([_make_chunk("d0", DISTRACTORS[0])])
    config = AskConfig(log_path=tmp_path / "logs" / "rag_queries.jsonl")
    main.app.state.service = search
    main.app.state.ask_service = AskService(search_service=search, config=config)
    resp = TestClient(main.app).post(
        "/ask", json={"question": "zzzqqx.inexistant ?", "mode": "hybrid"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True
    assert body["sources"] == []
    assert "corps BCT" in body["answer"] or "BCT" in body["answer"]
    # Le refus est audité lui aussi
    entry = json.loads(
        (tmp_path / "logs" / "rag_queries.jsonl").read_text(encoding="utf-8")
    )
    assert entry["refused"] is True


def test_ask_validation_and_upstream_errors(tmp_path: Path):
    client = _client(tmp_path)
    assert (
        client.post("/ask", json={"question": "x", "mode": "magic"}).status_code == 422
    )
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    fail_client = _client(tmp_path, qdrant_fail=True)
    resp = fail_client.post("/ask", json={"question": "x", "mode": "dense"})
    assert resp.status_code == 502


def test_ask_optional_model_param_fallback_speed(tmp_path: Path):
    # second modèle : qwen-16k demandé -> transmis à Ollama, répondu, audité.
    client = _client(tmp_path)
    resp = client.post(
        "/ask",
        json={
            "question": "règles blanchiment ?",
            "mode": "hybrid",
            "model": "qwen-16k:latest",
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["model"] == "qwen-16k:latest"
    assert main.app.state.chat_models == ["qwen-16k:latest"]
    entry = json.loads(
        (tmp_path / "logs" / "rag_queries.jsonl").read_text(encoding="utf-8")
    )
    assert entry["model"] == "qwen-16k:latest"


def test_ask_models_refused_400(tmp_path: Path):
    client = _client(tmp_path)
    # cloud : refusé durement même s'il traîne dans Ollama
    resp = client.post(
        "/ask",
        json={"question": "règles blanchiment ?", "model": "gpt-oss:120b-cloud"},
    )
    assert resp.status_code == 400
    assert "cloud" in resp.json()["detail"]
    # local mais absent de /api/tags : refusé (portabilité = modèle installé)
    resp2 = client.post(
        "/ask", json={"question": "règles blanchiment ?", "model": "mistral:7b"}
    )
    assert resp2.status_code == 400
    assert "absent" in resp2.json()["detail"]
    # Tâche 9.1 : présent dans Ollama mais non générateur (embedding) :
    # 400 explicite « embedding/reranking » — plus de 502 au moment de générer.
    resp3 = client.post(
        "/ask", json={"question": "règles blanchiment ?", "model": "bge-m3:latest"}
    )
    assert resp3.status_code == 400
    assert "embedding/reranking" in resp3.json()["detail"]
    assert not getattr(main.app.state, "chat_models", [])  # aucun appel modèle
    assert not (tmp_path / "logs").exists()  # refusés avant toute écriture


def test_models_endpoint_lists_local_only(tmp_path: Path):
    client = _client(tmp_path)
    resp = client.get("/models")
    assert resp.status_code == 200
    body = resp.json()
    # Tâche 9.1 : embedding/reranker + cloud filtrés — modèles de génération seuls.
    assert body["models"] == ["qwen3.5:9b", "qwen-16k:latest"]
    assert body["default"] == "qwen3.5:9b"


def test_purge_expired_lines_retention_30d():
    now = datetime.now(timezone.utc)

    def line(days_ago: int) -> str:
        stamp = (now - timedelta(days=days_ago)).isoformat()
        return json.dumps({"timestamp": stamp, "question": "q"})

    lines = [line(1), line(29), line(31), "pas-du-json", ""]
    kept = purge_expired_lines(lines, now, 30)
    assert len(kept) == 3  # 1j, 29j conservés + ligne illisible conservée
    assert kept[0] == lines[0]
    assert "pas-du-json" in kept
    assert purge_expired_lines([], now, 30) == []


def test_ask_rejects_cloud_model(tmp_path: Path):
    search = SearchService(
        client=_mock_client(), config=SearchConfig(bm25_index=Path("inert"))
    )
    search._sparse_index = MINI_INDEX
    config = AskConfig(
        model="gpt-oss:120b-cloud", log_path=tmp_path / "logs" / "rag_queries.jsonl"
    )
    service = AskService(search_service=search, config=config)
    with pytest.raises(ValueError):
        service.ask("question ?")
