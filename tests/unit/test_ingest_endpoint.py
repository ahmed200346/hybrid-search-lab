"""Tests unitaires endpoint `/ingest` — §4.

Pipeline réel (PyMuPDF parse un vrai mini-PDF natif, chunker + schéma 2.3
réels) ; seuls Ollama et Qdrant sont mockés (httpx.MockTransport) et les
chemins sont redirigés vers tmp_path — le corpus réel n'est jamais touché.
"""

import json
import sys
from pathlib import Path

import fitz  # PyMuPDF
import httpx
import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))
sys.path.insert(0, str(_ROOT / "backend" / "ingestion"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
from ingest_service import IngestConfig, IngestService  # noqa: E402

WORDS = (
    "la circulaire fixe les obligations prudentielles des banques "
    "autorisées par la banque centrale en matiere de gouvernance "
    "des risques et de controle interne pour les etablissements "
    "financiers soumis aux dispositions applicables "
)


def _make_pdf(pages_text: list[str]) -> bytes:
    """Mini-PDF natif : une page par entrée, texte en lignes de ~80 signes."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        y = 72
        for line in [text[i : i + 80] for i in range(0, len(text), 80)]:
            page.insert_text((56, y), line, fontsize=10)
            y += 14
    data = doc.tobytes()
    doc.close()
    return data


def _mock_client() -> httpx.Client:
    calls: dict[str, int] = {"embeddings": 0, "upserts": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "bge-m3:latest"}]})
        if path == "/api/embeddings":
            calls["embeddings"] += 1
            # 1024 dims : invariante vérifiée par dense.build_point
            return httpx.Response(200, json={"embedding": [0.1] * 1024})
        if path == "/collections/bct_chunks" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "result": {
                        "config": {
                            "params": {"vectors": {"size": 1024, "distance": "Cosine"}}
                        },
                        "points_count": 212,
                    }
                },
            )
        if path == "/collections/bct_chunks/points" and request.method == "PUT":
            calls["upserts"] += 1
            return httpx.Response(
                200, json={"result": {"operation_id": 1, "status": "completed"}}
            )
        raise AssertionError(f"chemin inattendu : {request.method} {path}")

    main.app.state.mock_calls = calls  # type: ignore[attr-defined]
    return httpx.Client(transport=httpx.MockTransport(handler))


def _client(tmp_path: Path) -> TestClient:
    config = IngestConfig(
        uploads_dir=tmp_path / "uploads",
        chunks_path=tmp_path / "chunks.jsonl",
        bm25_index=tmp_path / "bm25_index.json",
    )
    service = IngestService(client=_mock_client(), config=config)
    main.app.state.ingest_service = service
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_state():
    main.app.state.service = None
    main.app.state.ingest_service = None
    yield
    main.app.state.service = None
    main.app.state.ingest_service = None


def _upload(client: TestClient, filename: str, pdf: bytes):
    return client.post("/ingest", files={"file": (filename, pdf, "application/pdf")})


def test_ingest_happy_path_indexes_doc(tmp_path: Path):
    client = _client(tmp_path)
    pdf = _make_pdf([(WORDS + " ") * 2, (WORDS + " gouvernance ") * 2])
    resp = _upload(client, "bct_test_doc.pdf", pdf)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["doc_id"] == "bct_test_doc"
    assert body["pages"] == 2
    assert body["chunks"] >= 1
    assert body["dense_upserted"] == body["chunks"]
    assert len(body["sha256"]) == 64

    # Artefacts : chunks.jsonl enrichi, sidecar traçabilité, index BM25 écrit
    lines = [
        json.loads(line)
        for line in (tmp_path / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert lines and all(row["doc_id"] == "bct_test_doc" for row in lines)
    assert len(lines) == body["chunks"]
    sidecar = json.loads(
        (tmp_path / "uploads" / "bct_test_doc.json").read_text(encoding="utf-8")
    )
    assert sidecar["sha256"] == body["sha256"]
    assert sidecar["source"] == "upload_api"
    assert (tmp_path / "uploads" / "bct_test_doc.pdf").exists()
    assert (tmp_path / "bm25_index.json").exists()
    # Un seul embedding par chunk (pas d'appel redondant)
    calls = main.app.state.mock_calls  # type: ignore[attr-defined]
    assert calls["embeddings"] == body["chunks"]


def test_ingest_rejects_duplicate_doc_id(tmp_path: Path):
    client = _client(tmp_path)
    pdf = _make_pdf([(WORDS + " ") * 2])
    assert _upload(client, "bct_test_doc.pdf", pdf).status_code == 200
    second = _upload(client, "bct_test_doc.pdf", pdf)
    assert second.status_code == 409
    assert "déjà indexé" in second.json()["detail"]


def test_ingest_blocks_pii(tmp_path: Path):
    client = _client(tmp_path)
    pdf = _make_pdf([(WORDS + " contact supervision@example.com ") * 2])
    resp = _upload(client, "bct_pii_doc.pdf", pdf)
    assert resp.status_code == 400
    assert "PII" in resp.json()["detail"]
    # Aucun artefact de corpus écrit, PDF archivé uniquement non plus
    assert not (tmp_path / "chunks.jsonl").exists()
    assert not (tmp_path / "uploads" / "bct_pii_doc.json").exists()
    assert not (tmp_path / "uploads" / "bct_pii_doc.pdf").exists()


def test_ingest_rejects_scan_like_pdf(tmp_path: Path):
    client = _client(tmp_path)
    resp = _upload(client, "bct_scan_doc.pdf", _make_pdf(["x y z"]))
    assert resp.status_code == 400
    assert "scan" in resp.json()["detail"]


def test_ingest_rejects_bad_inputs(tmp_path: Path):
    client = _client(tmp_path)
    # nom sans aucun caractère alphanumérique -> doc_id impossible
    assert _upload(client, "###.pdf", _make_pdf([WORDS])).status_code == 400
    assert _upload(client, "bct_x.pdf", b"not a pdf").status_code == 400
    assert _upload(client, "bct_x.pdf", b"").status_code == 400


def test_ingest_sanitizes_friendly_filename(tmp_path: Path):
    # « Bad Name!.pdf » est assaini en doc_id valide (comportement voulu)
    client = _client(tmp_path)
    resp = _upload(client, "Bad Name!.pdf", _make_pdf([(WORDS + " ") * 2]))
    assert resp.status_code == 200
    assert resp.json()["doc_id"] == "bad_name"


def test_ingest_service_derive_doc_id():
    from ingest_service import IngestRejection, derive_doc_id

    assert derive_doc_id("Circulaire 2024-01 (fr).PDF") == "circulaire_2024_01_fr"
    # la traversée de chemin est neutralisée : Path.stem ne garde que "passwd"
    assert derive_doc_id("../../../etc/passwd.pdf") == "passwd"
    with pytest.raises(IngestRejection):
        derive_doc_id("_.pdf")
    with pytest.raises(IngestRejection):
        derive_doc_id("")
