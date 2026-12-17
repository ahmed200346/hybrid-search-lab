"""Tests unitaires de l'indexation dense — .

Transport HTTP mocké (httpx.MockTransport) : aucun Ollama/Qdrant requis.
Le smoke réel des services est la vérification d'exécution du CLI (3.1).
"""

import json
import sys
import uuid
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import dense  # noqa: E402
from chunk_schema import Chunk  # noqa: E402
from dense import DenseConfig, build_point, point_id_for_chunk  # noqa: E402


def make_chunk(**overrides) -> Chunk:
    text = overrides.get("text", "Le seuil de liquidité est fixé à cent pour cent.")
    data = {
        "chunk_id": "bct_2023_07_p003_c000",
        "doc_id": "bct_2023_07",
        "page": 3,
        "chunk_index": 0,
        "text": text,
        "token_count": len(text.split()),
        "char_start": 0,
        "char_end": len(text),
        "article_num": "4",
        "title": "Circulaire de lutte contre la fraude",
        "type": "circulaire",
        "numero": "2023-07",
        "circulaire_num": "2023-07",
        "date_publication": "2023-06-15",
        "theme": "conformite_labft",
        "langue": "fr",
        "file": "Cir_2023_07_fr.pdf",
    }
    data.update(overrides)
    return Chunk.model_validate(data)


def test_point_id_deterministic():
    pid1 = point_id_for_chunk("bct_2023_07_p003_c000")
    pid2 = point_id_for_chunk("bct_2023_07_p003_c000")
    assert pid1 == pid2
    assert uuid.UUID(pid1).version == 5
    assert point_id_for_chunk("bct_2023_07_p003_c001") != pid1


def test_build_point_valid_and_payload_without_none():
    chunk = make_chunk(article_num=None)
    point = build_point(chunk, [0.1] * 1024)
    assert point["id"] == point_id_for_chunk(chunk.chunk_id)
    assert len(point["vector"]) == 1024
    assert point["payload"]["doc_id"] == "bct_2023_07"
    assert point["payload"]["circulaire_num"] == "2023-07"
    assert "article_num" not in point["payload"]  # None omis du payload Qdrant


def test_build_point_rejects_bad_vectors():
    chunk = make_chunk()
    with pytest.raises(ValueError, match="dimension"):
        build_point(chunk, [0.1] * 1023)
    with pytest.raises(ValueError, match="non fini"):
        build_point(chunk, [0.1] * 1023 + [float("nan")])


def test_cloud_model_rejected():
    with pytest.raises(ValueError, match="cloud refusé"):
        DenseConfig(model="bge-m3:cloud")


def test_embed_text_mock_transport():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embeddings"
        return httpx.Response(200, json={"embedding": [0.1, 0.2]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert dense.embed_text(client, "http://ollama.test", "bge-m3", "texte") == [
        0.1,
        0.2,
    ]


def test_upsert_points_mock_transport():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/collections/bct_chunks/points"
        seen["points"] = json.loads(request.content)["points"]
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    points = [build_point(make_chunk(), [0.0] * 1024)]
    assert dense.upsert_points(client, "http://qdrant.test", "bct_chunks", points) == 1
    assert len(seen["points"]) == 1
    assert seen["points"][0]["payload"]["chunk_id"] == "bct_2023_07_p003_c000"


def test_upsert_points_error_raises_without_leaking_text():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, text="bad request")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    points = [build_point(make_chunk(), [0.0] * 1024)]
    with pytest.raises(RuntimeError, match="HTTP 400"):
        dense.upsert_points(client, "http://qdrant.test", "bct_chunks", points)


def test_load_chunks_validates_schema_and_limit(tmp_path):
    path = tmp_path / "chunks.jsonl"
    good = make_chunk().model_dump(mode="json")
    path.write_text(json.dumps(good) + "\n" + json.dumps(good) + "\n", encoding="utf-8")
    chunks = dense.load_chunks(path, limit=1)
    assert len(chunks) == 1 and isinstance(chunks[0], Chunk)

    bad = {**good, "doc_id": "BCT-2023-07"}
    path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(Exception):
        dense.load_chunks(path)


def test_list_point_ids_pagination():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "offset" not in body:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [{"id": "a"}, {"id": "b"}],
                        "next_page_offset": "x",
                    }
                },
            )
        return httpx.Response(
            200, json={"result": {"points": [{"id": "c"}], "next_page_offset": None}}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert dense.list_point_ids(client, "http://qdrant.test", "bct_chunks") == [
        "a",
        "b",
        "c",
    ]


def test_delete_points_empty_and_mock():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"status": "ok"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert dense.delete_points(client, "http://qdrant.test", "bct_chunks", []) == 0
    assert calls == []  # aucun appel pour une liste vide
    assert dense.delete_points(client, "http://qdrant.test", "bct_chunks", ["x"]) == 1
    assert json.loads(calls[0].content) == {"points": ["x"]}
