"""Tests unitaires du CLI de test requête.

Recherche dense mockée (httpx.MockTransport) + vues/formatage purs :
aucun Ollama/Qdrant requis en unitaire.
"""

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import dense  # noqa: E402
import query_cli  # noqa: E402


def test_search_points_mock_transport_parses_query_response():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/collections/bct_chunks/points/query"
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "result": {
                    "points": [
                        {
                            "id": "11111111-1111-5111-8111-111111111111",
                            "score": 0.7422,
                            "payload": {
                                "chunk_id": "bct_2018_09_p007_c000",
                                "text": "x",
                            },
                        }
                    ]
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    points = dense.search_points(
        client, "http://qdrant.test", "bct_chunks", [0.1] * 1024, top_k=5
    )
    assert len(points) == 1
    assert points[0]["score"] == 0.7422
    assert seen["body"]["limit"] == 5
    assert len(seen["body"]["query"]) == 1024


def test_search_points_topk_zero_no_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("aucun appel attendu pour top_k=0")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert (
        dense.search_points(client, "http://qdrant.test", "bct_chunks", [0.0], top_k=0)
        == []
    )


def test_dense_hits_to_views_and_format():
    long_text = "mot " * 200
    points = [
        {
            "id": "abc",
            "score": 0.75,
            "payload": {
                "chunk_id": "bct_2018_09_p007_c000",
                "doc_id": "bct_2018_09",
                "page": 7,
                "article_num": "3",
                "text": long_text,
            },
        }
    ]
    views = query_cli.dense_hits_to_views(points)
    assert len(views) == 1
    assert views[0].doc_id == "bct_2018_09"
    assert views[0].article_num == "3"
    assert views[0].snippet.endswith("…")
    assert len(views[0].snippet) == query_cli.SNIPPET_CHARS + 1

    rendered = query_cli.format_hits("DENSE (test)", views)
    assert "1. [bct_2018_09 p7 art. 3] score=0.7500" in rendered
    assert "DENSE (test)" in rendered
    assert "(aucun résultat)" in query_cli.format_hits("VIDE", [])
