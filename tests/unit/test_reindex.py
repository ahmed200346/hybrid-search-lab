"""Tests unitaires de la réindexation — .

Synchronisation des points obsolètes sur transport mocké : aucun service requis.
"""

import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import dense  # noqa: E402
import reindex  # noqa: E402


def test_sync_deletes_only_stale_points():
    expected = dense.point_id_for_chunk("bct_2023_07_p003_c000")
    stale = dense.point_id_for_chunk("ancien_chunk_supprime")
    deleted_body = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/scroll"):
            return httpx.Response(
                200,
                json={
                    "result": {
                        "points": [{"id": expected}, {"id": stale}],
                        "next_page_offset": None,
                    }
                },
            )
        if request.url.path.endswith("/points/delete"):
            deleted_body.update(json.loads(request.content))
            return httpx.Response(200, json={"status": "ok"})
        raise AssertionError(f"endpoint inattendu : {request.url.path}")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    deleted = reindex.sync_stale_points(
        client, "http://qdrant.test", "bct_chunks", {expected}
    )
    assert deleted == 1
    assert deleted_body == {"points": [stale]}


def test_sync_noop_when_already_in_sync():
    expected = dense.point_id_for_chunk("bct_2023_07_p003_c000")
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "result": {
                    "points": [{"id": expected}],
                    "next_page_offset": None,
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert (
        reindex.sync_stale_points(
            client, "http://qdrant.test", "bct_chunks", {expected}
        )
        == 0
    )
    assert calls == ["/collections/bct_chunks/points/scroll"]  # aucun delete appelé
