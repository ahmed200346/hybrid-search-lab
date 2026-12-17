"""Tests CORS restreint au frontend local."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT / "backend" / "retrieval",
    _ROOT / "backend" / "ingestion",
    _ROOT / "backend" / "generation",
    _ROOT / "backend" / "evaluation",
    _ROOT / "backend" / "api",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402


def test_cors_allows_vite_dev_origin():
    client = TestClient(main.app)
    resp = client.get("/health", headers={"Origin": "http://localhost:5173"})
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_rejects_foreign_origin_silently():
    client = TestClient(main.app)
    resp = client.get("/health", headers={"Origin": "https://evil.example"})
    assert resp.status_code == 200
    assert "access-control-allow-origin" not in resp.headers
