"""Tests unitaires du client de reranking — HybridSearch Lab.

llama-server mocké via httpx.MockTransport : aucun serveur live requis.
Le reranker est un cross-encoder (bge-reranker-v2-m3 Q8_0) appelé en
deuxième stade après la fusion RRF. llama-server renvoie des logits bruts ;
le client les normalise via sigmoid en [0,1].
"""

import json
import math
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))

import reranker  # noqa: E402


def _sigmoid(x: float) -> float:
    """Référence indépendante pour vérifier la normalisation."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


def _Hit(chunk_id: str, text: str, score: float = 0.0) -> reranker.RerankedHit:
    return reranker.RerankedHit(
        chunk_id=chunk_id,
        doc_id="bct_2024_01",
        page=1,
        text=text,
        score=score,
        rerank_score=0.0,
        article_num=None,
        circulaire_num=None,
        ranks=None,
    )


def test_sigmoid_normalization():
    """La fonction sigmoid mappe les logits en [0,1] monotone."""
    # Logits typiques d'un cross-encoder BERT (llama-server)
    assert _sigmoid(6.46) == pytest.approx(reranker._sigmoid(6.46))
    assert _sigmoid(-1.04) == pytest.approx(reranker._sigmoid(-1.04))
    # Monotonie : logit plus grand -> score plus grand
    assert _sigmoid(5.0) > _sigmoid(0.0) > _sigmoid(-5.0)
    # Bornes : toujours dans (0,1) pour des valeurs raisonnables
    # logits > 20 saturent à ~1.0 en float64
    assert 0.0 < _sigmoid(-20.0) < 0.01
    assert 0.999 < _sigmoid(20.0) < 1.0
    # sigmoid(0) = 0.5
    assert _sigmoid(0.0) == pytest.approx(0.5)


def test_rerank_reorders_by_cross_encoder_score():
    """Le reranker réordonne par logit décroissant ET normalise en [0,1]."""
    seen: dict[str, Any] = {}

    # Logits réalistes (comme llama-server : négatifs, > 1)
    logits = {"c3": 6.46, "c1": 0.47, "c2": -1.04}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "/models/bge-reranker-v2-m3-Q8_0.gguf",
                "results": [
                    {"index": 2, "relevance_score": 6.46},
                    {"index": 0, "relevance_score": 0.47},
                    {"index": 1, "relevance_score": -1.04},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = reranker.RerankerService(
        reranker.RerankConfig(url="http://mock:8081", top_n=3)
    )
    service._client = client
    hits = [
        _Hit("c1", "document peu pertinent", score=0.80),
        _Hit("c2", "document hors sujet", score=0.70),
        _Hit("c3", "document très pertinent", score=0.50),
    ]
    reranked = service.rerank("question LAB-FT", hits, top_n=3)
    # Ordre par logit décroissant : c3 (6.46), c1 (0.47), c2 (-1.04)
    assert [h.chunk_id for h in reranked] == ["c3", "c1", "c2"]
    # Scores normalisés via sigmoid dans [0,1]
    expected = [_sigmoid(6.46), _sigmoid(0.47), _sigmoid(-1.04)]
    assert [h.rerank_score for h in reranked] == pytest.approx(expected)
    assert all(0.0 < h.rerank_score < 1.0 for h in reranked)
    # Le score RRF original est conservé pour l'observabilité
    assert reranked[0].score == 0.50
    assert reranked[0].chunk_id == "c3"
    body = seen["body"]
    assert body["query"] == "question LAB-FT"
    assert body["top_n"] == 3
    assert len(body["documents"]) == 3


def test_rerank_truncates_to_top_n():
    """La réponse est tronquée à top_n."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 0, "relevance_score": 3.0},
                    {"index": 1, "relevance_score": 1.0},
                ],
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = reranker.RerankerService(
        reranker.RerankConfig(url="http://mock:8081", top_n=2)
    )
    service._client = client
    hits = [_Hit("c1", "doc 1", score=0.5), _Hit("c2", "doc 2", score=0.4)]
    reranked = service.rerank("q", hits, top_n=1)
    assert len(reranked) == 1
    assert reranked[0].chunk_id == "c1"


def test_rerank_empty_list():
    """Liste vide -> liste vide, aucun appel HTTP."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("aucun appel HTTP attendu pour liste vide")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = reranker.RerankerService(reranker.RerankConfig(url="http://mock:8081"))
    service._client = client
    assert service.rerank("q", [], top_n=5) == []


def test_reranker_down_raises_explicit_error():
    """Le reranker indisponible (500/timeout) renvoie une erreur explicite,
    JAMAIS de fallback silencieux (convention dense.py / local_llm.py)."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    service = reranker.RerankerService(reranker.RerankConfig(url="http://mock:8081"))
    service._client = client
    hits = [_Hit("c1", "doc 1", score=0.5)]
    with pytest.raises(RuntimeError, match="reranker en échec"):
        service.rerank("q", hits)
