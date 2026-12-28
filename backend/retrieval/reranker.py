"""Client de reranking local — HybridSearch Lab.

Appelle le serveur `llama-server` en mode `--reranking` (port 8081) via
REST httpx, même philosophie que `dense.py` : config injectable, erreurs
amont → 502 explicites, **jamais de fallback silencieux**.

Le reranker est un cross-encoder (bge-reranker-v2-m3 Q8_0) qui prend une
paire (question, document) et retourne un score de pertinence [0, 1]. Il
s'utilise en **deuxième stade** : après la fusion RRF dense+sparse, on
rerank les candidats les plus prometteurs pour corriger le goulot
inter-pages (bon document, mauvaise page — 10/10 near-miss mesurés).

Usage:
    from reranker import RerankerService
    service = RerankerService()
    hits = service.rerank("question", hits, top_n=5)
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "backend" / "retrieval",):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


DEFAULT_RERANKER_URL = "http://127.0.0.1:8081"
DEFAULT_TOP_N = 10


def _sigmoid(x: float) -> float:
    """Normalise un logit brut en probabilité [0,1] (cross-encoder BERT).

    llama-server renvoie des logits bruts (peuvent être négatifs ou > 1) ;
    la sigmoid les mappe dans [0,1] pour une affichage et un seuillage
    cohérents (convention Jina/Cohere/rerankd).
    """
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


@dataclass(frozen=True)
class RerankedHit:
    """Un hit après reranking : score cross-encoder + métadonnées conservées."""

    chunk_id: str
    doc_id: str
    page: int
    text: str
    score: float  # score RRF original (avant reranking)
    rerank_score: float  # score cross-encoder [0, 1] (après reranking)
    article_num: str | None = None
    circulaire_num: str | None = None
    ranks: dict[str, int] | None = None  # rangs par source (dense/sparse)


@dataclass(frozen=True)
class RerankConfig:
    url: str = DEFAULT_RERANKER_URL
    top_n: int = DEFAULT_TOP_N
    timeout: float = 60.0


class RerankerService:
    """Client REST vers llama-server --reranking.

    `client` injectable (httpx.Client avec MockTransport en test) — aucun
    serveur live requis en unitaire.
    """

    def __init__(
        self,
        config: RerankConfig | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.config = config or RerankConfig()
        self._client = client
        self._owns_client = client is None

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.config.timeout)
        return self._client

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def rerank(
        self,
        query: str,
        hits: list[RerankedHit],
        top_n: int | None = None,
    ) -> list[RerankedHit]:
        """Rerank une liste de hits par pertinence cross-encoder (question, chunk).

        Retourne la liste triée par `rerank_score` décroissant, tronquée à
        `top_n` (défaut config). Les champs `score` (RRF) et `ranks` sont
        conservés pour l'observabilité.
        """
        if not hits:
            return []
        n = top_n if top_n is not None else self.config.top_n
        documents = [h.text for h in hits]
        try:
            resp = self.client.post(
                f"{self.config.url}/v1/rerank",
                json={
                    "query": query,
                    "documents": documents,
                    "top_n": min(n, len(documents)),
                },
            )
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise RuntimeError(f"reranker en échec : {type(exc).__name__}") from exc
        payload = resp.json()
        results = payload.get("results", [])
        # Map index -> hit, trié par relevance_score décroissant
        scored: list[tuple[int, float]] = [
            (int(r["index"]), float(r["relevance_score"])) for r in results
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        ordered: list[RerankedHit] = []
        for idx, logit in scored:
            if idx < 0 or idx >= len(hits):
                continue
            h = hits[idx]
            ordered.append(
                RerankedHit(
                    chunk_id=h.chunk_id,
                    doc_id=h.doc_id,
                    page=h.page,
                    text=h.text,
                    score=h.score,
                    rerank_score=_sigmoid(logit),
                    article_num=h.article_num,
                    circulaire_num=h.circulaire_num,
                    ranks=h.ranks,
                )
            )
        return ordered[:n]
