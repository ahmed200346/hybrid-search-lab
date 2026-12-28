"""Service de recherche unifié — HybridSearch Lab.

Orchestration bout-en-bout d'une requête sur les deux index :

- **dense**  : embedding bge-m3 (Ollama local) -> recherche Qdrant `bct_chunks`
- **sparse** : BM25 local (index JSON de `sparse.py`, chargé à la demande)
- **hybrid** : les deux classements top-K, fusionnés par RRF (`hybrid.fuse_two`)

Le service est découplé de FastAPI (aucune import ici) pour rester testable
avec `httpx.MockTransport` et un mini-index BM25 en mémoire. Aucun log de
requête/résultat : réponse en mémoire uniquement (les logs
d'audit concernent `/ask`, pas `/search`).

Usage (couché par `backend/api/main.py`) :
    service = SearchService()
    result = service.search("règles blanchiment", mode="hybrid", top_k=5)
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "backend" / "retrieval", _ROOT / "backend" / "ingestion"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import dense  # noqa: E402
import hybrid  # noqa: E402
import reranker  # noqa: E402
import sparse  # noqa: E402

MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")

# Profondeur du pool de candidats hybrid (par source) : max(MIN, MULT × top_k).
HYBRID_POOL_MIN = 10
HYBRID_POOL_MULTIPLIER = 4


@dataclass(frozen=True)
class HitResult:
    """Un chunk classé dans la réponse `/search` (tous modes confondus)."""

    rank: int
    chunk_id: str
    doc_id: str
    page: int
    score: float
    text: str
    article_num: str | None = None
    circulaire_num: str | None = None
    # Mode hybrid uniquement : rang du chunk dans chaque classement source.
    ranks: dict[str, int] | None = None
    # Mode hybrid_rerank uniquement : score cross-encoder du reranker.
    rerank_score: float | None = None


@dataclass(frozen=True)
class SearchResult:
    query: str
    mode: str
    top_k: int
    results: list[HitResult] = field(default_factory=list)


@dataclass(frozen=True)
class SearchConfig:
    ollama_url: str = "http://localhost:11434"
    model: str = "bge-m3"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "bct_chunks"
    bm25_index: Path = sparse.DEFAULT_INDEX
    timeout: float = 120.0
    rrf_k: float = hybrid.DEFAULT_K
    reranker_url: str = reranker.DEFAULT_RERANKER_URL
    reranker_top_n: int = reranker.DEFAULT_TOP_N


class SearchService:
    """Recherche dense/sparse/hybride sur les deux index."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        config: SearchConfig | None = None,
    ) -> None:
        self.config = config or SearchConfig()
        self._client = client
        self._owns_client = client is None
        self._sparse_index: sparse.SparseIndex | None = None

    # -- infrastructure -----------------------------------------------------

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.config.timeout)
        return self._client

    def _get_sparse(self) -> sparse.SparseIndex:
        """Index BM25 chargé une fois (212 chunks, JSON versionné 3.2)."""
        if self._sparse_index is None:
            self._sparse_index = sparse.SparseIndex.load(self.config.bm25_index)
        return self._sparse_index

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()

    # -- API publique -------------------------------------------------------

    def search(self, query: str, mode: str = "hybrid", top_k: int = 5) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode!r} (attendu : {MODES})")
        if not query or not query.strip():
            raise ValueError("requête vide")
        if top_k <= 0:
            raise ValueError("top_k doit être >= 1")
        if mode == "dense":
            results = self._dense(query, top_k)
        elif mode == "sparse":
            results = self._sparse(query, top_k)
        elif mode == "hybrid":
            results = self._hybrid(query, top_k)
        else:
            results = self._hybrid_rerank(query, top_k)
        return SearchResult(query=query, mode=mode, top_k=top_k, results=results)

    # -- modes --------------------------------------------------------------

    def _dense(
        self, query: str, top_k: int, points: list[dict[str, Any]] | None = None
    ) -> list[HitResult]:
        if points is None:
            cfg = self.config
            vector = dense.embed_text(self.client, cfg.ollama_url, cfg.model, query)
            points = dense.search_points(
                self.client, cfg.qdrant_url, cfg.collection, vector, top_k
            )
        return [
            HitResult(
                rank=i,
                chunk_id=str(
                    p.get("payload", {}).get("chunk_id") or p.get("id") or "?"
                ),
                doc_id=str(p.get("payload", {}).get("doc_id") or "?"),
                page=int(p.get("payload", {}).get("page") or 0),
                score=float(p.get("score") or 0.0),
                text=str(p.get("payload", {}).get("text") or ""),
                article_num=p.get("payload", {}).get("article_num"),
                circulaire_num=p.get("payload", {}).get("circulaire_num"),
            )
            for i, p in enumerate(points, start=1)
        ]

    def _sparse_search(self, query: str, top_k: int) -> list[sparse.SparseHit]:
        """Top-k BM25 sans le bruit : les hits à score 0 (aucun terme matché)
        sont exclus au niveau service — l'index 3.2 garde son comportement brut."""
        hits = self._get_sparse().search(query, top_k)
        return [h for h in hits if h.score > 0.0]

    def _sparse(self, query: str, top_k: int) -> list[HitResult]:
        hits = self._sparse_search(query, top_k)
        return [
            self._hit_from_chunk(h.chunk, h.score, i)
            for i, h in enumerate(hits, start=1)
        ]

    def _hybrid(self, query: str, top_k: int) -> list[HitResult]:
        cfg = self.config
        # Pool de candidats profond (pratique RRF standard) : chaque source
        # remonte au-delà de top_k pour que la présence dans DEUX classements
        # puisse se faire récompenser avant la troncature finale. Sans cela
        # (pool = top_k), un chunk solidement milieu de classements des deux
        # côtés peut perdre face à un rang-1 mono-liste (trou de retrieval
        # constaté sur la question « circulaire 2020-13 »).
        pool = max(HYBRID_POOL_MIN, HYBRID_POOL_MULTIPLIER * top_k)
        vector = dense.embed_text(self.client, cfg.ollama_url, cfg.model, query)
        points = dense.search_points(
            self.client, cfg.qdrant_url, cfg.collection, vector, pool
        )
        # Un seul appel Ollama : les points déjà récupérés ci-dessus sont réutilisés.
        dense_hits = self._dense(query, pool, points=points)
        sparse_hits = self._sparse_search(query, pool)

        # Index chunk_id -> données complètes depuis les deux sources.
        by_chunk: dict[str, dict[str, Any]] = {}
        dense_ids: list[str] = []
        for i, hit in enumerate(dense_hits, start=1):
            dense_ids.append(hit.chunk_id)
            by_chunk.setdefault(
                hit.chunk_id,
                {
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
                    "page": hit.page,
                    "text": hit.text,
                    "article_num": hit.article_num,
                    "circulaire_num": hit.circulaire_num,
                    "ranks": {},
                },
            )["ranks"]["dense"] = i
        sparse_ids: list[str] = []
        for i, h in enumerate(sparse_hits, start=1):
            c = h.chunk
            sparse_ids.append(c.chunk_id)
            by_chunk.setdefault(
                c.chunk_id,
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "text": c.text,
                    "article_num": c.article_num,
                    "circulaire_num": c.circulaire_num,
                    "ranks": {},
                },
            )["ranks"]["sparse"] = i

        fused = hybrid.fuse_two(dense_ids, sparse_ids, k=cfg.rrf_k)
        # Contrat propre : la réponse fusionnée est tronquée à top_k comme les
        # autres modes (la fusion interne utilise bien les deux top-K complets).
        results: list[HitResult] = []
        for rank, fh in enumerate(fused[:top_k], start=1):
            data = by_chunk.get(fh.chunk_id)
            if data is None:  # pragma: no cover - fusion ne crée pas d'id inconnu
                continue
            results.append(
                HitResult(
                    rank=rank,
                    chunk_id=data["chunk_id"],
                    doc_id=data["doc_id"],
                    page=data["page"],
                    score=fh.score,
                    text=data["text"],
                    article_num=data["article_num"],
                    circulaire_num=data["circulaire_num"],
                    ranks=dict(data["ranks"]),
                )
            )
        return results

    def _hybrid_rerank(self, query: str, top_k: int) -> list[HitResult]:
        """Hybrid + reranking cross-encoder (deuxième stade).

        Pipeline : pool profond dense + sparse → fusion RRF → reranker
        cross-encoder sur les candidats les plus prometteurs → top_k.
        Le mode `hybrid` existant est inchangé (baseline gelée).
        """
        cfg = self.config
        pool = max(HYBRID_POOL_MIN, HYBRID_POOL_MULTIPLIER * top_k)
        vector = dense.embed_text(self.client, cfg.ollama_url, cfg.model, query)
        points = dense.search_points(
            self.client, cfg.qdrant_url, cfg.collection, vector, pool
        )
        dense_hits = self._dense(query, pool, points=points)
        sparse_hits = self._sparse_search(query, pool)

        # Index chunk_id -> données complètes depuis les deux sources.
        by_chunk: dict[str, dict[str, Any]] = {}
        dense_ids: list[str] = []
        for i, hit in enumerate(dense_hits, start=1):
            dense_ids.append(hit.chunk_id)
            by_chunk.setdefault(
                hit.chunk_id,
                {
                    "chunk_id": hit.chunk_id,
                    "doc_id": hit.doc_id,
                    "page": hit.page,
                    "text": hit.text,
                    "article_num": hit.article_num,
                    "circulaire_num": hit.circulaire_num,
                    "ranks": {},
                },
            )["ranks"]["dense"] = i
        sparse_ids: list[str] = []
        for i, h in enumerate(sparse_hits, start=1):
            c = h.chunk
            sparse_ids.append(c.chunk_id)
            by_chunk.setdefault(
                c.chunk_id,
                {
                    "chunk_id": c.chunk_id,
                    "doc_id": c.doc_id,
                    "page": c.page,
                    "text": c.text,
                    "article_num": c.article_num,
                    "circulaire_num": c.circulaire_num,
                    "ranks": {},
                },
            )["ranks"]["sparse"] = i

        fused = hybrid.fuse_two(dense_ids, sparse_ids, k=cfg.rrf_k)
        # Construire les hits à reranker depuis les données fusionnées.
        candidates: list[reranker.RerankedHit] = []
        for rank, fh in enumerate(fused, start=1):
            cid = fh.chunk_id
            rrf_score = fh.score
            data = by_chunk.get(cid)
            if data is None:
                continue
            candidates.append(
                reranker.RerankedHit(
                    chunk_id=data["chunk_id"],
                    doc_id=data["doc_id"],
                    page=data["page"],
                    text=data["text"],
                    score=rrf_score,
                    rerank_score=0.0,  # remplacé par le reranker
                    article_num=data["article_num"],
                    circulaire_num=data["circulaire_num"],
                    ranks=dict(data["ranks"]),
                )
            )
        if not candidates:
            return []

        # Reranking cross-encoder sur les candidats RRF.
        # Le client httpx est partagé avec le SearchService (tests MockTransport).
        rerank_service = reranker.RerankerService(
            config=reranker.RerankConfig(
                url=cfg.reranker_url,
                top_n=max(top_k * 3, cfg.reranker_top_n),
                timeout=cfg.timeout,
            ),
            client=self.client,
        )
        try:
            reranked = rerank_service.rerank(query, candidates)
        finally:
            rerank_service.close()

        # Tronquer à top_k, ordonnés par rerank_score décroissant.
        results: list[HitResult] = []
        for rank, rh in enumerate(reranked[:top_k], start=1):
            results.append(
                HitResult(
                    rank=rank,
                    chunk_id=rh.chunk_id,
                    doc_id=rh.doc_id,
                    page=rh.page,
                    score=rh.rerank_score,
                    text=rh.text,
                    article_num=rh.article_num,
                    circulaire_num=rh.circulaire_num,
                    ranks=rh.ranks,
                    rerank_score=rh.rerank_score,
                )
            )
        return results

    @staticmethod
    def _hit_from_chunk(chunk: Any, score: float, rank: int) -> HitResult:
        return HitResult(
            rank=rank,
            chunk_id=chunk.chunk_id,
            doc_id=chunk.doc_id,
            page=chunk.page,
            score=score,
            text=chunk.text,
            article_num=chunk.article_num,
            circulaire_num=chunk.circulaire_num,
        )
