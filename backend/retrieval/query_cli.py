"""CLI test requête top-5 par index — HybridSearch Lab.

Sanity check visuel des deux index sur la même
requête : dense (embedding bge-m3 local de la question -> recherche
Qdrant) et sparse (BM25 local). C'est le précurseur terminal du Search
Playground frontend et de la fusion hybride —
aucune fusion ici : chaque index est montré séparément, brut.

Affichage borné aux extraits courts (240 caractères) pour le contrôle
visuel dans le terminal ; aucune persistance des requêtes/résultats.
Services requis : Ollama local (bge-m3) pour --mode dense/both,
Qdrant WSL pour la dense, index BM25 local pour la sparse.

Usage:
    python backend/retrieval/query_cli.py --query "votre question"
        [--top-k 5] [--mode both|dense|sparse]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "retrieval") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))

import dense  # noqa: E402
import sparse  # noqa: E402

DEFAULT_BM25_INDEX = sparse.DEFAULT_INDEX
SNIPPET_CHARS = 240


@dataclass(frozen=True)
class HitView:
    """Vue d'affichage unifiée d'un hit (dense Qdrant ou sparse BM25)."""

    chunk_id: str
    doc_id: str
    page: int
    article_num: str | None
    score: float
    snippet: str


def _snippet(text: str) -> str:
    flat = " ".join((text or "").split())
    return flat[:SNIPPET_CHARS] + ("…" if len(flat) > SNIPPET_CHARS else "")


def dense_hits_to_views(points: list[dict[str, Any]]) -> list[HitView]:
    views: list[HitView] = []
    for point in points:
        payload = point.get("payload") or {}
        views.append(
            HitView(
                chunk_id=str(payload.get("chunk_id") or point.get("id") or "?"),
                doc_id=str(payload.get("doc_id") or "?"),
                page=int(payload.get("page") or 0),
                article_num=payload.get("article_num"),
                score=float(point.get("score") or 0.0),
                snippet=_snippet(str(payload.get("text") or "")),
            )
        )
    return views


def dense_topk(
    client: httpx.Client,
    ollama_url: str,
    qdrant_url: str,
    collection: str,
    model: str,
    query: str,
    top_k: int,
) -> list[HitView]:
    vector = dense.embed_text(client, ollama_url, model, query)
    points = dense.search_points(client, qdrant_url, collection, vector, top_k)
    return dense_hits_to_views(points)


def sparse_topk(index_path: Path, query: str, top_k: int) -> list[HitView]:
    index = sparse.SparseIndex.load(index_path)
    return [
        HitView(
            chunk_id=h.chunk_id,
            doc_id=h.doc_id,
            page=h.page,
            article_num=h.chunk.article_num,
            score=h.score,
            snippet=_snippet(h.chunk.text),
        )
        for h in index.search(query, top_k)
    ]


def format_hits(title: str, hits: list[HitView]) -> str:
    lines = [f"== {title} =="]
    if not hits:
        lines.append("  (aucun résultat)")
    for rank, hit in enumerate(hits, start=1):
        article = f" art. {hit.article_num}" if hit.article_num else ""
        lines.append(
            f"{rank}. [{hit.doc_id} p{hit.page}{article}] score={hit.score:.4f} ({hit.chunk_id})"
        )
        lines.append(f"   {hit.snippet}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test requête top-K par index dense/sparse "
    )
    parser.add_argument("--query", required=True, help="question/requête à tester")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=("both", "dense", "sparse"), default="both")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="bct_chunks")
    parser.add_argument("--bm25-index", type=Path, default=DEFAULT_BM25_INDEX)
    args = parser.parse_args()

    print(f"Requête : {args.query}")
    try:
        if args.mode in ("both", "dense"):
            with httpx.Client(timeout=120) as client:
                hits = dense_topk(
                    client,
                    args.ollama_url.rstrip("/"),
                    args.qdrant_url.rstrip("/"),
                    args.collection,
                    args.model,
                    args.query,
                    args.top_k,
                )
            print(format_hits("DENSE (bge-m3 -> Qdrant)", hits))
        if args.mode in ("both", "sparse"):
            hits = sparse_topk(args.bm25_index, args.query, args.top_k)
            print(format_hits("SPARSE (BM25 local)", hits))
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise SystemExit(f"error: {exc}")


if __name__ == "__main__":
    main()
