"""Réindexation complète idempotente — HybridSearch Lab.

Une commande reconstruit les deux index depuis `data/processed/chunks.jsonl`
 et converge vers le même état à chaque exécution :

1. **Dense** : embeddings bge-m3 locaux + upsert Qdrant par UUID déterministe
   (même chunk_id -> même point écrasé, jamais de doublon).
2. **Sparse** : rebuild BM25 déterministe + sauvegarde JSON
   (même entrée -> même fichier, hash stable).
3. **Synchronisation Qdrant** : les points présents mais absents des chunks
   actuels (documents retirés/modifiés) sont supprimés — la collection
   reflète exactement le corpus courant. Désactivée si `--limit` est donné
   (un échantillon ne doit jamais purger le reste du corpus).

Non-atomicité assumée : dense (Qdrant) et sparse (fichier) sont deux
systèmes ; en cas d'échec intermédiaire, relancer la commande converge
vers l'état cible, sans doublon ni perte. Éthique : Ollama
local uniquement (modèles :cloud refusés, voir dense.DenseConfig), logs
en comptes uniquement — aucun texte, aucune valeur PII journalisée.

Prérequis services : `ollama serve` (modèle bge-m3) et Qdrant WSL
(scripts/start_qdrant_wsl.sh) sur localhost:11434 / localhost:6333.

Usage:
    python backend/retrieval/reindex.py [--limit N (smoke, sans purge)]
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "retrieval") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))

import dense  # noqa: E402
import sparse  # noqa: E402
from dense import DenseConfig  # noqa: E402

DEFAULT_CHUNKS = dense.DEFAULT_CHUNKS
DEFAULT_BM25_OUT = sparse.DEFAULT_INDEX


@dataclass(frozen=True)
class ReindexConfig:
    chunks_path: Path = DEFAULT_CHUNKS
    bm25_out: Path = DEFAULT_BM25_OUT
    ollama_url: str = "http://localhost:11434"
    model: str = "bge-m3"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "bct_chunks"
    batch_size: int = 32
    limit: int | None = None
    timeout: float = 120.0


@dataclass
class ReindexStats:
    docs: int = 0
    chunks: int = 0
    dense_upserted: int = 0
    stale_deleted: int = 0
    synced: bool = True
    points_total: int | None = None


def sync_stale_points(
    client: httpx.Client, qdrant_url: str, collection: str, expected_ids: set[str]
) -> int:
    """Supprime les points Qdrant absents des chunks actuels. Retourne le nombre supprimé."""
    existing = dense.list_point_ids(client, qdrant_url, collection)
    stale = [pid for pid in existing if pid not in expected_ids]
    return dense.delete_points(client, qdrant_url, collection, stale)


def reindex(config: ReindexConfig) -> ReindexStats:
    # Valide le schéma 2.3 par chunk avant tout appel modèle/réseau d'indexation.
    chunks = sparse.load_chunks(config.chunks_path)
    if config.limit is not None:
        chunks = chunks[: config.limit]
    stats = ReindexStats(
        docs=len({c.doc_id for c in chunks}),
        chunks=len(chunks),
        synced=config.limit is None,
    )
    if not chunks:
        return stats

    dense_config = DenseConfig(
        chunks_path=config.chunks_path,
        ollama_url=config.ollama_url,
        model=config.model,
        qdrant_url=config.qdrant_url,
        collection=config.collection,
        batch_size=config.batch_size,
        timeout=config.timeout,
    )
    sparse_index = sparse.build_index(chunks)

    with httpx.Client(timeout=config.timeout) as client:
        dense.check_ollama_model(client, config.ollama_url, config.model)
        stats.dense_upserted, _ = dense.index_chunks(chunks, client, dense_config)
        sparse_index.save(config.bm25_out)
        if stats.synced:
            expected = {dense.point_id_for_chunk(c.chunk_id) for c in chunks}
            stats.stale_deleted = sync_stale_points(
                client, config.qdrant_url, config.collection, expected
            )
        else:
            print(
                "WARNING --limit actif : synchronisation des points obsolètes désactivée"
            )
        stats.points_total = dense.count_points(
            client, config.qdrant_url, config.collection
        )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Réindexation complète idempotente dense+sparse"
    )
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--bm25-out", type=Path, default=DEFAULT_BM25_OUT)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="bct_chunks")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="smoke test partiel (purge Qdrant désactivée)",
    )
    args = parser.parse_args()

    config = ReindexConfig(
        chunks_path=args.chunks,
        bm25_out=args.bm25_out,
        ollama_url=args.ollama_url.rstrip("/"),
        model=args.model,
        qdrant_url=args.qdrant_url.rstrip("/"),
        collection=args.collection,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    try:
        stats = reindex(config)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}")
    print(
        f"Reindexed {stats.docs} docs -> {stats.chunks} chunks "
        f"(dense_upserted={stats.dense_upserted}, stale_deleted={stats.stale_deleted}, "
        f"points_total={stats.points_total}) + BM25 saved to {config.bm25_out}"
    )


if __name__ == "__main__":
    main()
