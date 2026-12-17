"""Indexation dense — HybridSearch Lab.

Transforme chaque chunk (`data/processed/chunks.jsonl`)
en vecteur sémantique via Ollama (bge-m3, local) et l'indexe dans Qdrant
(collection `bct_chunks`, 1024 dims, Cosine).

Accès REST via httpx pour les deux services (le client qdrant-client a
des DLL natives bloquées par Windows Defender dans cet environnement) :
- Ollama   : POST /api/embeddings  (localhost:11434, modèle local uniquement)
- Qdrant   : PUT  /collections/{collection}/points?wait=true (localhost:6333,
             serveur WSL v1.20.4, stockage persistant data/qdrant via
             scripts/start_qdrant_wsl.sh)

Choix éthiques :
- **Local uniquement** : tout modèle `:cloud` est refusé par la config ;
  le texte des chunks ne quitte pas la machine (pas d'API externe).
- Aucun ré-entraînement : bge-m3 pré-entraîné, utilisé en inférence seule.
- Logs en comptes uniquement (chunks indexés, jamais de texte ni de vecteur).

Idempotence : l'UUID du point Qdrant est dérivé déterministiquement du
chunk_id (uuid5) — un re-run écrase les mêmes points, sans doublon
(le script de réindexation complet dense+sparse est `reindex.py`).

Chaque chunk est d'abord re-validé par le schéma Pydantic ;
les payloads Qdrant omettent les valeurs None (article_num absent, etc.).

Usage:
    python backend/retrieval/dense.py [--limit N] [--batch-size 32]
        [--model bge-m3] [--ollama-url http://localhost:11434]
        [--qdrant-url http://localhost:6333] [--collection bct_chunks]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parents[2]
_INGESTION_DIR = ROOT / "backend" / "ingestion"
if str(_INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(_INGESTION_DIR))

from chunk_schema import Chunk  # noqa: E402

DEFAULT_CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
VECTOR_SIZE = 1024  # bge-m3
DISTANCE = "Cosine"


@dataclass(frozen=True)
class DenseConfig:
    chunks_path: Path = DEFAULT_CHUNKS
    ollama_url: str = "http://localhost:11434"
    model: str = "bge-m3"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "bct_chunks"
    batch_size: int = 32
    limit: int | None = None
    timeout: float = 120.0

    def __post_init__(self) -> None:
        if (
            self.model.lower().endswith(":cloud")
            or "cloud" in self.model.lower().split(":")[0]
        ):
            raise ValueError(
                f"modèle cloud refusé (Ollama local uniquement) : {self.model}"
            )
        if self.batch_size <= 0:
            raise ValueError("batch_size doit être > 0")
        if self.limit is not None and self.limit < 0:
            raise ValueError("limit doit être >= 0")


@dataclass
class IndexStats:
    docs: int = 0
    chunks_in: int = 0
    upserted: int = 0
    batches: int = 0
    points_total: int | None = None


# ---------------------------------------------------------------------------
# Chargement + schéma
# ---------------------------------------------------------------------------


def load_chunks(chunks_path: Path, limit: int | None = None) -> list[Chunk]:
    """Charge chunks.jsonl et valide chaque ligne par le schéma 2.3."""
    chunks: list[Chunk] = []
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        chunks.append(Chunk.model_validate(json.loads(line)))
        if limit is not None and len(chunks) >= limit:
            break
    return chunks


# ---------------------------------------------------------------------------
# Points Qdrant
# ---------------------------------------------------------------------------


def point_id_for_chunk(chunk_id: str) -> str:
    """UUID déterministe du point (re-indexation sans doublon)."""
    return str(uuid.uuid5(uuid.NAMESPACE_OID, chunk_id))


def build_point(chunk: Chunk, vector: list[float]) -> dict[str, Any]:
    """Point Qdrant = UUID déterministe + vecteur validé + payload (sans None)."""
    if len(vector) != VECTOR_SIZE:
        raise ValueError(
            f"dimension de vecteur {len(vector)} != {VECTOR_SIZE} pour {chunk.chunk_id}"
        )
    if not all(math.isfinite(x) for x in vector):
        raise ValueError(f"vecteur non fini pour {chunk.chunk_id}")
    payload = {k: v for k, v in chunk.qdrant_payload().items() if v is not None}
    return {
        "id": point_id_for_chunk(chunk.chunk_id),
        "vector": [float(x) for x in vector],
        "payload": payload,
    }


# ---------------------------------------------------------------------------
# Ollama (local uniquement)
# ---------------------------------------------------------------------------


def check_ollama_model(client: httpx.Client, base_url: str, model: str) -> None:
    try:
        resp = client.get(f"{base_url}/api/tags")
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        raise RuntimeError(
            f"Ollama injoignable sur {base_url} — lancez `ollama serve` ({type(exc).__name__})"
        ) from exc
    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if not any(n == model or n.startswith(f"{model}:") for n in names):
        raise RuntimeError(f"modèle {model} absent d'Ollama (disponibles : {names})")


def embed_text(
    client: httpx.Client, base_url: str, model: str, text: str
) -> list[float]:
    resp = client.post(
        f"{base_url}/api/embeddings", json={"model": model, "prompt": text}
    )
    resp.raise_for_status()
    embedding = resp.json().get("embedding")
    if not isinstance(embedding, list) or not embedding:
        raise RuntimeError("réponse Ollama sans embedding exploitable")
    return [float(x) for x in embedding]


# ---------------------------------------------------------------------------
# Qdrant (REST)
# ---------------------------------------------------------------------------


def _collection_vector_size(info: dict[str, Any]) -> int | None:
    vectors = info.get("config", {}).get("params", {}).get("vectors", {})
    if not isinstance(vectors, dict) or not vectors:
        return None
    if "size" in vectors:
        return int(vectors["size"])
    for value in vectors.values():
        if isinstance(value, dict) and "size" in value:
            return int(value["size"])
    return None


def ensure_collection(client: httpx.Client, base_url: str, collection: str) -> None:
    """Vérifie (ou crée) la collection + ses index payload."""
    resp = client.get(f"{base_url}/collections/{collection}")
    if resp.status_code == 200:
        size = _collection_vector_size(resp.json().get("result", {}))
        if size is not None and size != VECTOR_SIZE:
            raise RuntimeError(
                f"collection {collection} : dimension {size} != {VECTOR_SIZE} attendue"
            )
        return
    if resp.status_code != 404:
        raise RuntimeError(
            f"Qdrant injoignable ou erreur HTTP {resp.status_code} sur /collections"
        )
    created = client.put(
        f"{base_url}/collections/{collection}",
        json={"vectors": {"size": VECTOR_SIZE, "distance": DISTANCE}},
    )
    created.raise_for_status()
    for field_name, field_type in (
        ("doc_id", "keyword"),
        ("circulaire_num", "keyword"),
        ("page", "integer"),
    ):
        indexed = client.put(
            f"{base_url}/collections/{collection}/index",
            json={"field_name": field_name, "field_schema": {"type": field_type}},
        )
        if indexed.status_code >= 400:
            print(
                f"WARNING index payload {field_name} non créé (HTTP {indexed.status_code})"
            )


def upsert_points(
    client: httpx.Client, base_url: str, collection: str, points: list[dict[str, Any]]
) -> int:
    if not points:
        return 0
    resp = client.put(
        f"{base_url}/collections/{collection}/points",
        params={"wait": "true"},
        json={"points": points},
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"upsert Qdrant refusé (HTTP {resp.status_code}) : {resp.text[:300]}"
        )
    return len(points)


def count_points(client: httpx.Client, base_url: str, collection: str) -> int:
    resp = client.get(f"{base_url}/collections/{collection}")
    resp.raise_for_status()
    return int(resp.json().get("result", {}).get("points_count", 0))


def search_points(
    client: httpx.Client,
    base_url: str,
    collection: str,
    vector: list[float],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Recherche dense Qdrant : points les plus proches (payload inclus).

    Réponse Qdrant 1.20 : result = {"points": [{id, score, payload}, ...]}
    déjà triés par similarité décroissante. Réutilisée par le CLI de test
    et, plus tard, par le retrieval hybride.
    """
    if top_k <= 0:
        return []
    resp = client.post(
        f"{base_url}/collections/{collection}/points/query",
        json={
            "query": [float(x) for x in vector],
            "limit": top_k,
            "with_payload": True,
        },
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"recherche Qdrant refusée (HTTP {resp.status_code}) : {resp.text[:300]}"
        )
    result = resp.json().get("result", {})
    points = result.get("points", []) if isinstance(result, dict) else result
    return list(points)


def list_point_ids(
    client: httpx.Client, base_url: str, collection: str, page_size: int = 256
) -> list[str]:
    """Tous les ids de points de la collection (scroll paginé, sans payload/vecteur)."""
    ids: list[str] = []
    offset: Any = None
    while True:
        body: dict[str, Any] = {
            "limit": page_size,
            "with_payload": False,
            "with_vector": False,
        }
        if offset is not None:
            body["offset"] = offset
        resp = client.post(
            f"{base_url}/collections/{collection}/points/scroll", json=body
        )
        resp.raise_for_status()
        result = resp.json().get("result", {})
        ids.extend(str(p["id"]) for p in result.get("points", []))
        offset = result.get("next_page_offset")
        if offset is None:
            return ids


def delete_points(
    client: httpx.Client, base_url: str, collection: str, point_ids: list[str]
) -> int:
    """Supprime des points par ids (nettoyage des obsolètes)."""
    if not point_ids:
        return 0
    resp = client.post(
        f"{base_url}/collections/{collection}/points/delete",
        params={"wait": "true"},
        json={"points": point_ids},
    )
    if resp.status_code >= 400:
        raise RuntimeError(
            f"delete Qdrant refusé (HTTP {resp.status_code}) : {resp.text[:300]}"
        )
    return len(point_ids)


# ---------------------------------------------------------------------------
# Indexation complète
# ---------------------------------------------------------------------------


def index_chunks(
    chunks: list[Chunk], client: httpx.Client, config: DenseConfig
) -> tuple[int, int]:
    """Embed (Ollama local) + upsert par batches. Retourne (upsertés, batches).

    Point d'entrée réutilisé par la réindexation complète.
    """
    ensure_collection(client, config.qdrant_url, config.collection)
    upserted = 0
    batches = 0
    for start in range(0, len(chunks), config.batch_size):
        batch = chunks[start : start + config.batch_size]
        try:
            points = [
                build_point(
                    chunk,
                    embed_text(client, config.ollama_url, config.model, chunk.text),
                )
                for chunk in batch
            ]
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"Ollama erreur pendant l'embedding (chunk {batch[0].chunk_id}) : "
                f"{type(exc).__name__}"
            ) from exc
        upserted += upsert_points(client, config.qdrant_url, config.collection, points)
        batches += 1
        print(f"upserted {upserted}/{len(chunks)} chunks")
    return upserted, batches


def run_index(config: DenseConfig) -> IndexStats:
    chunks = load_chunks(config.chunks_path, config.limit)
    stats = IndexStats(chunks_in=len(chunks), docs=len({c.doc_id for c in chunks}))
    if not chunks:
        return stats
    with httpx.Client(timeout=config.timeout) as client:
        check_ollama_model(client, config.ollama_url, config.model)
        stats.upserted, stats.batches = index_chunks(chunks, client, config)
        stats.points_total = count_points(client, config.qdrant_url, config.collection)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexation dense bge-m3 -> Qdrant")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--model", default="bge-m3")
    parser.add_argument("--qdrant-url", default="http://localhost:6333")
    parser.add_argument("--collection", default="bct_chunks")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--limit", type=int, default=None, help="limite les chunks (smoke test)"
    )
    args = parser.parse_args()

    config = DenseConfig(
        chunks_path=args.chunks,
        ollama_url=args.ollama_url.rstrip("/"),
        model=args.model,
        qdrant_url=args.qdrant_url.rstrip("/"),
        collection=args.collection,
        batch_size=args.batch_size,
        limit=args.limit,
    )
    try:
        stats = run_index(config)
    except (RuntimeError, ValueError) as exc:
        raise SystemExit(f"error: {exc}")
    print(
        f"Indexed {stats.docs} docs -> {stats.upserted} chunks "
        f"(points Qdrant total={stats.points_total}) "
        f"into {config.collection} via {config.model} @ {config.ollama_url}"
    )


if __name__ == "__main__":
    main()
