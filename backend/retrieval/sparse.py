"""Indexation sparse BM25 — HybridSearch Lab.

Indexe les chunks validés (`data/processed/chunks.jsonl`, schéma Pydantic) en
recherche lexicale : normalisation FR (accents/casse retirés) puis BM25
(`rank_bm25.BM25Okapi`), l'index complémentaire de l'index dense Qdrant.
Le scoring/queries de recherche sont consommés par la fusion hybride ;
le CLI de test top-5 par index permet le sanity check visuel.

Persistance **JSON** (`data/processed/bm25_index.json` : chunks validés +
documents tokenisés, BM25 reconstruit au chargement) plutôt que pickle :
un pickle se charge = code arbitraire exécuté, inacceptable pour un artefact
qui pourra un jour venir d'un dépôt utilisateur (/ingest).

Éthique : local uniquement, aucun entraînement, les logs du
CLI ne contiennent que des comptes (documents, chunks, vocabulaire).

Usage:
    python backend/retrieval/sparse.py [--chunks ...] [--out ...]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
_INGESTION_DIR = ROOT / "backend" / "ingestion"
if str(_INGESTION_DIR) not in sys.path:
    sys.path.insert(0, str(_INGESTION_DIR))

from chunk_schema import Chunk  # noqa: E402

DEFAULT_CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
DEFAULT_INDEX = ROOT / "data" / "processed" / "bm25_index.json"
INDEX_VERSION = 1

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")


# ---------------------------------------------------------------------------
# Normalisation FR
# ---------------------------------------------------------------------------


def normalize_fr(text: str) -> str:
    """Minuscules, sans accents, signe degré retiré, espaces compactés.

    Ex. : "Circulaire N°2023-07" -> "circulaire n2023-07" ;
    "décret n° 2020-12" -> "decret n 2020-12" (le ° est simplement retiré).
    """
    decomposed = unicodedata.normalize("NFKD", text or "")
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    lowered = without_accents.lower().replace("°", "")
    lowered = lowered.replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", lowered).strip()


def tokenize_fr(text: str) -> list[str]:
    """Tokens BM25 : suites alphanumériques (numéros hyphenés conservés
    type « 2023-07 », apostrophes séparatrices type l'article -> l, article)."""
    return _TOKEN_RE.findall(normalize_fr(text))


# ---------------------------------------------------------------------------
# Index sparse
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SparseHit:
    chunk: Chunk
    score: float

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def page(self) -> int:
        return self.chunk.page

    @property
    def chunk_index(self) -> int:
        return self.chunk.chunk_index


@dataclass
class SparseIndex:
    chunks: list[Chunk]
    tokenized_docs: list[list[str]]
    bm25: BM25Okapi = field(repr=False)
    vocab_size: int = 0

    def search(self, query: str, top_k: int = 5) -> list[SparseHit]:
        """Top-k chunks BM25 pour une requête (requête vide -> [])."""
        if top_k <= 0 or not self.chunks:
            return []
        query_tokens = tokenize_fr(query)
        if not query_tokens:
            return []
        scores = self.bm25.get_scores(query_tokens)
        order = sorted(range(len(scores)), key=lambda i: (-float(scores[i]), i))[:top_k]
        return [SparseHit(chunk=self.chunks[i], score=float(scores[i])) for i in order]

    def save(self, path: Path) -> None:
        payload = {
            "version": INDEX_VERSION,
            "chunks": [c.model_dump(mode="json") for c in self.chunks],
            "tokenized_docs": self.tokenized_docs,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> SparseIndex:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("version") != INDEX_VERSION:
            raise ValueError(
                f"version d'index BM25 non supportée : {payload.get('version')}"
            )
        chunks = [Chunk.model_validate(c) for c in payload["chunks"]]
        tokenized_docs: list[list[str]] = payload["tokenized_docs"]
        if len(chunks) != len(tokenized_docs):
            raise ValueError(
                "index incohérent : chunks et tokenized_docs de tailles différentes"
            )
        return cls(
            chunks=chunks,
            tokenized_docs=tokenized_docs,
            bm25=_build_bm25(tokenized_docs),
            vocab_size=payload.get("vocab_size") or _vocab_size(tokenized_docs),
        )


def _vocab_size(tokenized_docs: list[list[str]]) -> int:
    return len({token for doc in tokenized_docs for token in doc})


def _build_bm25(tokenized_docs: list[list[str]]) -> BM25Okapi:
    # BM25Okapi exige au moins un document ; corpus vide -> document vide.
    return BM25Okapi(tokenized_docs if tokenized_docs else [[]])


def build_index(chunks: Sequence[Chunk]) -> SparseIndex:
    chunk_list = list(chunks)
    tokenized_docs = [tokenize_fr(c.text) for c in chunk_list]
    return SparseIndex(
        chunks=chunk_list,
        tokenized_docs=tokenized_docs,
        bm25=_build_bm25(tokenized_docs),
        vocab_size=_vocab_size(tokenized_docs),
    )


def load_chunks(chunks_path: Path) -> list[Chunk]:
    """Charge chunks.jsonl en re-validant chaque ligne (schéma 2.3)."""
    chunks: list[Chunk] = []
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            chunks.append(Chunk.model_validate(json.loads(line)))
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Indexation sparse BM25 du corpus")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    index = build_index(chunks)
    index.save(args.out)
    total_tokens = sum(len(doc) for doc in index.tokenized_docs)
    print(
        f"Built BM25 index: {len({c.doc_id for c in chunks})} docs -> {len(chunks)} chunks "
        f"| tokens={total_tokens} vocab={index.vocab_size} | out={args.out}"
    )


if __name__ == "__main__":
    main()
