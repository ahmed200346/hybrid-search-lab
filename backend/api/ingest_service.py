"""Service d'ingestion upload PDF — HybridSearch Lab.

Pipeline complet sur un PDF téléversé : **validation -> parsing (pdf_parser)
-> chunking + scan PII (chunker, politique block) -> schéma 2.3 -> double
indexation (dense Qdrant + rebuild BM25)**.

Garde-fous (adaptés à un upload
utilisateur — donnée NON auditée, contrairement au corpus BCT figé) :

- **politique PII `block` par défaut** : toute détection (email/téléphone/
  IBAN-RIB/carte/passeport) refuse le document, comptes par catégorie
  uniquement, jamais les valeurs ;
- **PDF natif obligatoire** : moyenne < 100 caractères/page non vides ->
  rejet (un scan OCR'de introduirait du bruit dans les index) ;
- **doc_id dérivé du nom de fichier**, motif `^[a-z0-9_]+$`, refus s'il
  existe déjà dans `chunks.jsonl` (pas d'écrasement du corpus audité) ;
- taille plafonnée (20 Mo) ;
- **traçabilité** : sidecar JSON par document (sha256, horodatage, source
  « upload », compte de pages) — aucun contenu journalisé ;
- le corpus BCT audité (19 docs) n'est jamais modifié : l'upload ajoute un
  document distinct dans le même pipeline ; la vérité terrain d'évaluation
  reste ancrée sur les 19 docs gelés.

Non-atomicité assumée comme la réindexation 3.3 : en cas d'échec entre
l'ajout à `chunks.jsonl` et la fin du rebuild BM25, relancer
`backend/retrieval/reindex.py` fait converger dense + sparse.

Usage (couché par `backend/api/main.py`) :
    result = IngestService().ingest_pdf(pdf_bytes, filename="circulaire-x.pdf")
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT / "backend" / "retrieval",
    _ROOT / "backend" / "ingestion",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chunker  # noqa: E402
import dense  # noqa: E402
import pdf_parser  # noqa: E402
import sparse  # noqa: E402
from chunk_schema import Chunk  # noqa: E402

DOC_ID_PATTERN = re.compile(r"^[a-z0-9_]+$")
DEFAULT_UPLOADS_DIR = _ROOT / "data" / "raw" / "uploads"
DEFAULT_CHUNKS = dense.DEFAULT_CHUNKS
DEFAULT_BM25 = sparse.DEFAULT_INDEX


class IngestRejection(ValueError):
    """Document refusé (taille, doc_id, scan, PII block) : rejet propre,
    aucune sortie produite. Les messages ne contiennent jamais de contenu
    du document ni de valeur PII (comptes uniquement)."""


class IngestDuplicate(IngestRejection):
    """doc_id déjà présent dans le corpus : 409 côté API."""


@dataclass(frozen=True)
class IngestConfig:
    uploads_dir: Path = DEFAULT_UPLOADS_DIR
    chunks_path: Path = DEFAULT_CHUNKS
    bm25_index: Path = DEFAULT_BM25
    ollama_url: str = "http://localhost:11434"
    model: str = "bge-m3"
    qdrant_url: str = "http://localhost:6333"
    collection: str = "bct_chunks"
    max_pdf_bytes: int = 20_000_000
    min_chars_per_page: int = 100  # rejet des scans (OCR absent)
    batch_size: int = 32
    timeout: float = 300.0
    chunk_tokens: int = 500
    overlap_tokens: int = 75
    min_chunk_tokens: int = 50


@dataclass
class IngestResult:
    doc_id: str
    pages: int = 0
    chunks: int = 0
    dense_upserted: int = 0
    bm25_chunks_total: int = 0
    sha256: str = ""
    file: str = ""
    pii_findings: list[dict[str, Any]] = field(default_factory=list)


def derive_doc_id(filename: str) -> str:
    """Nom de fichier -> doc_id : minuscules, [-.] -> _, extension retirée."""
    stem = Path(filename or "").stem.strip().lower()
    stem = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    if not stem or not DOC_ID_PATTERN.match(stem) or len(stem) > 64:
        raise IngestRejection(
            "nom de fichier invalide pour un doc_id : minuscules, chiffres et _ "
            "uniquement (max 64 caractères)"
        )
    return stem


def _read_jsonl_ids(chunks_path: Path) -> set[str]:
    """doc_id déjà indexés (chunks.jsonl courant)."""
    doc_ids: set[str] = set()
    if not chunks_path.exists():
        return doc_ids
    for line in chunks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            doc_ids.add(str(json.loads(line).get("doc_id")))
    return doc_ids


class IngestService:
    """Upload PDF -> parsing -> chunking (PII block) -> double indexation."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        config: IngestConfig | None = None,
    ) -> None:
        self.config = config or IngestConfig()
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

    # -- pipeline -----------------------------------------------------------

    def ingest_pdf(self, pdf_bytes: bytes, filename: str) -> IngestResult:
        cfg = self.config
        doc_id = derive_doc_id(filename)

        # 1) Validations d'entrée (aucun fichier écrit avant ce point).
        if not pdf_bytes:
            raise IngestRejection("PDF vide")
        if len(pdf_bytes) > cfg.max_pdf_bytes:
            raise IngestRejection(
                f"PDF trop volumineux (> {cfg.max_pdf_bytes // 1_000_000} Mo)"
            )
        if not pdf_bytes.startswith(b"%PDF-"):
            raise IngestRejection("fichier non PDF (en-tête %PDF absent)")
        if doc_id in _read_jsonl_ids(cfg.chunks_path):
            raise IngestDuplicate(
                f"doc_id '{doc_id}' déjà indexé — le corpus existant n'est pas "
                "écrasable via /ingest"
            )

        # 2) Parsing page par page (PyMuPDF) sur un fichier temporaire.
        tmp_dir = cfg.uploads_dir / "_tmp"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_pdf = tmp_dir / f"{doc_id}.pdf"
        tmp_pdf.write_bytes(pdf_bytes)
        try:
            page_texts = pdf_parser.parse_pdf(tmp_pdf)
        except Exception as exc:  # PDF corrompu / illisible par PyMuPDF
            raise IngestRejection(f"PDF illisible : {type(exc).__name__}") from exc

        non_empty = [t for t in page_texts if t.strip()]
        if not non_empty:
            raise IngestRejection("PDF sans texte extractible (0 page non vide)")
        avg_chars = sum(len(t) for t in non_empty) / len(non_empty)
        if avg_chars < cfg.min_chars_per_page:
            raise IngestRejection(
                "PDF apparenté à un scan (moyenne < "
                f"{cfg.min_chars_per_page} caractères/page) — texte natif requis"
            )

        # 3) Pages au format chunker (métadonnées upload).
        pages = [
            {
                "doc_id": doc_id,
                "page": i + 1,
                "text": text,
                "title": Path(filename).stem,
                "type": "upload",
                "numero": None,
                "circulaire_num": None,
                "date_publication": None,
                "theme": "autre",
                "langue": "fr",
                "file": f"{doc_id}.pdf",
            }
            for i, text in enumerate(page_texts)
        ]

        # 4) Chunking + scan PII en politique BLOCK (upload non audité).
        chunk_config = chunker.ChunkConfig(
            chunk_tokens=cfg.chunk_tokens,
            overlap_tokens=cfg.overlap_tokens,
            min_chunk_tokens=cfg.min_chunk_tokens,
            pii_policy="block",
        )
        try:
            records, stats = chunker.chunk_corpus(pages, chunk_config)
            chunks = [Chunk.model_validate(r) for r in records]
        except ValueError as exc:
            # PII block (comptes uniquement) ou schéma 2.3 violé : rejet propre,
            # aucun fichier de corpus écrit à ce stade.
            raise IngestRejection(str(exc)) from exc
        if not records:
            raise IngestRejection("aucun chunk produit (texte trop court ?)")

        # 5) Archivage du PDF + traçabilité (sha256, horodatage, source).
        cfg.uploads_dir.mkdir(parents=True, exist_ok=True)
        final_pdf = cfg.uploads_dir / f"{doc_id}.pdf"
        tmp_pdf.replace(final_pdf)
        sha256 = hashlib.sha256(pdf_bytes).hexdigest()
        sidecar = {
            "doc_id": doc_id,
            "source": "upload_api",
            "sha256": sha256,
            "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pages": len(page_texts),
            "chunks": len(chunks),
            "pii_policy": "block",
            "pii_findings": 0,
            "note": "document utilisateur non audité (hors corpus BCT figé)",
        }
        (cfg.uploads_dir / f"{doc_id}.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 6) Ajout au corpus courant puis double indexation.
        with cfg.chunks_path.open("a", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

        dense_config = dense.DenseConfig(
            ollama_url=cfg.ollama_url,
            model=cfg.model,
            qdrant_url=cfg.qdrant_url,
            collection=cfg.collection,
            batch_size=cfg.batch_size,
            timeout=cfg.timeout,
        )
        dense.check_ollama_model(self.client, cfg.ollama_url, cfg.model)
        upserted, _batches = dense.index_chunks(chunks, self.client, dense_config)

        # Rebuild BM25 depuis chunks.jsonl (source de vérité unique).
        all_chunks = sparse.load_chunks(cfg.chunks_path)
        index = sparse.build_index(all_chunks)
        index.save(cfg.bm25_index)

        return IngestResult(
            doc_id=doc_id,
            pages=len(page_texts),
            chunks=len(chunks),
            dense_upserted=upserted,
            bm25_chunks_total=len(all_chunks),
            sha256=sha256,
            file=final_pdf.name,
            pii_findings=[],  # politique block : un finding aurait refusé le doc
        )
