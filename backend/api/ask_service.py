"""Service RAG `/ask` — HybridSearch Lab.

Orchestration bout-en-bout : **retrieval** (SearchService, mode au choix)
-> **contexte citable** (local_llm) -> **génération** par un modèle local au choix ->
**sources + latences** (retrieval_ms, generation_ms, latency_ms).

Traçabilité & audit :
- log JSONL `logs/rag_queries.jsonl` : {timestamp, question, mode,
  retrieved_chunks (ids uniquement), answer, latency_ms, model, refused} ;
- **rétention 30 jours** : les entrées expirées sont purgées à chaque écriture ;
- §2 respecté : aucun texte de chunk journalisé (ids uniquement) — la
  réponse générée est journalisée car §3 l'impose explicitement.
Un échec d'écriture du log d'audit remonte en erreur (pas de fallback
silentieux : l'audit fait partie du contrat de /ask).

Usage (couché par `backend/api/main.py`) :
    result = AskService(search_service).ask("question ?", mode="hybrid")
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT / "backend" / "retrieval",
    _ROOT / "backend" / "ingestion",
    _ROOT / "backend" / "generation",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import local_llm  # noqa: E402
from search_service import MODES, SearchService  # noqa: E402

DEFAULT_LOG = _ROOT / "logs" / "rag_queries.jsonl"
RETENTION_DAYS = 30


@dataclass(frozen=True)
class AskConfig:
    model: str = local_llm.DEFAULT_MODEL
    ollama_url: str = local_llm.DEFAULT_OLLAMA_URL
    log_path: Path = DEFAULT_LOG
    retention_days: int = RETENTION_DAYS


@dataclass(frozen=True)
class Source:
    rank: int
    chunk_id: str
    doc_id: str
    circulaire_num: str | None
    article_num: str | None
    page: int
    score: float


@dataclass(frozen=True)
class AskResult:
    question: str
    mode: str
    model: str
    refused: bool
    answer: str
    sources: list[Source]
    retrieval_ms: int
    generation_ms: int
    latency_ms: int


def _parse_timestamp(value: str) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    except (ValueError, TypeError):
        return None


def purge_expired_lines(
    lines: list[str], now: datetime, retention_days: int
) -> list[str]:
    """Filtre les entrées plus vieilles que la rétention (celles horodatées
    invalidement sont conservées : mieux vaut un log trop long que trop court)."""
    cutoff = now - timedelta(days=retention_days)
    kept: list[str] = []
    for line in lines:
        if not line.strip():
            continue
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            kept.append(line)  # ligne illisible : conservée, jamais perdue
            continue
        stamp = _parse_timestamp(str(entry.get("timestamp", "")))
        if stamp is None or stamp >= cutoff:
            kept.append(line)
    return kept


class AskService:
    """Retrieval -> contexte -> génération + sources + latences + audit."""

    def __init__(
        self, search_service: SearchService, config: AskConfig | None = None
    ) -> None:
        self.search = search_service
        self.config = config or AskConfig()

    def ask(
        self,
        question: str,
        mode: str = "hybrid",
        top_k: int = 3,
        model: str | None = None,
    ) -> AskResult:
        if mode not in MODES:
            raise ValueError(f"mode inconnu : {mode!r} (attendu : {MODES})")
        if not question or not question.strip():
            raise ValueError("question vide")
        # Politique générique « local uniquement » : le modèle
        # demandé doit figurer dans les modèles réels de l'Ollama local
        # (`/api/tags`, `:cloud` filtrés) — aucun nom codé en dur.
        available = local_llm.list_local_models(
            self.search.client, self.config.ollama_url
        )
        model = local_llm.validate_model(model or self.config.model, available)

        t0 = time.monotonic()
        result = self.search.search(question, mode=mode, top_k=top_k)
        retrieval_ms = int((time.monotonic() - t0) * 1000)

        passages = [local_llm.passage_from_hit(h) for h in result.results]
        t1 = time.monotonic()
        llm = local_llm.generate_answer(
            self.search.client,
            question,
            passages,
            model=model,
            ollama_url=self.config.ollama_url,
        )
        generation_ms = int((time.monotonic() - t1) * 1000)

        sources = [
            Source(
                rank=h.rank,
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                circulaire_num=h.circulaire_num,
                article_num=h.article_num,
                page=h.page,
                score=h.score,
            )
            for h in result.results
        ]
        ask_result = AskResult(
            question=question,
            mode=mode,
            model=llm.model,
            refused=llm.refused,
            answer=llm.answer,
            sources=sources,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            latency_ms=retrieval_ms + generation_ms,
        )
        self._audit(ask_result)
        return ask_result

    # -- audit ---------------------------------------------

    def _audit(self, result: AskResult) -> None:
        """Ajoute la ligne d'audit + purge des entrées plus vieilles que la rétention."""
        log_path: Path = self.config.log_path
        log_path.parent.mkdir(parents=True, exist_ok=True)
        entry: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "question": result.question,
            "mode": result.mode,
            "retrieved_chunks": [s.chunk_id for s in result.sources],
            "answer": result.answer,
            "latency_ms": result.latency_ms,
            "model": result.model,
            "refused": result.refused,
        }
        existing: list[str] = []
        if log_path.exists():
            existing = log_path.read_text(encoding="utf-8").splitlines()
        kept = purge_expired_lines(
            existing, datetime.now(timezone.utc), self.config.retention_days
        )
        kept.append(json.dumps(entry, ensure_ascii=False))
        log_path.write_text("".join(line + "\n" for line in kept), encoding="utf-8")
