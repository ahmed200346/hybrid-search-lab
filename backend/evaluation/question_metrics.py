"""Métriques de retrieval PAR question pour le Chat RAG — HybridSearch Lab.

Si une question correspond (normalisation conservatrice, pas de fuzzy) à une
question du jeu gelé (`eval/v1.2`) ou du set de validation B, rejoue le
retrieval en k=5 (FIGÉ par le protocole d'évaluation) via une fonction de
recherche injectée et calcule Recall@5 / NDCG@5 avec
`metrics.evaluate_question` — de vraies métriques par question, pas des
moyennes système.

Aucun artefact écrit sur disque : les deux vérités terrain sont lues en
lecture seule (jeu gelé intact). Normalisation honnête : casefold, NFC,
espaces unifiés, apostrophes typographiques, ponctuation finale retirée —
toute autre variante = pas de correspondance (« hors jeu »).

Usage (couché par `backend/api/main.py`) :
    result = QuestionMetricsService(search_fn).run("À quelle heure… ?", mode="hybrid")
"""

from __future__ import annotations

import sys
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "evaluation") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))

import metrics  # noqa: E402
from metrics import hit_rate_at_k, mrr_at_k, precision_at_k  # noqa: E402
from evaluate_service import (  # noqa: E402
    DEFAULT_GT,
    DEFAULT_GT_SET_B,
    K,
    load_questions,
)

# Fonction de recherche : (question, mode, top_k) -> chunk_ids ordonnés.
SearchFn = Callable[[str, str, int], list[str]]


def normalize_question(text: str) -> str:
    """Normalisation conservatrice pour la correspondance au jeu (pas de fuzzy)."""
    folded = unicodedata.normalize("NFC", text).casefold()
    folded = folded.replace("’", "'").replace("ʼ", "'")
    folded = " ".join(folded.split())
    return folded.rstrip(" ?!.")


@dataclass(frozen=True)
class QuestionMatch:
    question_id: str
    source_set: str
    category: str
    relevant_chunks: list[str]
    relevance_scores: dict[str, int]


@dataclass(frozen=True)
class QuestionMetricsResult:
    matched: bool
    question_id: str | None = None
    source_set: str | None = None
    category: str | None = None
    mode: str = "hybrid"
    k: int = K
    recall_at_5: float | None = None
    ndcg_at_5: float | None = None
    precision_at_5: float | None = None
    mrr_at_5: float | None = None
    hit_rate_at_5: float | None = None
    relevant_chunks: list[str] | None = None
    retrieved_chunk_ids: list[str] | None = None
    duration_s: float = 0.0


class QuestionMetricsService:
    """search_fn injectée (même pattern que EvaluateService — testable sans index)."""

    def __init__(
        self,
        search_fn: SearchFn,
        gt_paths: Sequence[tuple[str, Path]] | None = None,
        max_retries: int = 3,
        retry_sleep: float = 5.0,
    ) -> None:
        self.search_fn = search_fn
        self.gt_paths: tuple[tuple[str, Path], ...] = (
            tuple(gt_paths)
            if gt_paths is not None
            else (
                ("frozen", DEFAULT_GT),
                ("validation_b", DEFAULT_GT_SET_B),
            )
        )
        self.max_retries = max_retries
        self.retry_sleep = retry_sleep
        self._index: dict[str, QuestionMatch] | None = None

    def _build_index(self) -> dict[str, QuestionMatch]:
        index: dict[str, QuestionMatch] = {}
        for source, path in self.gt_paths:
            for row in load_questions(path):
                key = normalize_question(str(row["question"]))
                index.setdefault(
                    key,
                    QuestionMatch(
                        question_id=str(row["id"]),
                        source_set=source,
                        category=str(row["category"]),
                        relevant_chunks=[
                            str(c) for c in row.get("relevant_chunks") or []
                        ],
                        relevance_scores={
                            str(cid): int(score)
                            for cid, score in dict(
                                row.get("relevance_scores") or {}
                            ).items()
                        },
                    ),
                )
        return index

    def match(self, question: str) -> QuestionMatch | None:
        if self._index is None:
            self._index = self._build_index()
        return self._index.get(normalize_question(question))

    def _search_with_retry(self, question: str, mode: str) -> list[str]:
        last: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return self.search_fn(question, mode, K)
            except Exception as exc:  # 500 transitoire Ollama (bascule modèles)
                last = exc
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_sleep)
        raise RuntimeError(f"recherche en échec après retries ({mode}) : {last}")

    def run(self, question: str, mode: str = "hybrid") -> QuestionMetricsResult:
        """Métriques réelles si correspondance au jeu, sinon matched=False."""
        match = self.match(question)
        if match is None:
            return QuestionMetricsResult(matched=False, mode=mode)
        t0 = time.monotonic()
        retrieved = self._search_with_retry(question, mode)
        gt_row: dict[str, Any] = {
            "id": match.question_id,
            "question": question,
            "category": match.category,
            "relevant_chunks": match.relevant_chunks,
            "relevance_scores": match.relevance_scores,
        }
        m = metrics.evaluate_question(gt_row, retrieved, k=K)
        relevant_chunks_list = [str(c) for c in match.relevant_chunks]
        return QuestionMetricsResult(
            matched=True,
            question_id=match.question_id,
            source_set=match.source_set,
            category=match.category,
            mode=mode,
            k=K,
            recall_at_5=round(m.recall, 4),
            ndcg_at_5=round(m.ndcg, 4),
            precision_at_5=round(
                precision_at_k(relevant_chunks_list, retrieved, k=K), 4
            ),
            mrr_at_5=round(mrr_at_k(relevant_chunks_list, retrieved, k=K), 4),
            hit_rate_at_5=round(hit_rate_at_k(relevant_chunks_list, retrieved, k=K), 4),
            relevant_chunks=match.relevant_chunks,
            retrieved_chunk_ids=list(retrieved),
            duration_s=round(time.monotonic() - t0, 2),
        )
