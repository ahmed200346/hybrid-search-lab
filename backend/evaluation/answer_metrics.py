"""Métriques RAGAS PAR réponse (à la demande) — HybridSearch Lab.

Calcule faithfulness + answer_relevancy (ragas 0.4.4, judge local qwen3:8b,
embeddings bge-m3 via langchain-ollama — 100 % local, zéro télémétrie, zéro
cloud) pour UN triple (question, réponse, contextes) fourni par le frontend
(bouton « Évaluer cette réponse » du Chat RAG).

Coût mesuré du juge local : ~100-380 s par évaluation — d'où le bouton à la
demande (pas automatique à chaque réponse). Les refus stricts ne sont pas
évalués (pas de contexte — cohérent avec le rapport RAGAS qui les exclut).

NaN gérés honnêtement : retry unique puis consignation null avec erreur
explicite (jamais d'imputation) — même mécanique que `ragas_report.py`.

Usage (couché par `backend/api/main.py`) :
    result = AnswerMetricsService().evaluate(question, answer, chunk_ids)
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_CHUNKS = (
    Path(__file__).resolve().parents[2] / "data" / "processed" / "chunks.jsonl"
)

# Runner : (question, réponse, contextes) -> (faithfulness, relevancy, notes).
Runner = Callable[[str, str, list[str]], tuple[float | None, float | None, list[str]]]


@dataclass(frozen=True)
class AnswerMetricsResult:
    faithfulness: float | None
    answer_relevancy: float | None
    n_contexts: int
    duration_s: float
    error: str = ""


def load_chunk_texts(chunks_path: Path = DEFAULT_CHUNKS) -> dict[str, str]:
    return {
        c["chunk_id"]: c["text"]
        for c in (
            json.loads(line)
            for line in Path(chunks_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def default_runner(
    question: str,
    answer: str,
    contexts: list[str],
    judge_model: str = "qwen3:8b",
    embeddings_model: str = "bge-m3",
    ollama_url: str = "http://localhost:11434",
) -> tuple[float | None, float | None, list[str]]:
    """Chemin canonique ragas 0.4.4 (identique à `ragas_report.py`) :
    singletons `_faithfulness`/`_answer_relevance` + wrappers LangChain
    encapsulés par evaluate(). Imports paresseux (ragas est lourd)."""
    from langchain_ollama import ChatOllama, OllamaEmbeddings

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.evaluation import EvaluationResult
    from ragas.metrics._answer_relevance import answer_relevancy
    from ragas.metrics._faithfulness import faithfulness

    llm = ChatOllama(model=judge_model, base_url=ollama_url, temperature=0)
    embeddings = OllamaEmbeddings(model=embeddings_model, base_url=ollama_url)
    sample = SingleTurnSample(
        user_input=question, response=answer, retrieved_contexts=list(contexts)
    )
    result = evaluate(
        EvaluationDataset([sample]),
        [faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
    )
    if not isinstance(result, EvaluationResult):
        raise RuntimeError(f"ragas a retourné {type(result).__name__}")
    df = result.to_pandas()
    row = df.iloc[0]

    def _clean(name: str) -> float | None:
        if name not in df.columns:
            return None
        value = float(row[name])
        return None if math.isnan(value) else value

    return _clean("faithfulness"), _clean("answer_relevancy"), []


class AnswerMetricsService:
    """runner et chunks_path injectables — testable sans Ollama/ragas."""

    def __init__(
        self,
        runner: Runner | None = None,
        chunks_path: Path = DEFAULT_CHUNKS,
    ) -> None:
        self.runner: Runner = runner if runner is not None else default_runner
        self.chunks_path = chunks_path

    def _contexts(self, chunk_ids: Sequence[str]) -> tuple[list[str], list[str]]:
        texts = load_chunk_texts(self.chunks_path)
        contexts: list[str] = []
        missing: list[str] = []
        for cid in chunk_ids:
            text = texts.get(cid)
            if text is not None:
                contexts.append(text)
            else:
                missing.append(cid)
        return contexts, missing

    def evaluate(
        self, question: str, answer: str, chunk_ids: Sequence[str]
    ) -> AnswerMetricsResult:
        t0 = time.monotonic()
        if not chunk_ids:
            return AnswerMetricsResult(
                None,
                None,
                0,
                round(time.monotonic() - t0, 2),
                "aucune source fournie (réfusion probable — non évaluée)",
            )
        contexts, missing = self._contexts(chunk_ids)
        if not contexts:
            return AnswerMetricsResult(
                None,
                None,
                0,
                round(time.monotonic() - t0, 2),
                f"aucun contexte disponible (ids inconnus : {', '.join(missing)})",
            )
        notes: list[str] = []
        try:
            faith, relev, run_notes = self.runner(question, answer, contexts)
            notes.extend(run_notes)
            if faith is None:
                # NaN ragas = échec interne de la ligne : retry unique puis
                # consignation honnête (jamais d'imputation).
                notes.append("faithfulness NaN — retry")
                faith2, relev2, _ = self.runner(question, answer, contexts)
                if faith2 is not None:
                    faith = faith2
                if relev is None and relev2 is not None:
                    relev = relev2
                if faith is None:
                    notes.append("faithfulness NaN après retry (échec interne ragas)")
        except Exception as exc:
            return AnswerMetricsResult(
                None,
                None,
                len(contexts),
                round(time.monotonic() - t0, 2),
                f"ragas échoué : {type(exc).__name__}",
            )
        return AnswerMetricsResult(
            faith,
            relev,
            len(contexts),
            round(time.monotonic() - t0, 2),
            "; ".join(notes),
        )
