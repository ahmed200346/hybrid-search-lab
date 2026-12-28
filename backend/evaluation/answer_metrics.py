"""Métriques RAGAS PAR réponse (à la demande) — HybridSearch Lab.

Calcule faithfulness + answer_relevancy (ragas 0.4.4, judge local — défaut
qwen3.5:9b avec « thinking » désactivé (`reasoning=False`), embeddings
bge-m3 via langchain-ollama — 100 % local, zéro télémétrie, zéro cloud)
pour UN triple (question, réponse, contextes) fourni par le frontend
(bouton « Évaluer cette réponse » du Chat RAG).

Coût mesuré : ~2-5 min par évaluation avec le juge qwen3.5:9b (A/B mesuré :
faithfulness seule = 147 s) — d'où le bouton à la demande. L'ancien défaut
qwen3.5:2b (~45-90 s) déroutait le JSON structuré de ragas dans ~20-30 %
des appels et jugeait moins fidèlement (0,70 vs 0,875 sur la même entrée).
La VRAM est libérée avant l'évaluation : `release_generation_models`
décharge le modèle de génération du chat s'il diffère du juge pour laisser
la place au juge + embeddings sur GPU limité (8 Go). Les refus stricts ne
sont pas évalués (pas de contexte — cohérent avec le rapport RAGAS qui les
exclut).

NaN gérés honnêtement : retry unique puis consignation null avec erreur
explicite (jamais d'imputation) — même mécanique que `ragas_report.py`.

Usage (couché par `backend/api/main.py`) :
    result = AnswerMetricsService().evaluate(question, answer, chunk_ids)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = _ROOT / "data" / "processed" / "chunks.jsonl"

if str(_ROOT / "backend" / "generation") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "generation"))

from ollama_model_manager import release_generation_models  # noqa: E402


# Runner : (question, réponse, contextes) -> (faithfulness, relevancy, notes).
Runner = Callable[[str, str, list[str]], tuple[float | None, float | None, list[str]]]

# Juge RAGAS par défaut : qwen3.5:9b (classe du juge publié qwen3:8b).
# Rationale mesuré (A/B tâche 10.7k, même entrée) : le 2b — modèle léger
# d'origine — déroutait le JSON structuré de ragas dans ~20-30 % des appels
# (OutputParserException → NaN consigné honnêtement) et scorait plus bas
# (faithfulness 0,70 vs 0,875). Le juge doit être AU MOINS aussi capable que
# le système évalué (génération 9b). VRAM : la libération automatique
# (`release_generation_models`) décharge le modèle de chat s'il diffère du
# juge ; 9b (~6,5 Go) + bge-m3 (~0,8 Go) ≈ 7,2 Go sur 8 Go — si le chat
# utilise déjà le 9b, l'instance est RÉUTILISÉE (elle est dans `keep`).
# Surchargeable via HSL_RAGAS_JUDGE_MODEL (ex. « qwen3.5:2b » pour un
# contrôle rapide ~1 min, échecs de schéma possibles — consignés honnêtement).
RAGAS_JUDGE_MODEL_DEFAULT = "qwen3.5:9b"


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
    judge_model: str | None = None,
    embeddings_model: str = "bge-m3",
    ollama_url: str = "http://localhost:11434",
) -> tuple[float | None, float | None, list[str]]:
    """Chemin canonique ragas 0.4.4 (identique à `ragas_report.py`) :
    singletons `_faithfulness`/`_answer_relevance` + wrappers LangChain
    encapsulés par evaluate(). Imports paresseux (ragas est lourd).

    Le juge RAGAS par défaut est `qwen3.5:9b` (surchargeable via
    `HSL_RAGAS_JUDGE_MODEL`) — classe du juge publié qwen3:8b, fiable sur le
    JSON structuré de ragas ; cohabite avec `bge-m3` (~0,8 Go) sur GPU 8 Go
    grâce à la libération automatique du modèle de chat (~7,2 Go au total).
    """
    from langchain_ollama import ChatOllama, OllamaEmbeddings

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.evaluation import EvaluationResult
    from ragas.executor import RunConfig
    from ragas.metrics._answer_relevance import answer_relevancy
    from ragas.metrics._faithfulness import faithfulness

    if judge_model is None:
        judge_model = os.environ.get("HSL_RAGAS_JUDGE_MODEL", RAGAS_JUDGE_MODEL_DEFAULT)

    # Libère la VRAM avant RAGAS : décharge tout modèle de génération chargé
    # qui n'est ni le juge ni les embeddings (ex. qwen3.5:9b / qwen-16k
    # utilisés dans le chat) — sinon chat + juge + embeddings saturent un
    # GPU limité (8 Go). ragas recharge le juge à la demande (1er appel) ;
    # le modèle de chat rechargera seul au message suivant.
    release_generation_models(keep=[judge_model, embeddings_model])
    # reasoning=False (think=false) : évite le « thinking » long de qwen3.5
    # sur les prompts courts ragas (contenu vide → TimeoutError → NaN).
    # timeout 600 s explicite (client_kwargs → client ollama/httpx) +
    # num_predict 8192 + RunConfig(timeout=1200) (jobs de l'executor ragas,
    # défaut 180 s) : sur réponse longue × juge 9b, faithfulness génère
    # 4 000-5 000 tokens — limites par défaut : appel coupé (~150 s observé,
    # « cancel task » Ollama ×2 tentatives) → NaN à tort.
    # num_ctx=32768 : le stade NLI de faithfulness combine la sortie du
    # générateur d'affirmations + les contextes — prompt MESURÉ 15 219 tokens
    # (ADV-1) : à 16 384, la sortie verdict était TRONQUÉE (`truncated = 1`,
    # JSON invalide → NaN — observé terrain après le fix timeout 600 s).
    # qwen3.5 (hybride SSM+attention) : KV ~272 MiB @16k → ~544 MiB @32k —
    # tient dans le budget 8 Go avec bge-m3 (~7 Go au total).
    # NB mesuré terrain : à 32k ctx le débit passe à ~15 t/s (~26 t/s à 16k)
    # → timeout job executor porté à 1200 s (stade 1 + NLI : 315 s + ~200 s
    # observés sur ADV-1) — l'appel HTTP individuel reste à 600 s.
    llm = ChatOllama(
        model=judge_model,
        base_url=ollama_url,
        temperature=0,
        reasoning=False,
        client_kwargs={"timeout": 600.0},
        num_predict=8192,
        num_ctx=32768,
    )
    embeddings = OllamaEmbeddings(model=embeddings_model, base_url=ollama_url)
    sample = SingleTurnSample(
        user_input=question, response=answer, retrieved_contexts=list(contexts)
    )
    result = evaluate(
        EvaluationDataset([sample]),
        [faithfulness, answer_relevancy],
        llm=llm,
        embeddings=embeddings,
        run_config=RunConfig(timeout=1200),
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
