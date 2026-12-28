"""Métriques de retrieval PAR réponse — juge LLM + embeddings — HybridSearch Lab.

Pour les questions HORS jeu gelé (Recall@5 / NDCG@5 / Precision@5 / MRR@5 /
Hit Rate@5 exigent une vérité terrain HUMAINE complète — protocole gelé :
triple vérification + gel avant métriques), ce module fournit des métriques
de retrieval **à la demande**, jugées par :

- le **juge LLM local** (défaut `qwen3.5:9b` — même juge que RAGAS, override
  `HSL_RAGAS_JUDGE_MODEL`) : verdict de pertinence par chunk (0 = non,
  1 = partiel, 2 = entièrement), en JSON **contraint par grammaire**
  (`format="json"` d'Ollama — conformité structurelle garantie) ;
- les **embeddings bge-m3** : similarité cosinus question ↔ chunk (signal
  complémentaire normalisé).

Métriques calculées, toutes **normalisées [0, 1]** : `precision_at_k`,
`hit_rate_at_k`, `mrr_at_k`, `ndcg_at_k` (gains gradés 2^rel−1),
`similarity_mean` / `similarity_max`.

**Recall@k NON calculé** : il exige le nombre TOTAL de chunks pertinents du
corpus (GT complète) qu'aucun juge ne peut honnêtement connaître depuis le
top-k seul — omission consignée dans le résultat, jamais imputée.

Chaîne (même discipline que `/evaluate-answer`) :
1. `release_generation_models(keep=[juge, embeddings])` — libère la VRAM ;
2. embeddings en BATCH (`POST /api/embed`) → cosinus ;
3. juge (`POST /api/chat`, `format="json"`, `think=false`, temp 0,
   timeout 600 s) → verdicts par chunk ;
4. formules pures (testables sans Ollama) → métriques.

Échec honnête : JSON/verdicts invalides → retry unique (service) puis null
avec erreur explicite (jamais d'imputation).

Usage (couché par `backend/api/main.py`) :
    result = RetrievalJudgeService().evaluate(question, chunk_ids)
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

import httpx

_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHUNKS = _ROOT / "data" / "processed" / "chunks.jsonl"

if str(_ROOT / "backend" / "generation") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "generation"))

from answer_metrics import RAGAS_JUDGE_MODEL_DEFAULT  # noqa: E402
from ollama_model_manager import release_generation_models  # noqa: E402


# --------------------------------------------------------------------------
# Formules pures (unit-testables sans Ollama) — métriques normalisées [0, 1]
# --------------------------------------------------------------------------


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Similarité cosinus ( embeddings bge-m3) — 0 si vecteur nul."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def precision_at_k(verdicts: Sequence["ChunkVerdict"]) -> float:
    """Fraction des chunks récupérés jugés pertinents (relevance ≥ 1). [0,1]"""
    if not verdicts:
        return 0.0
    return sum(1 for v in verdicts if v.relevance >= 1) / len(verdicts)


def hit_rate_at_k(verdicts: Sequence["ChunkVerdict"]) -> float:
    """1.0 si au moins un chunk pertinent, sinon 0.0. [0,1]"""
    return 1.0 if any(v.relevance >= 1 for v in verdicts) else 0.0


def mrr_at_k(verdicts: Sequence["ChunkVerdict"]) -> float:
    """Rang réciproque du premier chunk pertinent (rel ≥ 1). [0,1]"""
    for v in sorted(verdicts, key=lambda x: x.rank):
        if v.relevance >= 1:
            return 1.0 / v.rank
    return 0.0


def ndcg_at_k(verdicts: Sequence["ChunkVerdict"]) -> float:
    """DCG normalisé — gains gradés 2^rel − 1 (rel ∈ {0,1,2}), idéal trié.

    Si aucun chunk pertinent (IDCG nul) → 0.0 (convention, pas d'imputation).
    """
    ranked = sorted(verdicts, key=lambda x: x.rank)
    dcg = sum((2**v.relevance - 1) / math.log2(i + 2) for i, v in enumerate(ranked))
    ideal = sorted((v.relevance for v in verdicts), reverse=True)
    idcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


# --------------------------------------------------------------------------
# Structures
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkVerdict:
    """Verdict du juge LLM pour UN chunk récupéré (+ similarité embeddings)."""

    rank: int
    chunk_id: str
    relevance: int  # 0 = non pertinent, 1 = partiel, 2 = entièrement
    reason: str = ""
    similarity: float | None = None  # cosinus bge-m3 (question ↔ chunk)


@dataclass(frozen=True)
class RetrievalJudgeResult:
    n_chunks: int
    precision_at_k: float | None
    hit_rate_at_k: float | None
    mrr_at_k: float | None
    ndcg_at_k: float | None
    similarity_mean: float | None
    similarity_max: float | None
    judge_model: str
    embeddings_model: str
    duration_s: float
    verdicts: list[ChunkVerdict]
    error: str = ""


# Runner : (question, contextes, chunk_ids) -> (verdicts | None, erreur).
Runner = Callable[
    [str, Sequence[str], Sequence[str]],
    tuple[list[ChunkVerdict] | None, str],
]


# --------------------------------------------------------------------------
# Runner réel (Ollama local — testable via MockTransport + client injecté)
# --------------------------------------------------------------------------


def default_runner(
    question: str,
    contexts: Sequence[str],
    chunk_ids: Sequence[str],
    judge_model: str | None = None,
    embeddings_model: str = "bge-m3",
    ollama_url: str = "http://localhost:11434",
    timeout: float = 600.0,
    client: httpx.Client | None = None,
) -> tuple[list[ChunkVerdict] | None, str]:
    """Chaîne complète : VRAM → embeddings batch → juge LLM (format=json).

    Retourne ``(verdicts, "")`` en succès, ``(None, erreur)`` en échec — le
    retry unique est géré par le service. ``client`` injectable en test.
    """
    judge = (
        judge_model
        or os.environ.get("HSL_RAGAS_JUDGE_MODEL")
        or RAGAS_JUDGE_MODEL_DEFAULT
    )
    # Libère la VRAM du modèle de chat (même discipline que /evaluate-answer)
    release_generation_models(keep=[judge, embeddings_model])

    def _run(c: httpx.Client) -> tuple[list[ChunkVerdict] | None, str]:
        # 1. Embeddings EN BATCH : question + chunks (bge-m3)
        r = c.post(
            f"{ollama_url}/api/embed",
            json={"model": embeddings_model, "input": [question, *contexts]},
        )
        r.raise_for_status()
        embs = r.json().get("embeddings")
        if not isinstance(embs, list) or len(embs) != len(contexts) + 1:
            return None, "embeddings : comptage inattendu"
        sims = [cosine(embs[0], embs[i + 1]) for i in range(len(contexts))]

        # 2. Juge LLM — format="json" (grammaire → JSON valide garanti),
        #    think=false (pas de déroutage « thinking »), temp 0.
        chunks_block = "\n\n".join(
            f"[Chunk {i + 1}] ({chunk_ids[i]})\n{text}"
            for i, text in enumerate(contexts)
        )
        prompt = (
            "Tu es un juge évaluateur de retrieval (recherche d'information).\n"
            f"Question : {question}\n\n"
            "Chunks récupérés :\n\n"
            f"{chunks_block}\n\n"
            "Pour CHAQUE chunk, juge sa pertinence pour répondre à la question :\n"
            "- 0 = non pertinent (aucune information utile)\n"
            "- 1 = partiellement pertinent (information partielle ou indirecte)\n"
            "- 2 = entièrement pertinent (contient l'information demandée)\n"
            "Réponds UNIQUEMENT avec un JSON valide de la forme "
            '{"verdicts": [{"rank": 1, "relevance": 0, "reason": "justification '
            'brève"}, ...]} avec UNE entrée par chunk (rank = numéro du chunk).'
        )
        r = c.post(
            f"{ollama_url}/api/chat",
            json={
                "model": judge,
                "messages": [{"role": "user", "content": prompt}],
                "stream": False,
                "think": False,
                "format": "json",
                "options": {"temperature": 0, "num_predict": 2048},
            },
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        try:
            data = json.loads(content)
        except json.JSONDecodeError:
            return None, "juge : JSON invalide"
        raw = data.get("verdicts")
        if not isinstance(raw, list) or not raw:
            return None, "juge : verdicts absents ou vides"
        by_rank: dict[int, tuple[int, str]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            try:
                rank = int(item["rank"])
                rel = int(item.get("relevance", 0))
            except (KeyError, TypeError, ValueError):
                continue
            by_rank[rank] = (
                rel if rel in (0, 1, 2) else 0,
                str(item.get("reason", ""))[:200],
            )
        verdicts: list[ChunkVerdict] = []
        for i, cid in enumerate(chunk_ids):
            rel, reason = by_rank.get(i + 1, (0, "juge : pas de verdict pour ce rank"))
            verdicts.append(
                ChunkVerdict(
                    rank=i + 1,
                    chunk_id=cid,
                    relevance=rel,
                    reason=reason,
                    similarity=round(sims[i], 4),
                )
            )
        return verdicts, ""

    owned = client is None
    c = client or httpx.Client(timeout=timeout)
    try:
        return _run(c)
    except httpx.HTTPError as exc:
        return None, f"ollama en échec : {type(exc).__name__}"
    except (KeyError, ValueError, TypeError) as exc:
        return None, f"réponse ollama inattendue : {type(exc).__name__}"
    finally:
        if owned:
            c.close()


# --------------------------------------------------------------------------
# Service (runner + chunks injectables — testable sans Ollama)
# --------------------------------------------------------------------------


class RetrievalJudgeService:
    """Métriques de retrieval jugées — runner/chunks/juge injectables."""

    def __init__(
        self,
        runner: Runner | None = None,
        chunks_path: Path = DEFAULT_CHUNKS,
        judge_model: str | None = None,
        embeddings_model: str = "bge-m3",
    ) -> None:
        self.runner: Runner = runner if runner is not None else default_runner
        self.chunks_path = chunks_path
        # `str` garanti (or-chain) : os.environ.get(key, défaut) est typé
        # `str | None` par mypy — `.get(key) or DÉFAUT` est sans ambiguïté.
        self.judge_model: str = (
            judge_model
            or os.environ.get("HSL_RAGAS_JUDGE_MODEL")
            or RAGAS_JUDGE_MODEL_DEFAULT
        )
        self.embeddings_model = embeddings_model

    def evaluate(self, question: str, chunk_ids: Sequence[str]) -> RetrievalJudgeResult:
        t0 = time.monotonic()

        def _empty(error: str, n: int = 0) -> RetrievalJudgeResult:
            return RetrievalJudgeResult(
                n,
                None,
                None,
                None,
                None,
                None,
                None,
                self.judge_model,
                self.embeddings_model,
                round(time.monotonic() - t0, 2),
                [],
                error,
            )

        if not chunk_ids:
            return _empty("aucune source fournie (réfusion probable — non évaluée)")

        texts = load_chunk_texts(self.chunks_path)
        pairs = [(cid, texts[cid]) for cid in chunk_ids if cid in texts]
        missing = [cid for cid in chunk_ids if cid not in texts]
        if not pairs:
            return _empty(
                f"aucun contexte disponible (ids inconnus : {', '.join(missing)})"
            )
        contexts = [t for _, t in pairs]
        ids = [c for c, _ in pairs]
        note_missing = f"ids inconnus ignorés : {', '.join(missing)}" if missing else ""

        verdicts, error = self.runner(question, contexts, ids)
        if verdicts is None:
            # Retry unique (même protocole que /evaluate-answer), puis null honnête.
            verdicts2, error2 = self.runner(question, contexts, ids)
            if verdicts2 is not None:
                verdicts = verdicts2
                error = note_missing or "premier appel échoué — retry OK"
            else:
                error = f"{error} ; retry échoué : {error2}"
                if note_missing:
                    error = f"{error} ; {note_missing}"
                return _empty(error, len(contexts))

        sims = [v.similarity for v in verdicts if v.similarity is not None]
        final_error = note_missing if (not error and note_missing) else error
        return RetrievalJudgeResult(
            n_chunks=len(contexts),
            precision_at_k=round(precision_at_k(verdicts), 4),
            hit_rate_at_k=hit_rate_at_k(verdicts),
            mrr_at_k=round(mrr_at_k(verdicts), 4),
            ndcg_at_k=round(ndcg_at_k(verdicts), 4),
            similarity_mean=round(sum(sims) / len(sims), 4) if sims else None,
            similarity_max=round(max(sims), 4) if sims else None,
            judge_model=self.judge_model,
            embeddings_model=self.embeddings_model,
            duration_s=round(time.monotonic() - t0, 2),
            verdicts=verdicts,
            error=final_error,
        )


def load_chunk_texts(chunks_path: Path = DEFAULT_CHUNKS) -> dict[str, str]:
    return {
        c["chunk_id"]: c["text"]
        for c in (
            json.loads(line)
            for line in Path(chunks_path).read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }
