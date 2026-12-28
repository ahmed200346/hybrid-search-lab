"""Métriques d'évaluation — HybridSearch Lab.

Module PUR (aucune I/O, aucun service) implémentant les formules figées du
protocole d'évaluation :

- **Recall@k**  = |relevant ∩ top-k| / |relevant|
  `relevant` = chunk_ids de la vérité terrain (convention projet : les
  chunks notés 2 « réponse directe », champ `relevant_chunks` du
  ground truth gelé `eval/v1.2`).

- **NDCG@k**   = DCG@k / IDCG@k avec **gains linéaires** (le protocole
  impose « gains = relevance_scores (0/1/2) », pas de gain exponentiel) :

      DCG@k  = somme_{i=1..k}  rel(retrieved[i]) / log2(i + 1)
      IDCG@k = même somme sur l'ordre idéal (scores décroissants)

  ex. du protocole : relevant={1:2, 2:1, 3:0}, retrieved=[1,2,3,4,5]
  -> DCG = 2/log2(2) + 1/log2(3) + 0 = 2.63, IDCG identique -> NDCG = 1.0.

Métriques complémentaires (additif, Phase 9 — formules gelées inchangées) :

- **Precision@k** = |relevant ∩ top-k| / k ; ensemble `relevant` vide -> 0.0
- **MRR@k**       = 1 / rang du premier résultat pertinent dans le top-k ;
  aucun pertinent -> 0.0
- **Hit Rate@k**  = 1 si >= 1 résultat pertinent dans le top-k, sinon 0 ;
  ensemble `relevant` vide -> 0.0
- **Courbes**     : `recall_curve` / `ndcg_curve` pour k ∈ {1, 3, 5, 10}
  (profondeur de retrieval)

Conventions des cas limites (documentées, testées) :
- ensemble `relevant` vide -> Recall = 0.0 (cas dégénéré, absent du jeu gelé) ;
- tous les scores 0 (ou aucun chunk noté récupéré) -> IDCG = 0 -> NDCG = 0.0 ;
- `retrieved` plus court que k : la somme s'arrête à la liste disponible ;
- ids inconnus des scores : gain 0 ; doublons dans `retrieved` : seule la
  première occurrence compte (dédoublonnage préserve l'ordre).

Usage:
    from metrics import recall_at_k, ndcg_at_k
    recall_at_k({"c1", "c2"}, ["c1", "x", "c2"], k=5)        # -> 1.0
    ndcg_at_k({"c1": 2, "c2": 1}, ["c2", "c1"], k=5)         # -> ~0.86
    precision_at_k({"c1", "c2"}, ["c1", "x", "c2"], k=5)     # -> 0.4
    mrr_at_k({"c2"}, ["c1", "c2", "c3"], k=5)                 # -> 0.5
    hit_rate_at_k({"c2"}, ["c1", "c3", "c4"], k=5)            # -> 0.0
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _clean_retrieved(retrieved: Iterable[str]) -> list[str]:
    """Dédoublonnage en préservant l'ordre (seule la 1re occurrence compte)."""
    seen: set[str] = set()
    out: list[str] = []
    for chunk_id in retrieved:
        if chunk_id not in seen:
            seen.add(chunk_id)
            out.append(chunk_id)
    return out


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError(f"k doit être >= 1, reçu : {k}")


def recall_at_k(relevant: Iterable[str], retrieved: Iterable[str], k: int = 5) -> float:
    """|relevant ∩ top-k| / |relevant| — ensemble vide -> 0.0 (cas dégénéré)."""
    _check_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top_k = set(_clean_retrieved(retrieved)[:k])
    return len(relevant_set & top_k) / len(relevant_set)


def dcg_at_k(
    relevance_scores: Mapping[str, float], retrieved: Sequence[str], k: int = 5
) -> float:
    """DCG@k à gains linéaires : somme rel_i / log2(i+1) sur les k premiers."""
    _check_k(k)
    cleaned = _clean_retrieved(retrieved)[:k]
    total = 0.0
    for position, chunk_id in enumerate(cleaned, start=1):
        gain = float(relevance_scores.get(chunk_id, 0))
        if gain > 0:
            total += gain / math.log2(position + 1)
    return total


def ndcg_at_k(
    relevance_scores: Mapping[str, float], retrieved: Sequence[str], k: int = 5
) -> float:
    """NDCG@k = DCG@k / IDCG@k (ordre idéal = scores décroissants, k premiers).

    IDCG = 0 (aucun gain disponible) -> NDCG = 0.0.
    """
    _check_k(k)
    dcg = dcg_at_k(relevance_scores, retrieved, k)
    ideal = sorted(relevance_scores.values(), reverse=True)[:k]
    idcg = sum(
        float(g) / math.log2(i + 1)
        for i, g in enumerate(ideal, start=1)
        if float(g) > 0
    )
    if idcg == 0:
        return 0.0
    return dcg / idcg


def precision_at_k(
    relevant: Iterable[str], retrieved: Iterable[str], k: int = 5
) -> float:
    """|relevant ∩ top-k| / k — ensemble `relevant` vide -> 0.0 (dégénéré)."""
    _check_k(k)
    relevant_set = set(relevant)
    if not relevant_set:
        return 0.0
    top_k = set(_clean_retrieved(retrieved)[:k])
    return len(relevant_set & top_k) / k


def mrr_at_k(relevant: Iterable[str], retrieved: Iterable[str], k: int = 5) -> float:
    """1 / rang du premier résultat pertinent dans le top-k ; aucun -> 0.0."""
    _check_k(k)
    relevant_set = set(relevant)
    for position, chunk_id in enumerate(_clean_retrieved(retrieved)[:k], start=1):
        if chunk_id in relevant_set:
            return 1.0 / position
    return 0.0


def hit_rate_at_k(
    relevant: Iterable[str], retrieved: Iterable[str], k: int = 5
) -> float:
    """1 si >= 1 résultat pertinent dans le top-k, sinon 0 ; `relevant` vide -> 0.0."""
    _check_k(k)
    relevant_set = set(relevant)
    return float(
        any(chunk_id in relevant_set for chunk_id in _clean_retrieved(retrieved)[:k])
    )


def recall_curve(
    relevant: Iterable[str],
    retrieved: Iterable[str],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, float]:
    """Recall@k pour plusieurs valeurs de k (profondeur de retrieval)."""
    return {k: recall_at_k(relevant, retrieved, k=k) for k in ks}


def ndcg_curve(
    relevance_scores: Mapping[str, float],
    retrieved: Sequence[str],
    ks: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[int, float]:
    """NDCG@k pour plusieurs valeurs de k (profondeur de retrieval)."""
    return {k: ndcg_at_k(relevance_scores, retrieved, k=k) for k in ks}


@dataclass(frozen=True)
class QuestionMetrics:
    """Métriques d'une question du jeu gelé (format `eval/ground_truth.jsonl`)."""

    id: str
    recall: float
    ndcg: float


def evaluate_question(
    ground_truth: Mapping[str, Any],
    retrieved: Sequence[str],
    k: int = 5,
) -> QuestionMetrics:
    """Métriques d'une entrée du ground truth vs une liste de chunk_ids récupérés.

    `ground_truth` : ligne du fichier gelé (clés `id`, `relevant_chunks`,
    `relevance_scores`). Recall sur `relevant_chunks` (chunks notés 2),
    NDCG sur `relevance_scores` (gains 0/1/2).
    """
    qid = str(ground_truth["id"])
    relevant = [str(c) for c in ground_truth.get("relevant_chunks") or []]
    raw_scores: Mapping[str, Any] = ground_truth.get("relevance_scores") or {}
    scores = {str(cid): float(s) for cid, s in raw_scores.items()}
    return QuestionMetrics(
        id=qid,
        recall=recall_at_k(relevant, retrieved, k),
        ndcg=ndcg_at_k(scores, retrieved, k),
    )
