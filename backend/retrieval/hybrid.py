"""Fusion hybride RRF — HybridSearch Lab.

Fusionne plusieurs classements (dense Qdrant + sparse BM25) en un
seul classement par Reciprocal Rank Fusion :

    score(doc) = somme_i  w_i / (k + rang_i(doc))

- rangs **1-based** (le 1er de chaque liste reçoit 1/(k+1)) ;
- `k` (défaut 60, valeur classique de l'article RRF) amortit les rangs bas ;
- **variante pondérée** : `weights[i]` pondère la liste i (défaut 1.0 partout) ;
- un même id répété dans une même liste ne compte qu'à son premier rang ;
- départage déterministe des égalités : score décroissant, puis meilleur
  rang, puis ordre de première apparition.

Module pur (aucune I/O, aucun log) : il consomme des listes d'`chunk_id`
déjà classées — l'orchestration dense+sparse de la requête et l'endpoint
`/search` relèvent du service de recherche, la pondération de l'évaluation.

Usage:
    python -m pytest tests/unit/test_hybrid.py -q
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_K = 60


@dataclass(frozen=True)
class FusedHit:
    """Un chunk fusionné : score RRF + ses rangs par liste source (None si absent)."""

    chunk_id: str
    score: float
    ranks: tuple[int | None, ...]


def _validate_params(
    k: float, weights: Sequence[float] | None, n_rankings: int
) -> list[float]:
    if not math.isfinite(k) or k < 0:
        raise ValueError(f"k doit être un réel >= 0, reçu : {k}")
    if weights is None:
        return [1.0] * n_rankings
    if len(weights) != n_rankings:
        raise ValueError(
            f"weights ({len(weights)}) doit avoir la même longueur que les classements ({n_rankings})"
        )
    checked: list[float] = []
    for w in weights:
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"poids invalide (réel >= 0 attendu) : {w}")
        checked.append(float(w))
    return checked


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    k: float = DEFAULT_K,
    weights: Sequence[float] | None = None,
) -> list[FusedHit]:
    """Fusion RRF pondérable de classements d'ids, triée (score, rang, apparition)."""
    ws = _validate_params(k, weights, len(rankings))
    # chunk_id -> [score, ranks list, best_rank, first_seen_order]
    acc: dict[str, list[Any]] = {}
    order_counter = 0
    for idx, ranking in enumerate(rankings):
        seen_in_ranking: set[str] = set()
        for pos, chunk_id in enumerate(ranking):
            rank = pos + 1  # 1-based
            if chunk_id in seen_in_ranking:
                continue  # doublon intra-liste : seul le 1er rang compte
            seen_in_ranking.add(chunk_id)
            entry = acc.get(chunk_id)
            if entry is None:
                entry = [0.0, [None] * len(rankings), rank, order_counter]
                acc[chunk_id] = entry
                order_counter += 1
            entry[0] += ws[idx] / (k + rank)
            entry[1][idx] = rank
            if rank < entry[2]:
                entry[2] = rank

    fused = [
        FusedHit(chunk_id=cid, score=float(score), ranks=tuple(ranks))
        for cid, (score, ranks, _best, _order) in acc.items()
    ]
    return sorted(
        fused,
        key=lambda h: (
            -h.score,
            min(r for r in h.ranks if r is not None),
            acc[h.chunk_id][3],
        ),
    )


def _item_id(item: Any) -> str:
    """Normalise un item de classement : id seul ou tuple (id, score)."""
    if isinstance(item, (tuple, list)):
        return str(item[0])
    return str(item)


def rrf_fuse(
    rankings: Sequence[Sequence[Any]], k: float = DEFAULT_K
) -> list[tuple[str, float]]:
    """Alias simple (listes de tuples (id, score) acceptées) -> [(chunk_id, score)]."""
    id_rankings = [[_item_id(item) for item in ranking] for ranking in rankings]
    return [(h.chunk_id, h.score) for h in reciprocal_rank_fusion(id_rankings, k=k)]


def fuse_two(
    dense_ids: Sequence[str],
    sparse_ids: Sequence[str],
    k: float = DEFAULT_K,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
) -> list[FusedHit]:
    """Raccourci deux modes (dense Qdrant + sparse BM25) pour l'endpoint 4.2."""
    return reciprocal_rank_fusion(
        [dense_ids, sparse_ids], k=k, weights=[dense_weight, sparse_weight]
    )
