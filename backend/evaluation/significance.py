"""Significativité statistique — HybridSearch Lab.

Implémente le protocole statistique (non négociable) :

- **IC 95 % Recall/NDCG** : bootstrap 1000 rééchantillonnages AU NIVEAU
  QUESTIONS (`scipy.stats.bootstrap`, statistic = moyenne, seed fixe pour la
  reproductibilité) ;
- **Hybrid vs Best Single** : test **Wilcoxon signed-rank** paired par
  question (`scipy.stats.wilcoxon`), seuil de significativité p < 0.05.

Module PUR (aucune I/O) : il reçoit des listes de scores par question — le
runner des tableaux finaux les lit depuis `results_detailed*.csv`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

N_BOOTSTRAP = 1000
DEFAULT_SEED = 42
ALPHA = 0.05


@dataclass(frozen=True)
class WilcoxonResult:
    metric: str
    mode_a: str
    mode_b: str
    n_pairs: int
    stat: float | None
    p_value: float | None
    significant: bool | None  # None = test non applicable (toutes différences nulles…)
    note: str = ""


def bootstrap_mean_ci(
    values: Sequence[float],
    n_resamples: int = N_BOOTSTRAP,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> tuple[float, float, float]:
    """IC (basse, haute) + moyenne de `values` par bootstrap au niveau question.

    n < 2 -> IC dégénéré (moyenne, moyenne) : un IC n'a pas de sens sur 1 point.
    """
    arr = np.asarray([float(v) for v in values], dtype=float)
    if arr.size == 0:
        raise ValueError("bootstrap_mean_ci : liste vide")
    mean = float(arr.mean())
    if arr.size < 2:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    res = stats.bootstrap(
        (arr,),
        np.mean,
        vectorized=False,
        n_resamples=n_resamples,
        confidence_level=confidence,
        random_state=rng,
        method="percentile",
    )
    low, high = (float(x) for x in res.confidence_interval)
    return low, high, mean


def wilcoxon_paired(
    values_a: Sequence[float],
    values_b: Sequence[float],
    metric: str,
    mode_a: str,
    mode_b: str,
) -> WilcoxonResult:
    """Wilcoxon signed-rank paired (même question pour chaque paire).

    Cas dégénérés gérés sans exception : longueurs différentes -> note ;
    toutes les différences nulles -> p = 1.0, non significatif (note).
    """
    if len(values_a) != len(values_b):
        return WilcoxonResult(
            metric,
            mode_a,
            mode_b,
            min(len(values_a), len(values_b)),
            None,
            None,
            None,
            "longueurs différentes — test non applicable",
        )
    diffs = np.asarray(
        [float(a) - float(b) for a, b in zip(values_a, values_b)], dtype=float
    )
    n = int(diffs.size)
    if n == 0:
        return WilcoxonResult(
            metric,
            mode_a,
            mode_b,
            0,
            None,
            None,
            None,
            "aucune paire — test non applicable",
        )
    if np.all(diffs == 0):
        return WilcoxonResult(
            metric,
            mode_a,
            mode_b,
            n,
            0.0,
            1.0,
            False,
            "toutes différences nulles — équivariance observée, non significatif",
        )
    try:
        res = stats.wilcoxon(diffs)  # alternative two-sided par défaut
        stat = float(res.statistic)
        p = float(res.pvalue)
        if np.isnan(p):
            return WilcoxonResult(
                metric,
                mode_a,
                mode_b,
                n,
                stat,
                None,
                None,
                "p-value NaN (échantillon trop petit ou dégénéré)",
            )
        return WilcoxonResult(metric, mode_a, mode_b, n, stat, p, bool(p < ALPHA))
    except ValueError as exc:
        return WilcoxonResult(
            metric, mode_a, mode_b, n, None, None, None, f"test non applicable : {exc}"
        )


def best_single_mode(
    modes_scores: dict[str, float], reference_modes: Sequence[str]
) -> str:
    """Meilleur mode « single » selon une métrique de référence (clé du dict
    `modes_scores` = mode -> score). Exclut implicitement l'hybride si absent
    de la référence fournie par l'appelant."""
    best = max(reference_modes, key=lambda m: modes_scores.get(m, float("-inf")))
    return best
