"""Service d'évaluation `/evaluate` — HybridSearch Lab.

Exécute un jeu de questions (défaut : jeu gelé `eval/v1.2`) sur les modes
dense/sparse/hybrid via une fonction de recherche injectée, calcule
Recall@5 / NDCG@5 par question (`metrics.evaluate_question`, k=5 FIGÉ par
protocole d'évaluation — pas de paramètre k ici), agrège en macro par
mode × catégorie (§2) et produit les livrables §5 :

- `eval/results_detailed.csv` : q_id, category, mode, recall@5, ndcg@5,
  retrieved_chunk_ids (scores PAR question — règle anti-biais §4.4) ;
- `eval/summary_table.md` : tableau mode × catégorie + global.

Le jeu de validation indépendant (set B) est exécutable via `dataset=
"validation_b"` (artefacts suffixés `_setb`) — rôle distinct du jeu gelé.

Retries intégrés sur les erreurs transitoires Ollama (500 lors de bascules
de modèles en mémoire — incident documenté en 5.1).

Usage (couché par `backend/api/main.py`) :
    result = EvaluateService(search_fn).run()
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "evaluation") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))

import metrics  # noqa: E402
from metrics import hit_rate_at_k, mrr_at_k, precision_at_k  # noqa: E402

DEFAULT_GT = _ROOT / "eval" / "ground_truth.jsonl"
DEFAULT_GT_SET_B = _ROOT / "eval" / "validation_set_b" / "ground_truth_b.jsonl"
DEFAULT_CSV = _ROOT / "eval" / "results_detailed.csv"
DEFAULT_CSV_SET_B = _ROOT / "eval" / "results_detailed_setb.csv"
DEFAULT_MD = _ROOT / "eval" / "summary_table.md"
DEFAULT_MD_SET_B = _ROOT / "eval" / "summary_table_setb.md"

K = 5  # figé par le protocole d'évaluation
MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")
# hybrid_rerank requiert le serveur de reranking (llama-server, port 8081,
# conteneur `reranker-bct`) : voir backend/README §3.5 et /health (reranker_error).
DATASETS = ("frozen", "validation_b")

# Fonction de recherche : (question, mode, top_k) -> chunk_ids ordonnés.
SearchFn = Callable[[str, str, int], list[str]]


@dataclass(frozen=True)
class EvaluateConfig:
    gt_path: Path = DEFAULT_GT
    csv_path: Path = DEFAULT_CSV
    md_path: Path = DEFAULT_MD
    modes: tuple[str, ...] = MODES
    max_retries: int = 3
    retry_sleep: float = 5.0


@dataclass
class EvaluationResult:
    dataset: str
    n_questions: int
    k: int
    summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    detailed: list[dict[str, Any]] = field(default_factory=list)
    csv_path: str = ""
    md_path: str = ""
    duration_s: float = 0.0
    latencies_by_mode: dict[str, list[float]] = field(default_factory=dict)


def load_questions(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        for key in ("id", "question", "category"):
            if key not in row:
                raise ValueError(
                    f"ligne invalide (clé {key!r} manquante) : {row.get('id')}"
                )
    return rows


def aggregate(
    detailed: Sequence[dict[str, Any]], modes: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Agrégation macro mode × catégorie + global par mode (§2)."""
    summary: dict[str, dict[str, Any]] = {}
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in detailed:
        groups.setdefault((str(row["mode"]), str(row["category"])), []).append(row)
        groups.setdefault((str(row["mode"]), "ALL"), []).append(row)
    for (mode, category), rows in sorted(groups.items()):
        if mode not in modes:
            continue
        summary[f"{mode}|{category}"] = {
            "n": len(rows),
            "recall@5": round(sum(float(r["recall@5"]) for r in rows) / len(rows), 4),
            "ndcg@5": round(sum(float(r["ndcg@5"]) for r in rows) / len(rows), 4),
            "precision@5": round(
                sum(float(r["precision@5"]) for r in rows) / len(rows), 4
            ),
            "mrr@5": round(sum(float(r["mrr@5"]) for r in rows) / len(rows), 4),
            "hit_rate@5": round(
                sum(float(r["hit_rate@5"]) for r in rows) / len(rows), 4
            ),
        }
    return summary


def write_csv(path: Path, detailed: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "q_id",
                "category",
                "mode",
                "recall@5",
                "ndcg@5",
                "precision@5",
                "mrr@5",
                "hit_rate@5",
                "latency_ms",
                "retrieved_chunk_ids",
            ]
        )
        for row in detailed:
            writer.writerow(
                [
                    row["id"],
                    row["category"],
                    row["mode"],
                    row["recall@5"],
                    row["ndcg@5"],
                    row["precision@5"],
                    row["mrr@5"],
                    row["hit_rate@5"],
                    row["latency_ms"],
                    ";".join(row["retrieved_chunk_ids"]),
                ]
            )


def write_summary_md(
    path: Path,
    dataset: str,
    summary: dict[str, dict[str, Any]],
    n_questions: int,
    duration_s: float,
) -> None:
    lines = [
        "# Tableau récapitulatif — HybridSearch Lab",
        "",
        f"Jeu : **{dataset}** ({n_questions} questions) · k=5 (figé par le protocole d'évaluation) · "
        f"Recall@5 / NDCG@5 macro par mode × catégorie · généré le "
        f"{time.strftime('%Y-%m-%d %H:%M')} en {duration_s:.0f} s.",
        "",
        "| Mode | Catégorie | n | Recall@5 | NDCG@5 | Precision@5 | MRR@5 | Hit Rate@5 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key in sorted(summary):
        mode, category = key.split("|")
        s = summary[key]
        lines.append(
            f"| {mode} | {category} | {s['n']} | {s['recall@5']:.4f} | {s['ndcg@5']:.4f} | "
            f"{s['precision@5']:.4f} | {s['mrr@5']:.4f} | {s['hit_rate@5']:.4f} |"
        )
    # Section latences p50/p95 par mode
    lines += [
        "",
        "## Latences de retrieval (p50/p95, ms)",
        "",
        "| Mode | p50 ms | p95 ms |",
        "|---|---:|---:|",
    ]
    for key in sorted(summary):
        if not key.endswith("|ALL"):
            continue
        mode = key.split("|")[0]
        s = summary[key]
        if "latency_p50_ms" in s:
            lines.append(
                f"| {mode} | {s['latency_p50_ms']:.2f} | {s['latency_p95_ms']:.2f} |"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class EvaluateService:
    """Orchestration : questions → 3 modes → métriques → agrégats → artefacts."""

    def __init__(
        self, search_fn: SearchFn, config: EvaluateConfig | None = None
    ) -> None:
        self.search_fn = search_fn
        self.config = config or EvaluateConfig()

    def _search_with_retry(self, question: str, mode: str) -> list[str]:
        last: Exception | None = None
        for attempt in range(self.config.max_retries):
            try:
                return self.search_fn(question, mode, K)
            except Exception as exc:  # 500 transitoire Ollama (bascule modèles)
                last = exc
                if attempt < self.config.max_retries - 1:
                    time.sleep(self.config.retry_sleep)
        raise RuntimeError(f"recherche en échec après retries ({mode}) : {last}")

    def run(self, questions: list[dict[str, Any]] | None = None) -> EvaluationResult:
        cfg = self.config
        rows = questions if questions is not None else load_questions(cfg.gt_path)
        detailed: list[dict[str, Any]] = []
        latencies_by_mode: dict[str, list[float]] = {mode: [] for mode in cfg.modes}
        t0 = time.monotonic()
        for q in rows:
            for mode in cfg.modes:
                t_search = time.monotonic()
                retrieved = self._search_with_retry(str(q["question"]), mode)
                lat_ms = (time.monotonic() - t_search) * 1000
                latencies_by_mode[mode].append(lat_ms)
                m = metrics.evaluate_question(q, retrieved, k=K)
                detailed.append(
                    {
                        "id": str(q["id"]),
                        "category": str(q["category"]),
                        "mode": mode,
                        "recall@5": round(m.recall, 4),
                        "ndcg@5": round(m.ndcg, 4),
                        "precision@5": round(
                            precision_at_k(
                                [str(c) for c in q.get("relevant_chunks") or []],
                                retrieved,
                                k=K,
                            ),
                            4,
                        ),
                        "mrr@5": round(
                            mrr_at_k(
                                [str(c) for c in q.get("relevant_chunks") or []],
                                retrieved,
                                k=K,
                            ),
                            4,
                        ),
                        "hit_rate@5": round(
                            hit_rate_at_k(
                                [str(c) for c in q.get("relevant_chunks") or []],
                                retrieved,
                                k=K,
                            ),
                            4,
                        ),
                        "latency_ms": round(lat_ms, 2),
                        "retrieved_chunk_ids": list(retrieved),
                    }
                )
        summary = aggregate(detailed, cfg.modes)
        # Stats de latence p50/p95 par mode (ajoutées sous mode|ALL)
        for mode in cfg.modes:
            lats = latencies_by_mode.get(mode, [])
            if lats:
                p50 = statistics.median(lats)
                sorted_lats = sorted(lats)
                p95_idx = max(
                    0, min(len(sorted_lats) - 1, int(0.95 * len(sorted_lats)) - 1)
                )
                p95 = sorted_lats[p95_idx]
                key = f"{mode}|ALL"
                if key in summary:
                    summary[key]["latency_p50_ms"] = round(p50, 2)
                    summary[key]["latency_p95_ms"] = round(p95, 2)
        duration = time.monotonic() - t0
        write_csv(cfg.csv_path, detailed)
        dataset = "frozen" if cfg.gt_path == DEFAULT_GT else cfg.gt_path.parent.name
        write_summary_md(cfg.md_path, dataset, summary, len(rows), duration)
        return EvaluationResult(
            dataset=dataset,
            n_questions=len(rows),
            k=K,
            summary=summary,
            detailed=detailed,
            csv_path=str(cfg.csv_path),
            md_path=str(cfg.md_path),
            duration_s=round(duration, 1),
            latencies_by_mode=latencies_by_mode,
        )
