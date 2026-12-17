"""Runner des tableaux finaux : tableau final chiffré + significativité.

Lit `eval/results_detailed.csv` (jeu gelé A) et `results_detailed_setb.csv`
(set B), calcule via `significance.py` (protocole statistique) :

- IC 95 % (bootstrap 1000 rééchantillonnages questions, seed 42) par cellule
  mode × catégorie (recall et ndcg) ;
- Wilcoxon signed-rank paired par question : hybrid vs dense et hybrid vs
  sparse, par métrique et par set — best single identifié (NDCG ALL).

Écrit : `eval/statistical_tests.json` + enrichit
`eval/summary_table.md` / `summary_table_setb.md` (colonnes IC 95 % +
section interprétation avec la limite « corpus unique régulateur »).

Usage:
    python backend/evaluation/jalon5_report.py
"""

from __future__ import annotations

import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "evaluation") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "evaluation"))

import scipy  # noqa: E402

import significance as sig  # noqa: E402

EVAL = _ROOT / "eval"
SETS = {
    "A_frozen_36q": {
        "csv": EVAL / "results_detailed.csv",
        "md": EVAL / "summary_table.md",
        "label": "jeu gelé `eval/v1.2` (36 questions, officiel)",
    },
    "B_validation_17q": {
        "csv": EVAL / "results_detailed_setb.csv",
        "md": EVAL / "summary_table_setb.md",
        "label": "jeu de validation indépendant (17 questions, contrepartie anti-biais)",
    },
}
MODES = ("dense", "sparse", "hybrid")
SINGLES = ("dense", "sparse")
METRICS = ("recall@5", "ndcg@5")


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                {
                    "q_id": row["q_id"],
                    "category": row["category"],
                    "mode": row["mode"],
                    "recall@5": float(row["recall@5"]),
                    "ndcg@5": float(row["ndcg@5"]),
                }
            )
    return rows


def values_by_cell(
    rows: list[dict[str, Any]]
) -> dict[tuple[str, str], dict[str, list[float]]]:
    """(mode, catégorie|ALL) -> {metric -> [valeurs triées par q_id]}."""
    grouped: dict[tuple[str, str], dict[str, list[tuple[str, float]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        for category in (row["category"], "ALL"):
            for metric in METRICS:
                grouped[(row["mode"], category)][metric].append(
                    (row["q_id"], row[metric])
                )
    out: dict[tuple[str, str], dict[str, list[float]]] = {}
    for cell, per_metric in grouped.items():
        out[cell] = {
            metric: [v for _qid, v in sorted(pairs)]
            for metric, pairs in per_metric.items()
        }
    return out


def per_question_by_mode(
    rows: list[dict[str, Any]], metric: str
) -> dict[str, dict[str, float]]:
    """q_id -> mode -> score (pour le pairing Wilcoxon)."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        out[row["q_id"]][row["mode"]] = row[metric]
    return out


def build_set_report(name: str, cfg: dict[str, Any]) -> dict[str, Any]:
    rows = load_rows(cfg["csv"])
    cells = values_by_cell(rows)
    ci: dict[str, dict[str, dict[str, float]]] = {}
    for (mode, category), per_metric in sorted(cells.items()):
        ci[f"{mode}|{category}"] = {}
        for metric in METRICS:
            low, high, mean = sig.bootstrap_mean_ci(per_metric[metric])
            ci[f"{mode}|{category}"][metric] = {
                "low": round(low, 4),
                "high": round(high, 4),
                "mean": round(mean, 4),
            }
    ndcg_all = {m: ci[f"{m}|ALL"]["ndcg@5"]["mean"] for m in MODES}
    best_single = sig.best_single_mode(ndcg_all, SINGLES)
    wilcoxon = []
    for metric in METRICS:
        paired = per_question_by_mode(rows, metric)
        qids = sorted(paired)
        for other in SINGLES:
            res = sig.wilcoxon_paired(
                [paired[q]["hybrid"] for q in qids],
                [paired[q][other] for q in qids],
                metric=metric,
                mode_a="hybrid",
                mode_b=other,
            )
            wilcoxon.append(
                {
                    "metric": metric,
                    "comparison": f"hybrid_vs_{other}",
                    "best_single": other == best_single,
                    "n_pairs": res.n_pairs,
                    "stat": res.stat,
                    "p_value": res.p_value,
                    "significant_p_lt_0.05": res.significant,
                    "note": res.note,
                }
            )
    return {
        "label": cfg["label"],
        "n_questions": len(rows) // len(MODES),
        "ci": ci,
        "best_single_ndcg_all": best_single,
        "wilcoxon": wilcoxon,
    }


def rewrite_md(path: Path, set_name: str, report: dict[str, Any]) -> None:
    ci = report["ci"]
    lines = [
        f"# Tableau final — {set_name}",
        "",
        f"Jeu : {report['label']} ({report['n_questions']} questions) · k=5 figé par le protocole d'évaluation · "
        f"IC 95 % : bootstrap {sig.N_BOOTSTRAP} rééchantillonnages questions (seed {sig.DEFAULT_SEED}) · "
        f"régénéré le {time.strftime('%Y-%m-%d %H:%M')}.",
        "",
        "| Mode | Catégorie | Recall@5 | IC 95 % | NDCG@5 | IC 95 % |",
        "|---|---|---:|---|---:|---|",
    ]
    for mode in MODES:
        for category in ("semantic", "keyword", "ALL"):
            key = f"{mode}|{category}"
            r, n = ci[key]["recall@5"], ci[key]["ndcg@5"]
            lines.append(
                f"| {mode} | {category} | {r['mean']:.4f} | [{r['low']:.4f} ; {r['high']:.4f}] "
                f"| {n['mean']:.4f} | [{n['low']:.4f} ; {n['high']:.4f}] |"
            )
    lines += [
        "",
        "## Significativité (Wilcoxon signed-rank, paired par question — §3)",
        "",
    ]
    lines += [
        "| Métrique | Comparaison | n | p-value | p < 0.05 | note |",
        "|---|---|---:|---:|---|---|",
    ]
    for w in report["wilcoxon"]:
        p = "n/a" if w["p_value"] is None else f"{w['p_value']:.4g}"
        sig_mark = (
            "—"
            if w["significant_p_lt_0.05"] is None
            else ("**oui**" if w["significant_p_lt_0.05"] else "non")
        )
        best = " *(best single)*" if w["best_single"] else ""
        lines.append(
            f"| {w['metric']} | {w['comparison']}{best} | {w['n_pairs']} | {p} | {sig_mark} | {w['note'] or '—'} |"
        )
    lines += [
        "",
        "## Interprétation (résumé — analyse complète dans RAPPORT_ANALYSE.md)",
        "",
        f"- Best single (NDCG ALL) : **{report['best_single_ndcg_all']}**.",
        "- Le corpus est constitué d'extraits d'un **régulateur unique (BCT)** : les résultats mesurent "
        "l'adéquation question↔textes BCT, pas la généralité — limite §5 à porter au rapport final.",
        "- Le set B (validation indépendant) confirme le classement global mais PAS le classement keyword "
        "(instable selon le jeu — voir `eval/README.md`).",
        "- Valeurs absolues non comparables entre sets A et B (différentes constructions de questions).",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    reports = {name: build_set_report(name, cfg) for name, cfg in SETS.items()}
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "protocol": "Protocole d'évaluation : bootstrap 1000 questions, seed 42 ; wilcoxon paired, α=0.05",
        "scipy_version": scipy.__version__,
        "sets": reports,
    }
    out_json = EVAL / "statistical_tests.json"
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    for name, cfg in SETS.items():
        rewrite_md(Path(str(cfg["md"])), name, reports[name])
    print(f"écrit : {out_json}")
    for name, cfg in SETS.items():
        print(f"écrit : {cfg['md']}")
        best = reports[name]["best_single_ndcg_all"]
        print(f"  {name} : best single (NDCG ALL) = {best}")
        for w in reports[name]["wilcoxon"]:
            p = w["p_value"]
            print(
                f"  {w['metric']:9s} {w['comparison']:22s} n={w['n_pairs']:2d} "
                f"p={'n/a' if p is None else format(p, '.4g')} sig={w['significant_p_lt_0.05']}"
            )


if __name__ == "__main__":
    main()
