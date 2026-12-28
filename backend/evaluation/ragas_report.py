"""Évaluation RAGAS complémentaire — HybridSearch Lab.

Complète les métriques GELÉES (protocole d'évaluation : Recall@5 / NDCG@5,
qui mesurent le RETRIEVAL) par des métriques de GÉNÉRATION via ragas 0.4.4
et Ollama 100 % local :

- **Faithfulness** : la réponse est-elle ancrée dans les contextes récupérés ?
- **AnswerRelevancy** : la réponse adresse-t-elle la question (embeddings
  bge-m3 locaux pour la similarité) ?

Chaîne 100 % locale : ragas 0.4.4 (« collections » = InstructorLLM moderne
uniquement) → client OpenAI-compatible pointé sur l'endpoint `/v1` d'Ollama
(judge — défaut qwen3.5:9b — + embeddings bge-m3), zéro appel cloud, zéro télémétrie.

Périmètre honnête et raisonnable : sous-ensemble **stratifié de 10 questions**
(5 sémantiques + 5 mots-clés, déterministe par id) du jeu gelé `eval/v1.2`,
mode **hybrid**, top_k=3 — le jeu complet 36q × RAGAS exigerait des centaines
d'appels LLM locaux (plusieurs heures). Les refus (strict refus hors corpus)
sont exclus du score et consignés.

Juge : le run PUBLIÉ (`eval/ragas_report.*` — artefacts historiques,
inchangés) a utilisé **qwen3:8b** ; le défaut actuel du script est
**qwen3.5:9b** (Tâche 10.7l — même classe que le juge publié ; le 2b,
défaut intermédiaire, déroutait le JSON de ragas dans ~20-30 % des appels —
A/B mesuré 10.7k). Un re-run comparerait donc un juge différent : à
consigner comme changement de condition, pas de système.

Éthique : ragas 0.4.4 n'a AUCUNE télémétrie dans son cœur (seule une
intégration helicone opt-in existe, non utilisée) ; contextes en mémoire
uniquement, jamais journalisés ; Ollama local exclusivement.

Ce rapport ne remplace PAS les métriques gelées — il les complète
(l'évaluation gelée est inchangée). Artefacts : `eval/ragas_report.json` + `eval/ragas_report.md`.

Usage:
    python backend/evaluation/ragas_report.py [--per-category 5] [--api URL]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[2]
_GT = _ROOT / "eval" / "ground_truth.jsonl"
_CHUNKS = _ROOT / "data" / "processed" / "chunks.jsonl"
_OUT_JSON = _ROOT / "eval" / "ragas_report.json"
_OUT_MD = _ROOT / "eval" / "ragas_report.md"

DEFAULT_API = "http://127.0.0.1:8000"
DEFAULT_MODEL = "qwen3.5:9b"
MODE = "hybrid"
TOP_K = 3


@dataclass(frozen=True)
class QuestionScore:
    id: str
    category: str
    question: str
    refused: bool
    faithfulness: float | None
    answer_relevancy: float | None
    n_sources: int
    error: str = ""


def load_questions(per_category: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in _GT.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    subset: list[dict[str, Any]] = []
    for category in ("semantic", "keyword"):
        picked = sorted(
            (r for r in rows if r["category"] == category), key=lambda r: r["id"]
        )
        subset.extend(picked[:per_category])
    return subset


def load_chunk_texts() -> dict[str, str]:
    return {
        c["chunk_id"]: c["text"]
        for c in (
            json.loads(line)
            for line in _CHUNKS.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }


def ask(client: httpx.Client, api: str, question: str, model: str) -> dict[str, Any]:
    payload = {"question": question, "mode": MODE, "top_k": TOP_K, "model": model}
    for attempt in range(4):
        try:
            resp = client.post(f"{api}/ask", json=payload, timeout=600)
            resp.raise_for_status()
            return resp.json()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(6)
    raise RuntimeError("inatteignable")


def main() -> None:
    parser = argparse.ArgumentParser(description="Rapport RAGAS complémentaire")
    parser.add_argument("--api", default=DEFAULT_API)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--per-category", type=int, default=5)
    args = parser.parse_args()

    from langchain_ollama import ChatOllama, OllamaEmbeddings

    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.evaluation import EvaluationResult
    from ragas.executor import RunConfig

    # ragas 0.4.4 : chemin canonique des métriques (celui que evaluate()
    # utilise lui-même en défaut) — singletons « anciens » + wrappers
    # LangChain encapsulés par evaluate(). Les métriques `collections`
    # (InstructorLLM) sont rejetées par la validation evaluate() (hiérarchie
    # Metric ancienne) — voie retenue après smoke test,documentée en 8.0.
    from ragas.metrics._answer_relevance import answer_relevancy
    from ragas.metrics._faithfulness import faithfulness

    questions = load_questions(args.per_category)
    chunk_texts = load_chunk_texts()
    # 100 % local : judge local (args.model, défaut qwen3.5:9b) + embeddings
    # bge-m3 via Ollama (langchain-ollama), zéro appel cloud, zéro télémétrie.
    # reasoning=False (think=false) : sans cela, qwen3.5 « pense » ~250 s sur
    # les prompts courts des appels ragas (verdicts, questions hypothétiques),
    # épuise le contexte et rend un contenu VIDE → TimeoutError ragas → NaN.
    # Avec think=false : ~4-14 s par appel, contenu correct (mesuré).
    # timeout 600 s explicite + num_predict 8192 + RunConfig(timeout=1200) :
    # réponse longue × juge → faithfulness 4 000-5 000 tokens (~3-4 min) —
    # limites par défaut (executor ragas 180 s) : appel coupé (~150 s observé,
    # « cancel task » Ollama) → NaN à tort sur réponses complexes.
    # num_ctx=32768 : stade NLI de faithfulness — prompt mesuré 15 219 tokens
    # (ADV-1) → à 16 384 la sortie verdict était tronquée (`truncated = 1`,
    # JSON invalide → NaN) ; KV qwen3.5 hybride ~544 MiB @32k — budget 8 Go.
    llm = ChatOllama(
        model=args.model,
        base_url="http://localhost:11434",
        temperature=0,
        reasoning=False,
        client_kwargs={"timeout": 600.0},
        num_predict=8192,
        num_ctx=32768,
    )
    embeddings = OllamaEmbeddings(model="bge-m3", base_url="http://localhost:11434")

    scores: list[QuestionScore] = []
    with httpx.Client() as client:
        for i, q in enumerate(questions, start=1):
            qid = str(q["id"])
            t0 = time.monotonic()
            try:
                answer = ask(client, args.api, str(q["question"]), args.model)
            except Exception as exc:
                scores.append(
                    QuestionScore(
                        qid,
                        str(q["category"]),
                        str(q["question"]),
                        False,
                        None,
                        None,
                        0,
                        f"/ask échoué : {type(exc).__name__}",
                    )
                )
                print(
                    f"[{i}/{len(questions)}] {qid} : /ask échoué ({type(exc).__name__})",
                    flush=True,
                )
                continue
            if answer.get("refused"):
                scores.append(
                    QuestionScore(
                        qid,
                        str(q["category"]),
                        str(q["question"]),
                        True,
                        None,
                        None,
                        len(answer.get("sources", [])),
                        "refus strict (hors corpus) — exclu du score",
                    )
                )
                print(f"[{i}/{len(questions)}] {qid} : refus (exclu)", flush=True)
                continue
            contexts = [
                chunk_texts[s["chunk_id"]]
                for s in answer.get("sources", [])
                if s.get("chunk_id") in chunk_texts
            ]
            sample = SingleTurnSample(
                user_input=str(q["question"]),
                response=str(answer.get("answer", "")),
                retrieved_contexts=contexts,
            )

            def _score_once() -> tuple[float | None, float | None]:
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

                return _clean("faithfulness"), _clean("answer_relevancy")

            notes: list[str] = []
            try:
                faith, relev = _score_once()
                if faith is None:
                    # NaN ragas = échec interne de la ligne (LLM/output) :
                    # une retry avant de consigner honnêtement.
                    notes.append("faithfulness NaN — retry")
                    faith_retry, relev_retry = _score_once()
                    faith = faith_retry
                    if relev is None and relev_retry is not None:
                        relev = relev_retry
                    if faith is None:
                        notes.append(
                            "faithfulness NaN après retry (échec interne ragas)"
                        )
            except Exception as exc:
                scores.append(
                    QuestionScore(
                        qid,
                        str(q["category"]),
                        str(q["question"]),
                        False,
                        None,
                        None,
                        len(contexts),
                        f"ragas échoué : {type(exc).__name__}",
                    )
                )
                print(
                    f"[{i}/{len(questions)}] {qid} : ragas échoué ({exc})", flush=True
                )
                continue
            scores.append(
                QuestionScore(
                    qid,
                    str(q["category"]),
                    str(q["question"]),
                    False,
                    faith,
                    relev,
                    len(contexts),
                    "; ".join(notes),
                )
            )
            print(
                f"[{i}/{len(questions)}] {qid} [{q['category']}] "
                f"faithfulness={faith} answer_relevancy={relev} ({time.monotonic() - t0:.0f}s)",
                flush=True,
            )

    faith_values = [s.faithfulness for s in scores if s.faithfulness is not None]
    relev_values = [
        s.answer_relevancy for s in scores if s.answer_relevancy is not None
    ]
    summary = {
        "n_scored": len(faith_values),
        "n_relevancy_scored": len(relev_values),
        "n_refused_excluded": sum(1 for s in scores if s.refused),
        "n_errors": sum(1 for s in scores if s.error and not s.refused),
        "faithfulness_mean": (
            round(sum(faith_values) / len(faith_values), 4) if faith_values else None
        ),
        "answer_relevancy_mean": (
            round(sum(relev_values) / len(relev_values), 4) if relev_values else None
        ),
    }
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "method": {
            "framework": "ragas 0.4.4 + langchain-ollama (Ollama local 100 %)",
            "judge_model": args.model,
            "embeddings_model": "bge-m3",
            "mode": MODE,
            "top_k": TOP_K,
            "subset": f"{args.per_category} sémantiques + {args.per_category} mots-clés (déterministe par id) du jeu gelé eval/v1.2",
            "metrics": ["faithfulness", "answer_relevancy"],
            "telemetry": "aucune dans le cœur ragas 0.4.4 (intégration helicone opt-in non utilisée)",
            "note": "complément de l'évaluation gelée — les métriques Recall@5/NDCG@5 restent la référence",
        },
        "summary": summary,
        "questions": [s.__dict__ for s in scores],
    }
    _OUT_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    lines = [
        "# Rapport RAGAS complémentaire",
        "",
        f"Généré le {payload['generated_at']} · judge {args.model} · mode {MODE} · top_k={TOP_K} · "
        f"subset {summary['n_scored']} scored (+{summary['n_refused_excluded']} refus exclus, {summary['n_errors']} erreurs).",
        "",
        "## Moyennes",
        "",
        f"- **Faithfulness** : {summary['faithfulness_mean']}",
        f"- **AnswerRelevancy** : {summary['answer_relevancy_mean']}",
        "",
        "## Par question",
        "",
        "| id | catégorie | faithfulness | answer_relevancy | sources | note |",
        "|---|---|---:|---:|---:|---|",
    ]
    for s in scores:
        faith_cell = "—" if s.faithfulness is None else f"{s.faithfulness:.4f}"
        relev_cell = "—" if s.answer_relevancy is None else f"{s.answer_relevancy:.4f}"
        lines.append(
            f"| {s.id} | {s.category} | {faith_cell} | {relev_cell} | {s.n_sources} | {s.error or '—'} |"
        )
    lines += [
        "",
        "## Lecture",
        "",
        "- Ces métriques mesurent la **génération** (ancrage de la réponse dans le contexte, "
        "pertinence à la question) — elles complètent les métriques gelées de retrieval "
        "(Recall@5 / NDCG@5) sans les remplacer.",
        f"- Le juge est local ({args.model}, temp 0) : aucun appel externe, aucune télémétrie ragas 0.4.4.",
        "- Subset stratifié déterministe : reproductible via `python backend/evaluation/ragas_report.py`.",
    ]
    _OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"\nsommaire : faithfulness={summary['faithfulness_mean']} relevancy={summary['answer_relevancy_mean']}"
    )
    print(f"écrit : {_OUT_JSON}\nécrit : {_OUT_MD}")


if __name__ == "__main__":
    main()
