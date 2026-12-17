# Rapport RAGAS complémentaire

Généré le 2026-12-17T14:34:52 · judge qwen3:8b · mode hybrid · top_k=3 · subset 9 scored (+0 refus exclus, 3 erreurs).

## Moyennes

- **Faithfulness** : 0.8464
- **AnswerRelevancy** : 0.7982

## Par question

| id | catégorie | faithfulness | answer_relevancy | sources | note |
|---|---|---:|---:|---:|---|
| Q001 | semantic | — | 0.7987 | 3 | faithfulness NaN — retry; faithfulness NaN après retry (échec interne ragas) |
| Q002 | semantic | 0.9091 | 0.9024 | 3 | faithfulness NaN — retry |
| Q003 | semantic | 1.0000 | 0.7015 | 3 | — |
| Q004 | semantic | 1.0000 | 0.9297 | 3 | — |
| Q005 | semantic | 1.0000 | 0.8613 | 3 | faithfulness NaN — retry |
| Q019 | keyword | 0.5000 | 0.8368 | 3 | — |
| Q020 | keyword | 0.6667 | 0.9119 | 3 | — |
| Q021 | keyword | 0.8333 | 0.6705 | 3 | — |
| Q022 | keyword | 0.8750 | 0.6345 | 3 | — |
| Q023 | keyword | 0.8333 | 0.7346 | 3 | — |

## Lecture

- Ces métriques mesurent la **génération** (ancrage de la réponse dans le contexte, pertinence à la question) — elles complètent les métriques gelées de retrieval (Recall@5 / NDCG@5) sans les remplacer.
- Le juge est local (qwen3:8b, temp 0) : aucun appel externe, aucune télémétrie ragas 0.4.4.
- Subset stratifié déterministe : reproductible via `python backend/evaluation/ragas_report.py`.
