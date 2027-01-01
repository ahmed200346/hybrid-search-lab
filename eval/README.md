# 🎯 Jeu de test & évaluation — HybridSearch Lab

<p align="center">
  <b>Vérité terrain du lab : questions, annotation et métriques Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 — le cœur de l'évaluation anti-biais.</b>
</p>

---

## 📂 Fichiers

| Fichier | Rôle |
|---|---|
| `questions_v1.jsonl` | **Jeu de test 36 questions** : 18 sémantiques + 18 mots-clés (~50/50), couverture des 19 documents du corpus |
| `ground_truth.jsonl` | Vérité terrain 🔒 **GELÉE** — tag git `eval/v1.2` (hash `48a70548…`) : 52 chunks notés 2 + 93 notés 1. Historique des gels : v1 (annotation initiale + relecture humaine) → v1.1 (juge LLM sur la précision, 3 corrections de scores) → **v1.2** (triple vérification : précision re-jugée, recall, answerabilité — 6 ajouts arbitrés sur lecture du texte complet). **Aucune métrique calculée à aucun gel** (zéro p-hacking) ; justifications embarquées (`correction_v1_1` / `correction_v1_2`) |
| `dev_set_v1.jsonl` + `dev_ground_truth_v1.jsonl` | **Dev set 5 questions** (annotations corpus-seul) : réservé au tuning, **jamais** dans les métriques gelées — règle anti-biais |
| `results_detailed.csv` / `results_detailed_setb.csv` | Scores **par question** (144 / 68 lignes = 36q ou 17q × 4 modes : dense/sparse/hybrid/hybrid_rerank) : `recall@5`, `ndcg@5`, `precision@5`, `mrr@5`, `hit_rate@5` + `retrieved_chunk_ids` — artefact anti-biais (pas seulement des moyennes) |
| `summary_table.md` / `summary_table_setb.md` | Tableaux finaux mode × catégorie, avec colonnes IC 95 % + section significativité |
| `statistical_tests.json` | IC 95 % (bootstrap 1000 rééchantillonnages questions, seed 42) + Wilcoxon signed-rank paired (α=0,05) — format machine |
| `ragas_report.json` / `ragas_report.md` | Complément RAGAS sur la **génération** : faithfulness 0,8464 / answer-relevancy 0,7982 (judge qwen3:8b local, subset 10q) |
| `ground_truth_pages_v1.json` | Pont **niveau page** `doc_id|page` — invariant au re-chunking (utilisé par l'étude du chunking) |
| `validation_set_b/` | Jeu de validation indépendant (17 questions — voir ci-dessous) |

Chaque ligne de `questions_v1.jsonl` : `{"id", "category": "semantic|keyword", "question", "expected_docs": [...]}` — `expected_docs` est une **aide d'annotation** (les 19 doc_id du corpus), pas une réponse : `relevant_chunks` et `relevance_scores` sont ajoutés dans la vérité terrain.

---

## 📏 Protocole d'évaluation

- **Volume** 36 questions (cible 30-50), **équilibre** 18/18, **deux catégories** : sémantiques reformulées sans ancre exacte ; mots-clés avec termes exacts (n° de circulaire, « TUNIBOR », « article 10 bis », montants, horaires) — ancre ≥ 7 caractères vérifiée par script sur chaque question keyword
- **Rédaction corpus-seul** : questions dérivées des métadonnées et des contenus des chunks (`chunks.jsonl`), **jamais** des résultats des index
- **Ambiguïté assumée et exploitée** : les 4 circulaires « division des risques » (2021-01, 2022-02, 2023-02, 2024-01, même objet) — les questions sémantiques ciblent le thème, les questions mots-clés discriminrent par annexe/article : test direct de l'ambiguïté lexicale
- **Métriques figées** : k=5 sans paramètre ; Recall@5 sur les chunks notés 2 (« réponse directe ») ; NDCG@5 à **gains linéaires** (`Σ rel/log2(pos+1)`, IDCG = ordre idéal) — formules gelées inchangées (Phase 9.3 : additif uniquement)
- **Métriques complémentaires (Phase 9.3)** : Precision@5, MRR@5 et Hit Rate@5 calculées pour chaque question/mode, additif aux métriques gelées ; MRR@5 est la métrique clé pour évaluer le gain du reranking
- **Règles anti-biais** : aucun tuning sur le jeu de test (dev set séparé) ; scores par question publiés ; chaque gel avant toute métrique

## 🔒 Évaluation d'un candidat d'amélioration (Phase 9 — règle pré-enregistrée)

Tout candidat d'amélioration du pipeline gelé (reranking, HyDE, multi-query, parent-document, chunking…) suit ce pattern — formalisé par l'étude du chunking (Tâches 6.6, Δ=+0,0000 → non adopté), généralisé ici :

| Étape | Règle |
|-------|-------|
| **1. Pré-enregistrement** | Écrire la règle de décision (critère d'adoption + garde-fous par catégorie) **AVANT** toute mesure sur le jeu gelé |
| **2. Paramètres figés** | Tous les hyperparamètres fixés a priori — aucun tuning sur le jeu de test |
| **3. Mode additif** | Le candidat est livré comme nouveau mode — le mode par défaut existant n'est jamais modifié |
| **4. Dev d'abord** | Smoke sur le dev set (5q) uniquement — aucune décision tirée du dev |
| **5. Run unique** | Une seule évaluation sur le gelé A (36q) + la validation B (17q) — pas d'itération |
| **6. Application de la règle** | Décision d'adoption strictement selon la règle de l'étape 1 |
| **7. Publication as-is** | Résultats publiés tels quels, positifs ou négatifs |

### Règle d'adoption du candidat `hybrid_rerank` (Tâche 9.5)

**Critère d'adoption** : le mode `hybrid_rerank` est adopté comme mode recommandé **si et seulement si** :
- `NDCG@5` gelé A (`hybrid_rerank`) ≥ `NDCG@5` gelé A (`hybrid`) + 0,03, **ET**
- aucune catégorie (sémantique / mots-clés) sur le gelé A n'est en régression > 0,05 par rapport à `hybrid`.

**Paramètres figés a priori** (aucun tuning sur le jeu) :
- Pool RRF = `max(10, 4×top_k)` (déjà existant, non modifié)
- `top_n` du reranker = `top_k`
- `k` RRF = 60 (inchangé)
- Modèle de reranking : `bge-reranker-v2-m3` Q8_0 (GGUF 636 Mo, llama-server port 8081)

**Mode additif** : `hybrid_rerank` est un **nouveau mode** (`/search`, `/ask`) ; le mode `hybrid` existant reste inchangé (baseline gelée intacte).

**Processus** : smoke dev (5q) → run unique gelé A (36q) + validation B (17q) → application de la règle ci-dessus → publication as-is (même négative — précédents : étude chunking non adopté ; Wilcoxon non significatif sur A).

> [!WARNING]
> **Écart consigné — accord inter-annotateurs** : le protocole cible 2 annotateurs et Cohen's κ ≥ 0,7 ; le projet est un lab mono-personne. Mitigation : annotation unique **+ relecture humaine question par question** (second annotateur de fait) + triple vérification LLM + arbitrage corpus traçable ; κ non calculable, écart journalisé ici.

---

## 🧪 Jeu de validation indépendant (set B)

**Pourquoi** : le jeu A (36 questions) a été rédigé et annoté par le même « esprit » qui a construit le système — risque de **biais de créateur partagé**. Le set B découple la **rédaction des questions** : générées par qwen3:8b (temp 0.7) depuis des chunks tirés au **sort (seed 42)**, un par document — l'agent ne choisit ni chunks ni questions.

| Fichier | Rôle |
|---|---|
| `validation_set_b/questions_b_draft.jsonl` | Brouillon brut du générateur (18 questions, traçabilité) |
| `validation_set_b/questions_b.jsonl` | **Set B final : 17 questions** — contrôle qualité limité : 7 références « passage » neutralisées par identification factuelle (`qc_note`), QB016 **exclu** (métaréférentiel par construction — le remplacer aurait réintroduit le biais) |
| `validation_set_b/ground_truth_b.jsonl` | Annotation **rule-based** : chunk source du générateur = 2, contextes lexicaux (≥3 tokens, même doc) = 1 → 17×2 + 77×1 ; contrôle de qualité (juge qwen3:8b) : **15/17 oui, 0/17 INSUFFISANT** |
| `validation_set_b/results_comparison.json` | **Comparaison A vs B × 3 modes** (Recall@5/NDCG@5 macro) |

### 📊 Résultats comparés (macro, k=5 — index réels, 159 recherches)

| Set | Mode | Semantic R@5 / NDCG | Keyword R@5 / NDCG | ALL R@5 / NDCG |
|---|---|---|---|---|
| A gelé (36q) | dense | 0,713 / 0,573 | 0,778 / 0,689 | 0,745 / 0,631 |
| | sparse | 0,648 / 0,541 | **0,917 / 0,738** | 0,782 / 0,639 |
| | hybrid | **0,741 / 0,604** | 0,917 / 0,729 | **0,829 / 0,666** |
| B validation (17q) | dense | 1,000 / 0,831 | 0,750 / 0,500 | 0,882 / 0,675 |
| | sparse | 1,000 / 0,805 | 0,625 / 0,599 | 0,824 / 0,708 |
| | hybrid | 1,000 / **0,883** | **0,750 / 0,664** | **0,882 / 0,780** |

### 🔎 Lecture honnête (ce que la validation a changé)

- **Robuste sur les 2 sets** : hybrid meilleur ou égal **globalement** (NDCG 0,666 en A, 0,780 en B) et sur la catégorie **sémantique** — la conclusion centrale n'est pas un artefact du jeu A
- **Exposé par B seulement** : l'avantage « sparse sur keyword » suggéré par A (0,738 NDCG) **ne généralise pas** (B : sparse 0,599 < hybrid 0,664) — classement keyword **instable selon le jeu** ; le point faible keyword est commun aux 3 modes en B (0,625-0,75 R@5), cohérent avec le trou de retrieval observé sur une question nommant explicitement un document
- **Valeurs absolues NON comparables entre sets** (B : questions à réponse-chunk-unique par construction, n=17) — seuls les **classements** sont comparables
- Le set B reste annoté par règles + juge : l'indépendance porte sur la **rédaction des questions** (le vecteur de biais principal), pas sur l'annotation

---

## ✂️ Étude du chunking (décision mesurée : ne pas ajuster)

Artefacts : `dev_ground_truth_v1.jsonl` (annotations du dev set, corpus-seul) et `ground_truth_pages_v1.json` (**pont niveau page** `doc_id|page` — invariant au re-chunking, piège des chunk_ids annotés paré). Candidat « fins de phrase » (`boundary_mode="sentence"`, opt-in) mesuré sur dev + gelé, page-level, sous **règle de décision pré-enregistrée** (adopter ssi dev ≥ +0,05 ET gelé ≥ -0,02) : **Δ=+0,0000 partout, 211/212 chunks identiques** → **NE PAS ADOPTER**. Les échecs sont des **classements inter-pages** (10/10 near-misses — bon document, mauvaise page), pas des frontières de chunk : les pages de ce corpus sont déjà des chunks unitaires (moyenne 264 tokens). Détails : [`backend/README.md`](../backend/README.md).

---

## 🔄 Phase 9 — Advanced RAG : reranking & métriques IR (résumé final)

**Candidat évalué** : `hybrid_rerank` (mode additif, opt-in via `/search` et `/ask`) — pool RRF profond (`max(10, 4×top_k)`) → fusion RRF → cross-encoder `bge-reranker-v2-m3` Q8_0 (llama-server Docker port 8081) → top_k.

**Règle de décision pré-enregistrée** (avant toute mesure) : adopté ssi NDCG@5 gelé A (`hybrid_rerank`) ≥ `hybrid` + 0,03 ET aucune catégorie en régression > 0,05. **Résultat (Phase 11 — `hybrid_rerank` désormais évalué en lot via `/evaluate`)** : règle **satisfaite**, mode **adopté** — gelé A : NDCG 0,6662 → **0,7309** (+0,065 ≥ +0,03), MRR 0,6866 → **0,7602**, sans régression de catégorie (sémantique 0,604 → 0,665 ; keyword 0,729 → 0,797) ; validation B : Recall@5 **1,0**, NDCG 0,780 → **0,845**. `hybrid_rerank` est inclus dans les artefacts `/evaluate` (`results_detailed.csv` / `summary_table.md`, **4 modes**). *Le tableau « Résultats comparés » ci-dessus + `results_comparison.json` / `statistical_tests.json` restent le record historique du baseline 3 modes (dense/sparse/hybrid, run jalon5) ; `hybrid_rerank` étant ajouté ultérieurement (Phase 11), ses résultats complets sont dans `summary_table.md` / `results_detailed.csv` (4 modes).*

**Métriques IR additives (Phase 9.3)** : Precision@5, MRR@5, Hit Rate@5 + courbes Recall@k/NDCG@k (k ∈ {1,3,5,10}) — implémentées dans `backend/evaluation/metrics.py` (module pur, formules gelées inchangées), collectées pour chaque question/mode dans `results_detailed.csv` et `summary_table.md`.

**Latences (Phase 9.4)** : `latency_ms` par question/mode dans le CSV, p50/p95 par mode dans `summary_table.md` (LLMOps).

**Tests** : 200 tests unitaires passés (incluant `test_reranker.py` avec MockTransport, aucun serveur live), gates qualité verts (black/ruff/mypy/pytest + tsc/oxlint).

---

## 🧪 Complément RAGAS (génération)

Métriques de **génération** en complément des métriques gelées de retrieval (Recall@5 / NDCG@5 restent la référence) : `backend/evaluation/ragas_report.py` (ragas 0.4.4, judge **qwen3:8b** local + embeddings **bge-m3** via langchain-ollama, **0 télémétrie / 0 cloud**), subset stratifié **déterministe** 5 sémantiques + 5 keywords du jeu gelé, mode hybrid top-3. Run complet : **faithfulness 0,8464** (9 scorées ; une question en NaN même après retry — échec interne ragas consigné honnêtement, pas de moyenne sur NaN) · **answer-relevancy 0,7982** (10/10, étendue 0,63-0,93). Chemin API ragas 0.4.4 tracé par smoke tests : singletons canoniques `ragas.metrics._faithfulness` / `_answer_relevance` (les métriques `collections` InstructorLLM sont rejetées par `evaluate()`). Artefacts : `ragas_report.json` + `ragas_report.md`. Reproductible : `python backend/evaluation/ragas_report.py`. ⚠️ Juge actuel (tâches 10.7l/n) : le défaut du script est depuis **qwen3.5:9b** (`reasoning=False`) — même classe que le juge publié qwen3:8b. Un intermède qwen3.5:2b (tâches 9.11→10.7f) a été validé puis **écarté** : ~20-30 % d'échecs de conformité JSON mesurés (OutputParserException → NaN consignés honnêtement ; run de validation 10q : faithfulness 0,5062 / relevancy 0,673 vs publié 0,8464 / 0,7982) et A/B sur entrée identique : 0,70 (2b) vs **0,875 (9b)**. Le run publié ci-dessus a utilisé qwen3:8b — un re-run comparerait un **juge différent**, pas le système gelé (changement de condition à consigner, artefacts historiques inchangés).

---

## 🏁 Tableaux finaux + significativité

`backend/evaluation/significance.py` (IC 95 % bootstrap 1000 questions seed 42 + Wilcoxon paired α=0,05, module pur) + runner `jalon5_report.py` → livrables : **`statistical_tests.json`**, `summary_table.md` / `summary_table_setb.md` enrichis (colonnes IC 95 %, significativité, interprétation). **Résultat honnête** : hybrid meilleur estimateur sur les 2 sets, mais **non significatif sur A** (p ≥ 0,19) ; seul significatif : B NDCG hybrid vs dense (p=0,0058) ; best single = sparse (NDCG ALL) sur les 2 sets. Reproductible : `python backend/evaluation/jalon5_report.py`. **Interprétation complète par catégorie (sémantique / mots-clés), croisée avec la génération RAGAS : [`RAPPORT_ANALYSE.md`](../RAPPORT_ANALYSE.md).**

---

## 📊 Endpoint `/evaluate`

`POST /evaluate {"dataset": "frozen" | "validation_b"}` exécute le jeu × **4 modes** (dense/sparse/hybrid/hybrid_rerank), agrège en macro mode × catégorie (k=5 figé) et écrit les artefacts : `results_detailed.csv` (scores par question + `retrieved_chunk_ids` — anti-biais) et `summary_table.md` (suffixés `_setb` pour la validation B — rôles distincts, jamais mélangés). Run réel : **≈130 s** (144 recherches, reranker GPU), cohérence exacte avec le runner hors-endpoint (index déterministes). Jeu gelé toujours intact (hash `48a70548…`).

---

## 📐 Métriques

`backend/evaluation/metrics.py` (module pur) implémente les formules figées : **Recall@5** sur `relevant_chunks` (chunks notés 2) et **NDCG@5** à gains linéaires (`Σ rel/log2(pos+1)`, IDCG = ordre idéal) — inchangées (Phase 9.3 : additif uniquement). Métriques complémentaires : **Precision@5**, **MRR@5**, **Hit Rate@5** + courbes Recall@k / NDCG@k (k ∈ {1,3,5,10}). **Latences (Phase 9.4)** : `latency_ms` par question/mode dans `results_detailed.csv`, p50/p95 par mode dans `summary_table.md`. Consommé par `/evaluate` et `/question-metrics`.

---

## 🔄 Process de gel

1. Annotation des `relevant_chunks` (chunk_ids) + degrés 0/1/2 **sur corpus seul**
2. Relecture humaine (second œil) + vérifications automatiques (juge LLM, recall, answerabilité) → corrections tracées
3. Gel : `ground_truth.jsonl` + tag git (`eval/v1` → `eval/v1.1` → `eval/v1.2`) — plus aucune modification ensuite ; toute évolution passerait par un **nouveau gel avant toute métrique**

---

*Liens : [README racine](../README.md) · [backend/README.md](../backend/README.md) (métriques + endpoint) · [data/README.md](../data/README.md) (corpus) · [RAPPORT_ANALYSE.md](../RAPPORT_ANALYSE.md) (interprétation)*
