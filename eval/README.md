# 🎯 Jeu de test & évaluation — HybridSearch Lab

<p align="center">
  <b>Vérité terrain du lab : questions, annotation et métriques Recall@5 / NDCG@5 — le cœur de l'évaluation anti-biais.</b>
</p>

---

## 📂 Fichiers

| Fichier | Rôle |
|---|---|
| `questions_v1.jsonl` | **Jeu de test 36 questions** : 18 sémantiques + 18 mots-clés (~50/50), couverture des 19 documents du corpus |
| `ground_truth.jsonl` | Vérité terrain 🔒 **GELÉE** — tag git `eval/v1.2` (hash `48a70548…`) : 52 chunks notés 2 + 93 notés 1. Historique des gels : v1 (annotation initiale + relecture humaine) → v1.1 (juge LLM sur la précision, 3 corrections de scores) → **v1.2** (triple vérification : précision re-jugée, recall, answerabilité — 6 ajouts arbitrés sur lecture du texte complet). **Aucune métrique calculée à aucun gel** (zéro p-hacking) ; justifications embarquées (`correction_v1_1` / `correction_v1_2`) |
| `dev_set_v1.jsonl` + `dev_ground_truth_v1.jsonl` | **Dev set 5 questions** (annotations corpus-seul) : réservé au tuning, **jamais** dans les métriques gelées — règle anti-biais |
| `results_detailed.csv` / `results_detailed_setb.csv` | Scores **par question** (108 / 51 lignes = 36q ou 17q × 3 modes) + `retrieved_chunk_ids` — artefact anti-biais (pas seulement des moyennes) |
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
- **Métriques figées** : k=5 sans paramètre ; Recall@5 sur les chunks notés 2 (« réponse directe ») ; NDCG@5 à **gains linéaires** (`Σ rel/log2(pos+1)`, IDCG = ordre idéal)
- **Règles anti-biais** : aucun tuning sur le jeu de test (dev set séparé) ; scores par question publiés ; chaque gel avant toute métrique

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

## 🧪 Complément RAGAS (génération)

Métriques de **génération** en complément des métriques gelées de retrieval (Recall@5 / NDCG@5 restent la référence) : `backend/evaluation/ragas_report.py` (ragas 0.4.4, judge **qwen3:8b** local + embeddings **bge-m3** via langchain-ollama, **0 télémétrie / 0 cloud**), subset stratifié **déterministe** 5 sémantiques + 5 keywords du jeu gelé, mode hybrid top-3. Run complet : **faithfulness 0,8464** (9 scorées ; une question en NaN même après retry — échec interne ragas consigné honnêtement, pas de moyenne sur NaN) · **answer-relevancy 0,7982** (10/10, étendue 0,63-0,93). Chemin API ragas 0.4.4 tracé par smoke tests : singletons canoniques `ragas.metrics._faithfulness` / `_answer_relevance` (les métriques `collections` InstructorLLM sont rejetées par `evaluate()`). Artefacts : `ragas_report.json` + `ragas_report.md`. Reproductible : `python backend/evaluation/ragas_report.py`.

---

## 🏁 Tableaux finaux + significativité

`backend/evaluation/significance.py` (IC 95 % bootstrap 1000 questions seed 42 + Wilcoxon paired α=0,05, module pur) + runner `jalon5_report.py` → livrables : **`statistical_tests.json`**, `summary_table.md` / `summary_table_setb.md` enrichis (colonnes IC 95 %, significativité, interprétation). **Résultat honnête** : hybrid meilleur estimateur sur les 2 sets, mais **non significatif sur A** (p ≥ 0,19) ; seul significatif : B NDCG hybrid vs dense (p=0,0058) ; best single = sparse (NDCG ALL) sur les 2 sets. Reproductible : `python backend/evaluation/jalon5_report.py`. **Interprétation complète par catégorie (sémantique / mots-clés), croisée avec la génération RAGAS : [`RAPPORT_ANALYSE.md`](../RAPPORT_ANALYSE.md).**

---

## 📊 Endpoint `/evaluate`

`POST /evaluate {"dataset": "frozen" | "validation_b"}` exécute le jeu × 3 modes, agrège en macro mode × catégorie (k=5 figé) et écrit les artefacts : `results_detailed.csv` (scores par question + `retrieved_chunk_ids` — anti-biais) et `summary_table.md` (suffixés `_setb` pour la validation B — rôles distincts, jamais mélangés). Run réel : 76 s, cohérence exacte avec le runner hors-endpoint (index déterministes). Jeu gelé toujours intact (hash `48a70548…`).

---

## 📐 Métriques

`backend/evaluation/metrics.py` (module pur) implémente les formules figées : **Recall@5** sur `relevant_chunks` (chunks notés 2) et **NDCG@5** à gains linéaires (`Σ rel/log2(pos+1)`, IDCG = ordre idéal). Validé par 10 tests unitaires (cas du protocole vérifié à la valeur : DCG 2,63 ; NDCG sous-optimal recalculé à la main ≈ 0,8597 ; cas limites : relevant vide, retrieved < k, ids inconnus, doublons). Consommé par `/evaluate`.

---

## 🔄 Process de gel

1. Annotation des `relevant_chunks` (chunk_ids) + degrés 0/1/2 **sur corpus seul**
2. Relecture humaine (second œil) + vérifications automatiques (juge LLM, recall, answerabilité) → corrections tracées
3. Gel : `ground_truth.jsonl` + tag git (`eval/v1` → `eval/v1.1` → `eval/v1.2`) — plus aucune modification ensuite ; toute évolution passerait par un **nouveau gel avant toute métrique**

---

*Liens : [README racine](../README.md) · [backend/README.md](../backend/README.md) (métriques + endpoint) · [data/README.md](../data/README.md) (corpus) · [RAPPORT_ANALYSE.md](../RAPPORT_ANALYSE.md) (interprétation)*
