# Evaluation Protocol — HybridSearch Lab

**Purpose:** Garantir une évaluation rigoureuse, reproductible et sans biais du système de recherche hybride. Ce skill fige le protocole pour éviter le *p-hacking* et le *cherry-picking* sur les métriques Recall@5 / NDCG@5.

---

## 1. Jeu de test (Ground Truth)

### Format
Fichier `eval/ground_truth.jsonl` — une ligne par question :
```json
{
  "id": "Q001",
  "question": "Quelles sont les obligations d'une banque en cas de fraude détectée ?",
  "category": "semantic",
  "relevant_chunks": ["chunk_bct_2023_07_art4_1", "chunk_bct_2023_07_art4_2"],
  "relevance_scores": {"chunk_bct_2023_07_art4_1": 2, "chunk_bct_2023_07_art4_2": 1}
}
```

### Règles de constitution
| Règle | Détail |
|-------|--------|
| **Volume** | 30-50 questions minimum |
| **Équilibrage** | ~50% `semantic`, ~50% `keyword` |
| **Annotation** | 2 annotateurs minimum (vous + 1 pair/encadrant) |
| **Accord inter-annotateurs** | Cohen's κ ≥ 0.7 sur `relevant_chunks` (binaire) |
| **Versionnage** | Git tag `eval/v1` au gel du jeu de test (avant implémentation retrieval) |

### Catégories
| Catégorie | Exemple | Attendu meilleur |
|-----------|---------|------------------|
| `semantic` | "obligations banque fraude détectée" | Dense |
| `keyword` | "circulaire n°2023-07 article 4" | Sparse (BM25) |

---

## 2. Métriques & Calcul

| Métrique | Formule | Implémentation |
|----------|---------|----------------|
| **Recall@5** | \|relevant ∩ top5\| / \|relevant\| | `metrics.recall_at_k(relevant, retrieved, k=5)` |
| **NDCG@5** | DCG@5 / IDCG@5 avec gains = `relevance_scores` (0/1/2) | `metrics.ndcg_at_k(relevant_scores, retrieved, k=5)` |

### Agrégation
- **Par mode** : dense, sparse, hybrid
- **Par catégorie** : semantic, keyword
- **Global** : moyenne macro (non pondérée par nombre de questions)

### Métriques complémentaires (Phase 9 — additif, formules figées)

Métriques IR standards en complément de Recall@5 / NDCG@5 — **strictement additif** : les formules gelées et les artefacts existants ne sont pas modifiés (convention `relevant` inchangée = chunks notés 2 ; dédoublonnage préservant l'ordre ; cas limites documentés et testés).

| Métrique | Formule | Rôle |
|----------|---------|------|
| **Precision@k** | \|relevant ∩ top-k\| / k | Complément au Recall |
| **MRR@k** | 1 / rang du premier résultat pertinent dans le top-k (0 sinon) | Position du premier résultat utile — **justifie le reranking** (goulot near-miss = bon chunk en rang 2-5) |
| **Hit Rate@k** | 1 si ≥ 1 résultat pertinent dans le top-k, sinon 0 | Taux de succès binaire |
| **Courbes Recall@k / NDCG@k** | k ∈ {1, 3, 5, 10} | Profondeur de retrieval |
| **Latence p50 / p95** | Percentiles des temps retrieval/génération | LLMOps — collectée dans les runs, hors protocole gelé |

Implémentation : module pur `metrics.py` (mêmes conventions), valeurs de référence calculées à la main (`@testing_strategy`).

---

## 3. Intervalle de confiance & Significativité

| Analyse | Méthode | Outil |
|---------|---------|-------|
| IC 95% Recall/NDCG | Bootstrap 1000 rééchantillonnages (questions) | `scipy.stats.bootstrap` |
| Hybrid vs Best Single | Wilcoxon signed-rank (paired par question) | `scipy.stats.wilcoxon` |
| Seuil significativité | p < 0.05 | — |

---

## 4. Règles Anti-Biais (Non Négociables)

1. **Gel du jeu de test** : questions + annotations figées **AVANT** d'implémenter `dense.py`, `sparse.py`, `hybrid.py` (fin Phase 1 / début Phase 2)
2. **Interdiction de toucher au corpus** après avoir vu les scores (pas de "nettoyage" ciblé)
3. **Pas de tuning d'hyperparamètres** (chunk size, RRF k, BM25 b/k1) sur le jeu de test → utiliser un petit *dev set* à part (5 questions) si besoin
4. **Rapport complet** : publier les scores **par question** (pas seulement moyennes) dans `eval/results_detailed.csv`

---

## 5. Livrables d'évaluation

| Fichier | Contenu |
|---------|---------|
| `eval/ground_truth.jsonl` | Jeu de test versionné (tag `eval/v1`) |
| `eval/results_detailed.csv` | Colonnes: q_id, category, mode, recall@5, ndcg@5, retrieved_chunk_ids |
| `eval/summary_table.md` | Tableau final Recall@5 / NDCG@5 par mode × catégorie + IC 95% |
| `eval/statistical_tests.json` | p-values Wilcoxon hybrid vs dense, hybrid vs sparse |

---

## 6. Checklist de validation (Jalon 5)

- [ ] Ground truth gelé (tag git)
- [ ] 30-50 questions, 2 catégories équilibrées
- [ ] κ ≥ 0.7 validé
- [ ] `/evaluate` produit `results_detailed.csv` + `summary_table.md`
- [ ] IC 95% calculés
- [ ] Test Wilcoxon hybrid vs best single documenté
- [ ] Tableau final interprété dans le rapport (Phase 8)

---

## 7. Évaluation d'un candidat d'amélioration (pattern pré-enregistré — Phase 9+)

Tout candidat d'amélioration du pipeline gelé (reranking, HyDE, multi-query, parent-document, chunking…) suit ce pattern — formalisé par l'étude du chunking (Tâches 6.6, Δ=+0,0000 → non adopté), généralisé ici :

| Étape | Règle |
|-------|-------|
| **1. Pré-enregistrement** | Écrire la règle de décision (critère d'adoption + garde-fous par catégorie) dans `eval/README.md` ou `TECHNIQUE.md` **AVANT** toute mesure sur le jeu gelé |
| **2. Paramètres figés** | Tous les hyperparamètres (taille de pool, `top_n`, k, poids) fixés a priori — aucun tuning sur le jeu de test (règle 3, §4) |
| **3. Mode additif** | Le candidat est livré comme nouveau mode (ex. `hybrid_rerank`) — le mode par défaut existant n'est jamais modifié |
| **4. Dev d'abord** | Smoke sur le dev set (5q) uniquement — aucune décision tirée du dev |
| **5. Run unique** | Une seule évaluation sur le gelé A (36q) + la validation B (17q) — pas d'itération |
| **6. Application de la règle** | Décision d'adoption strictement selon la règle de l'étape 1 |
| **7. Publication as-is** | Résultats publiés tels quels, positifs ou négatifs (précédents : chunking non adopté ; Wilcoxon non significatif sur A) |

Candidat non adopté : consigné comme « candidat mesuré » — le code peut rester derrière un mode opt-in, le défaut inchangé.

---

## Quand invoquer ce skill

| Phase | Action | Invocation |
|-------|--------|------------|
| **Phase 1** (fin) | Avant de commencer l'indexation : geler le ground truth | `@evaluation_protocol` → vérifier checklist "Gel du jeu de test" |
| **Phase 4** | Implémentation `metrics.py` + endpoint `/evaluate` | `@evaluation_protocol` → conformité formules, agrégation |
| **Phase 6** | Constitution jeu de test + annotation | `@evaluation_protocol` → suivre règles constitution + κ |
| **Phase 6** (fin) | Exécution évaluation finale + Jalon 5 | `@evaluation_protocol` → valider checklist complète Jalon 5 |
| **Phase 8** | Rédaction rapport résultats | `@evaluation_protocol` → structurer analyse avec IC + tests stats |
| **Phase 9** | Reranking / métriques IR / candidat d'amélioration | `@evaluation_protocol` → §7 évaluation d'un candidat (règle pré-enregistrée) + §2 métriques complémentaires |