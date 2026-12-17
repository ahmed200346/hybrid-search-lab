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

## Quand invoquer ce skill

| Phase | Action | Invocation |
|-------|--------|------------|
| **Phase 1** (fin) | Avant de commencer l'indexation : geler le ground truth | `@evaluation_protocol` → vérifier checklist "Gel du jeu de test" |
| **Phase 4** | Implémentation `metrics.py` + endpoint `/evaluate` | `@evaluation_protocol` → conformité formules, agrégation |
| **Phase 6** | Constitution jeu de test + annotation | `@evaluation_protocol` → suivre règles constitution + κ |
| **Phase 6** (fin) | Exécution évaluation finale + Jalon 5 | `@evaluation_protocol` → valider checklist complète Jalon 5 |
| **Phase 8** | Rédaction rapport résultats | `@evaluation_protocol` → structurer analyse avec IC + tests stats |