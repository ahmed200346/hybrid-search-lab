# Tableau final — B_validation_17q

Jeu : jeu de validation indépendant (17 questions, contrepartie anti-biais) (17 questions) · k=5 figé par le protocole d'évaluation · IC 95 % : bootstrap 1000 rééchantillonnages questions (seed 42) · régénéré le 2026-12-17 17:17.

| Mode | Catégorie | Recall@5 | IC 95 % | NDCG@5 | IC 95 % |
|---|---|---:|---|---:|---|
| dense | semantic | 1.0000 | [1.0000 ; 1.0000] | 0.8310 | [0.7194 ; 0.9253] |
| dense | keyword | 0.7500 | [0.5000 ; 1.0000] | 0.4998 | [0.2796 ; 0.7225] |
| dense | ALL | 0.8824 | [0.7059 ; 1.0000] | 0.6752 | [0.5237 ; 0.7978] |
| sparse | semantic | 1.0000 | [1.0000 ; 1.0000] | 0.8046 | [0.6759 ; 0.9167] |
| sparse | keyword | 0.6250 | [0.2500 ; 1.0000] | 0.5993 | [0.3904 ; 0.7865] |
| sparse | ALL | 0.8235 | [0.5882 ; 1.0000] | 0.7080 | [0.5800 ; 0.8219] |
| hybrid | semantic | 1.0000 | [1.0000 ; 1.0000] | 0.8827 | [0.7653 ; 0.9750] |
| hybrid | keyword | 0.7500 | [0.3750 ; 1.0000] | 0.6635 | [0.5114 ; 0.8165] |
| hybrid | ALL | 0.8824 | [0.7059 ; 1.0000] | 0.7795 | [0.6665 ; 0.8764] |

## Significativité (Wilcoxon signed-rank, paired par question — §3)

| Métrique | Comparaison | n | p-value | p < 0.05 | note |
|---|---|---:|---:|---|---|
| recall@5 | hybrid_vs_dense | 17 | 1 | non | — |
| recall@5 | hybrid_vs_sparse *(best single)* | 17 | 0.3173 | non | — |
| ndcg@5 | hybrid_vs_dense | 17 | 0.005823 | **oui** | — |
| ndcg@5 | hybrid_vs_sparse *(best single)* | 17 | 0.152 | non | — |

## Interprétation (résumé — analyse complète dans RAPPORT_ANALYSE.md)

- Best single (NDCG ALL) : **sparse**.
- Le corpus est constitué d'extraits d'un **régulateur unique (BCT)** : les résultats mesurent l'adéquation question↔textes BCT, pas la généralité — limite §5 à porter au rapport final.
- Le set B (validation indépendant) confirme le classement global mais PAS le classement keyword (instable selon le jeu — voir `eval/README.md`).
- Valeurs absolues non comparables entre sets A et B (différentes constructions de questions).
