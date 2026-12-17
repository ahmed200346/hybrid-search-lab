# Tableau final — A_frozen_36q

Jeu : jeu gelé `eval/v1.2` (36 questions, officiel) (36 questions) · k=5 figé par le protocole d'évaluation · IC 95 % : bootstrap 1000 rééchantillonnages questions (seed 42) · régénéré le 2026-12-17 17:17.

| Mode | Catégorie | Recall@5 | IC 95 % | NDCG@5 | IC 95 % |
|---|---|---:|---|---:|---|
| dense | semantic | 0.7130 | [0.5185 ; 0.8611] | 0.5725 | [0.4228 ; 0.6953] |
| dense | keyword | 0.7778 | [0.6111 ; 0.9167] | 0.6893 | [0.5981 ; 0.7788] |
| dense | ALL | 0.7454 | [0.6204 ; 0.8611] | 0.6309 | [0.5455 ; 0.7159] |
| sparse | semantic | 0.6482 | [0.4259 ; 0.8338] | 0.5408 | [0.4140 ; 0.6594] |
| sparse | keyword | 0.9167 | [0.8056 ; 1.0000] | 0.7379 | [0.6550 ; 0.8126] |
| sparse | ALL | 0.7824 | [0.6528 ; 0.8935] | 0.6394 | [0.5571 ; 0.7204] |
| hybrid | semantic | 0.7407 | [0.5648 ; 0.9074] | 0.6039 | [0.4763 ; 0.7159] |
| hybrid | keyword | 0.9167 | [0.8056 ; 1.0000] | 0.7285 | [0.6447 ; 0.8048] |
| hybrid | ALL | 0.8287 | [0.7269 ; 0.9213] | 0.6662 | [0.5961 ; 0.7356] |

## Significativité (Wilcoxon signed-rank, paired par question — §3)

| Métrique | Comparaison | n | p-value | p < 0.05 | note |
|---|---|---:|---:|---|---|
| recall@5 | hybrid_vs_dense | 36 | 0.1875 | non | — |
| recall@5 | hybrid_vs_sparse *(best single)* | 36 | 0.3739 | non | — |
| ndcg@5 | hybrid_vs_dense | 36 | 0.5485 | non | — |
| ndcg@5 | hybrid_vs_sparse *(best single)* | 36 | 0.4684 | non | — |

## Interprétation (résumé — analyse complète dans RAPPORT_ANALYSE.md)

- Best single (NDCG ALL) : **sparse**.
- Le corpus est constitué d'extraits d'un **régulateur unique (BCT)** : les résultats mesurent l'adéquation question↔textes BCT, pas la généralité — limite §5 à porter au rapport final.
- Le set B (validation indépendant) confirme le classement global mais PAS le classement keyword (instable selon le jeu — voir `eval/README.md`).
- Valeurs absolues non comparables entre sets A et B (différentes constructions de questions).
