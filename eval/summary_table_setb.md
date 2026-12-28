# Tableau récapitulatif — HybridSearch Lab

Jeu : **validation_set_b** (17 questions) · k=5 (figé par le protocole d'évaluation) · Recall@5 / NDCG@5 macro par mode × catégorie · généré le 2026-12-25 21:50 en 29 s.

| Mode | Catégorie | n | Recall@5 | NDCG@5 | Precision@5 | MRR@5 | Hit Rate@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | ALL | 17 | 0.8824 | 0.6752 | 0.1765 | 0.7667 | 0.8824 |
| dense | keyword | 8 | 0.7500 | 0.4998 | 0.1500 | 0.5875 | 0.7500 |
| dense | semantic | 9 | 1.0000 | 0.8310 | 0.2000 | 0.9259 | 1.0000 |
| hybrid | ALL | 17 | 0.8824 | 0.7795 | 0.1765 | 0.7941 | 0.8824 |
| hybrid | keyword | 8 | 0.7500 | 0.6635 | 0.1500 | 0.5625 | 0.7500 |
| hybrid | semantic | 9 | 1.0000 | 0.8827 | 0.2000 | 1.0000 | 1.0000 |
| sparse | ALL | 17 | 0.8235 | 0.7080 | 0.1647 | 0.6716 | 0.8235 |
| sparse | keyword | 8 | 0.6250 | 0.5993 | 0.1250 | 0.4479 | 0.6250 |
| sparse | semantic | 9 | 1.0000 | 0.8046 | 0.2000 | 0.8704 | 1.0000 |

## Latences de retrieval (p50/p95, ms)

| Mode | p50 ms | p95 ms |
|---|---:|---:|
| dense | 781.00 | 969.00 |
| hybrid | 781.00 | 828.00 |
| sparse | 0.00 | 16.00 |
