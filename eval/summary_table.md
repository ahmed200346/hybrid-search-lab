# Tableau récapitulatif — HybridSearch Lab

Jeu : **frozen** (36 questions) · k=5 (figé par le protocole d'évaluation) · Recall@5 / NDCG@5 macro par mode × catégorie · généré le 2026-12-25 21:55 en 58 s.

| Mode | Catégorie | n | Recall@5 | NDCG@5 | Precision@5 | MRR@5 | Hit Rate@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | ALL | 36 | 0.7454 | 0.6309 | 0.2111 | 0.6602 | 0.8611 |
| dense | keyword | 18 | 0.7778 | 0.6893 | 0.2111 | 0.7444 | 0.8889 |
| dense | semantic | 18 | 0.7130 | 0.5725 | 0.2111 | 0.5759 | 0.8333 |
| hybrid | ALL | 36 | 0.8287 | 0.6662 | 0.2278 | 0.6866 | 0.9444 |
| hybrid | keyword | 18 | 0.9167 | 0.7285 | 0.2444 | 0.7981 | 1.0000 |
| hybrid | semantic | 18 | 0.7407 | 0.6039 | 0.2111 | 0.5750 | 0.8889 |
| sparse | ALL | 36 | 0.7824 | 0.6394 | 0.2167 | 0.6329 | 0.8333 |
| sparse | keyword | 18 | 0.9167 | 0.7379 | 0.2444 | 0.8444 | 1.0000 |
| sparse | semantic | 18 | 0.6482 | 0.5408 | 0.1889 | 0.4213 | 0.6667 |

## Latences de retrieval (p50/p95, ms)

| Mode | p50 ms | p95 ms |
|---|---:|---:|
| dense | 765.50 | 829.00 |
| hybrid | 797.00 | 859.00 |
| sparse | 0.00 | 16.00 |
