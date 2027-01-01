# Tableau récapitulatif — HybridSearch Lab

Jeu : **frozen** (36 questions) · k=5 (figé par le protocole d'évaluation) · Recall@5 / NDCG@5 macro par mode × catégorie · généré le 2027-01-01 14:03 en 73 s.

| Mode | Catégorie | n | Recall@5 | NDCG@5 | Precision@5 | MRR@5 | Hit Rate@5 |
|---|---|---:|---:|---:|---:|---:|---:|
| dense | ALL | 36 | 0.7454 | 0.6309 | 0.2111 | 0.6602 | 0.8611 |
| dense | keyword | 18 | 0.7778 | 0.6893 | 0.2111 | 0.7444 | 0.8889 |
| dense | semantic | 18 | 0.7130 | 0.5725 | 0.2111 | 0.5759 | 0.8333 |
| hybrid_rerank | ALL | 36 | 0.8380 | 0.7314 | 0.2444 | 0.7616 | 0.8889 |
| hybrid_rerank | keyword | 18 | 0.9722 | 0.7969 | 0.2667 | 0.8426 | 1.0000 |
| hybrid_rerank | semantic | 18 | 0.7037 | 0.6659 | 0.2222 | 0.6806 | 0.7778 |
| hybrid | ALL | 36 | 0.8287 | 0.6662 | 0.2278 | 0.6866 | 0.9444 |
| hybrid | keyword | 18 | 0.9167 | 0.7285 | 0.2444 | 0.7981 | 1.0000 |
| hybrid | semantic | 18 | 0.7407 | 0.6039 | 0.2111 | 0.5750 | 0.8889 |
| sparse | ALL | 36 | 0.7824 | 0.6394 | 0.2167 | 0.6329 | 0.8333 |
| sparse | keyword | 18 | 0.9167 | 0.7379 | 0.2444 | 0.8444 | 1.0000 |
| sparse | semantic | 18 | 0.6482 | 0.5408 | 0.1889 | 0.4213 | 0.6667 |

## Latences de retrieval (p50/p95, ms)

| Mode | p50 ms | p95 ms |
|---|---:|---:|
| dense | 367.50 | 469.00 |
| hybrid_rerank | 1288.50 | 1609.00 |
| hybrid | 336.50 | 438.00 |
| sparse | 0.00 | 16.00 |
