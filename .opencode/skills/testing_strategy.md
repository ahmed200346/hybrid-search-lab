# Testing Strategy — HybridSearch Lab

**Purpose:** Détecter les régressions silencieuses dans un pipeline multi-étapes (PDF → chunks → double index → fusion → LLM) qui fausseraient les métriques d'évaluation.

---

## 1. Pyramide de tests

| Niveau | Cible | Outils | Vitesse | Couverture visée |
|--------|-------|--------|---------|------------------|
| **Unit** | Fonctions pures : chunker, normalisation FR, BM25 scoring, RRF fusion, métriques | `pytest` + `hypothesis` | < 1s/test | 90%+ code métier |
| **Intégration** | Ingestion complète 1 PDF → chunks indexés (FAISS + BM25) | `pytest` + fixtures | 5-10s/test | Chemins critiques |
| **Regression Éval** | `/evaluate` ≥ baseline connue | Script dédié + `pytest` | 30-60s | Jalon 5 non-régressif |
| **Smoke / E2E** | API `/search`, `/ask` répondent 200 + format valide | `httpx` + `pytest` | 10-20s | 3-5 scénarios |

---

## 2. Données de test (Fixtures)

### `tests/fixtures/mini_corpus/`
| Fichier | Description | Usage |
|---------|-------------|-------|
| `bct_2023_07_fraud.pdf` | Circulaire fraud (2-3 pages, texte natif) | Test ingestion nominal |
| `bct_2022_12_liquidity.pdf` | Circulaire liquidité (tableaux) | Test extraction tableaux |
| `bct_2024_01_governance.pdf` | Circulaire gouvernance (références croisées) | Test métadonnées article/n° |
| `scanned_sample.pdf` | 1 page image (simulé) | Test détection `texte_extractible=false` |

### `tests/fixtures/ground_truth_mini.jsonl`
```jsonl
{"id":"TQ01","question":"Quel est le seuil de liquidité LCR pour 2024 ?","category":"keyword","relevant_chunks":["chunk_bct_2022_12_art3_1"],"relevance_scores":{"chunk_bct_2022_12_art3_1":2}}
{"id":"TQ02","question":"Comment une banque doit-elle gérer le risque opérationnel ?","category":"semantic","relevant_chunks":["chunk_bct_2024_01_art5_1","chunk_bct_2024_01_art5_2"],"relevance_scores":{"chunk_bct_2024_01_art5_1":2,"chunk_bct_2024_01_art5_2":1}}
```
→ 5-10 questions pour dev set (hyperparam tuning) + regression tests

---

## 3. Tests Unitaires — Cas critiques

### `tests/unit/test_chunker.py`
```python
def test_chunk_size_respected():
    text = "mot " * 1000  # ~1000 tokens
    chunks = chunker.chunk(text, chunk_size=500, overlap=50)
    assert all(len(c.split()) <= 550 for c in chunks)  # marge tokenizer

def test_overlap_preserves_context():
    chunks = chunker.chunk("ARTICLE 1. Texte. ARTICLE 2. Suite.", chunk_size=10, overlap=5)
    assert any("ARTICLE 1" in c and "ARTICLE 2" in c for c in chunks)

def test_metadata_injected():
    chunks = chunker.chunk("...", meta={"doc_id": "bct_2023_07", "page": 3})
    assert all(c.meta["doc_id"] == "bct_2023_07" for c in chunks)
```

### `tests/unit/test_normalization_fr.py`
```python
@pytest.mark.parametrize("input,expected", [
    ("Circulaire N°2023-07", "circulaire n2023-07"),
    ("Article 4 bis", "article 4 bis"),
    ("Banque Centrale de Tunisie", "banque centrale de tunisie"),
    ("décret n° 2020-12", "decret n 2020-12"),
])
def test_bm25_normalize(input, expected):
    assert bm25_normalize(input) == expected
```

### `tests/unit/test_rrf_fusion.py`
```python
def test_rrf_basic():
    dense = [("A", 0.9), ("B", 0.8), ("C", 0.7)]
    sparse = [("B", 0.95), ("A", 0.6), ("D", 0.5)]
    fused = rrf_fuse([dense, sparse], k=60)
    # B premier dans sparse, A premier dans dense → B devrait gagner (rank 1 vs 2)
    assert fused[0][0] == "B"

def test_rrf_empty_list():
    assert rrf_fuse([[], [("A", 1.0)]]) == [("A", 1/61)]
```

### `tests/unit/test_metrics.py`
```python
def test_recall_at_k_perfect():
    assert recall_at_k({1,2,3}, [1,2,3,4,5], k=5) == 1.0

def test_ndcg_at_k_graded():
    relevant = {1: 2, 2: 1, 3: 0}
    retrieved = [1, 2, 3, 4, 5]
    # DCG = 2/log2(2) + 1/log2(3) ≈ 2 + 0.63 = 2.63
    # IDCG = même ordre → 1.0
    assert abs(ndcg_at_k(relevant, retrieved, k=5) - 1.0) < 0.01
```

### `tests/unit/test_reranker.py` (Phase 9 — `httpx.MockTransport`, aucun serveur live)
```python
def test_rerank_reorders_by_relevance():
    # /v1/rerank mocké : l'index 2 puis 0 en score décroissant
    transport = httpx.MockTransport(lambda req: httpx.Response(
        200, json={"results": [{"index": 2, "relevance_score": 0.97},
                               {"index": 0, "relevance_score": 0.12}]}))
    reranked = rerank(client=httpx.Client(transport=transport), query="...", hits=hits)
    assert [r.chunk_id for r in reranked] == ["c3", "c1"]

def test_reranker_down_explicite():
    # service indisponible (502/timeout) → erreur explicite, JAMAIS de fallback
    # silencieux (convention dense.py / local_llm.py : pas de dégradation muette)
    ...
```

### Métriques complémentaires (Phase 9) — valeurs de référence calculées à la main
```python
def test_mrr_premier_resultat_rang_2():
    # relevant = {c2}, retrieved = [c1, c2, ...] → RR = 1/2
    assert mrr_at_k({"c2"}, ["c1", "c2", "c3"], k=5) == 0.5

def test_hit_rate_aucun_pertinent():
    assert hit_rate_at_k({"c9"}, ["c1", "c2", "c3"], k=3) == 0.0
```

---

## 4. Tests d'Intégration

### `tests/integration/test_ingestion_pipeline.py`
```python
def test_full_ingestion_one_pdf(tmp_path, mini_pdf_path):
    # 1. Parse
    chunks = pdf_parser.parse(mini_pdf_path)
    assert len(chunks) > 0
    # 2. Chunk
    chunked = chunker.chunk_all(chunks, size=500, overlap=50)
    assert all("doc_id" in c.meta for c in chunked)
    # 3. Dense index
    dense_index = dense.build_index(chunked, embed_model="bge-m3")
    assert dense_index.ntotal == len(chunked)
    # 4. Sparse index
    sparse_index = sparse.build_index(chunked)
    assert len(sparse_index.documents) == len(chunked)
    # 5. Persistence round-trip
    dense.save(dense_index, tmp_path / "faiss")
    sparse.save(sparse_index, tmp_path / "bm25.pkl")
    loaded_dense = dense.load(tmp_path / "faiss")
    loaded_sparse = sparse.load(tmp_path / "bm25.pkl")
    assert loaded_dense.ntotal == dense_index.ntotal
```

---

## 5. Test de Régression Évaluation (Critique pour Jalon 5)

### `eval/baseline.json` (créé après 1er run réussi Jalon 5)
```json
{
  "version": "eval/v1",
  "date": "2026-12-20",
  "metrics": {
    "dense": {"semantic": {"recall@5": 0.62, "ndcg@5": 0.58}, "keyword": {"recall@5": 0.31, "ndcg@5": 0.28}},
    "sparse": {"semantic": {"recall@5": 0.41, "ndcg@5": 0.37}, "keyword": {"recall@5": 0.73, "ndcg@5": 0.69}},
    "hybrid": {"semantic": {"recall@5": 0.68, "ndcg@5": 0.64}, "keyword": {"recall@5": 0.76, "ndcg@5": 0.71}}
  }
}
```

### `tests/regression/test_eval_baseline.py`
```python
def test_no_regression_on_baseline():
    current = run_evaluation()  # appelle /evaluate ou metrics.py direct
    baseline = load_json("eval/baseline.json")
    for mode in ["dense", "sparse", "hybrid"]:
        for cat in ["semantic", "keyword"]:
            for metric in ["recall@5", "ndcg@5"]:
                cur = current[mode][cat][metric]
                base = baseline["metrics"][mode][cat][metric]
                # Tolérance -5 points absolus (pas relatif)
                assert cur >= base - 0.05, f"Régression {mode}/{cat}/{metric}: {cur:.3f} < {base:.3f} - 0.05"
```

---

## 6. Pre-commit Hook (`.pre-commit-config.yaml`)

```yaml
repos:
  - repo: local
    hooks:
      - id: pytest-unit
        name: pytest unit (fast)
        entry: pytest tests/unit -q --tb=short
        language: system
        types: [python]
        stages: [commit]
      - id: ruff
        name: ruff check
        entry: ruff check backend/
        language: system
        types: [python]
      - id: mypy
        name: mypy backend
        entry: mypy backend/
        language: system
        types: [python]
  - repo: https://github.com/psf/black
    rev: 24.10.0
    hooks:
      - id: black
        args: ["--line-length=100"]
```

> **Install** : `pip install pre-commit && pre-commit install`

---

## 7. CI Locale (Makefile / justfile)

```makefile
.PHONY: test test-unit test-integration test-eval lint

test-unit:
	pytest tests/unit -v

test-integration:
	pytest tests/integration -v

test-eval:
	pytest tests/regression/test_eval_baseline.py -v

test: test-unit test-integration test-eval

lint:
	ruff check backend/
	mypy backend/
	black --check backend/
```

---

## 8. Checklist par Phase

| Phase | Tests à écrire | Validation |
|-------|----------------|------------|
| **Phase 2** (Ingestion) | `test_chunker.py`, `test_pdf_parser.py` | `make test-unit` ✅ |
| **Phase 3** (Indexation) | `test_dense_index.py`, `test_sparse_index.py`, `test_persistence.py` | `make test-unit` + `test-integration` ✅ |
| **Phase 4** (Retrieval) | `test_rrf_fusion.py`, `test_search_endpoint.py` | `make test-unit` + `test-integration` ✅ |
| **Phase 5** (RAG) | `test_local_llm_prompt.py`, `test_ask_endpoint.py` | `make test-integration` ✅ |
| **Phase 6** (Éval) | `test_metrics.py`, `test_eval_baseline.py` + créer `baseline.json` | `make test-eval` ✅ (Jalon 5) |
| **Phase 9** (reranking) | `test_reranker.py`, nouvelles métriques (MRR / Precision@k / Hit Rate@k), extension endpoints search/ask | `make test-unit` ✅ |
| **Toutes phases** | Pre-commit passe | `git commit` sans erreur ✅ |

---

## Quand invoquer ce skill

| Phase | Moment | Invocation |
|-------|--------|------------|
| **Phase 2** (début) | Écriture premiers tests unitaires (chunker, parser) | `@testing_strategy` → suivre liste `tests/unit/` |
| **Phase 3** | Indexation dense/sparse + persistance | `@testing_strategy` → tests intégration ingestion complète |
| **Phase 4** | Fusion RRF + endpoint `/search` | `@testing_strategy` → tests unitaires RRF + API |
| **Phase 5** | Endpoint `/ask` + prompt RAG | `@testing_strategy` → test intégration RAG complet |
| **Phase 6** (fin) | Création `baseline.json` + test régression | `@testing_strategy` → valider `test_eval_baseline.py` passe |
| **Continu** | Pre-commit / CI locale | `@testing_strategy` → vérifier config `.pre-commit-config.yaml` + `Makefile` |