# ⚙️ Backend — Pipeline, API et évaluation

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="python 3.12" />
  <img src="https://img.shields.io/badge/PyMuPDF-1.24.12-blue?style=for-the-badge" alt="PyMuPDF 1.24.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.115.6-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
</p>

<p align="center">
  <b>Du PDF réglementaire validé à la recherche hybride et au RAG local — pipeline complet, API et évaluation</b><br/>
  <i>Ingestion, double indexation (dense + sparse), fusion RRF, génération RAG citée, métriques gelées et significativité — 200 tests unitaires (services mockés)</i>
</p>

> [!NOTE]
> Ce module couvre l'ensemble du backend : ingestion (gate corpus, parsing, chunking), indexation double, retrieval + API, génération RAG locale et évaluation. Voir le [README racine](../README.md) pour l'architecture détaillée et [`data/README.md`](../data/README.md) pour le corpus.

<details>
<summary>📑 Table des matières</summary>

- [Fichiers du module](#-fichiers-du-module)
- [Outils utilisés](#-outils-utilisés)
- [PDF parsing](#-pdf-parsing)
- [Chunking](#-chunking)
- [Schéma Pydantic du chunk](#-schéma-pydantic-du-chunk)
- [Indexation dense](#-indexation-dense)
- [Indexation sparse](#-indexation-sparse)
- [Réindexation idempotente](#-réindexation-idempotente)
- [CLI test requête](#-cli-test-requête)
- [Fusion hybride RRF](#-fusion-hybride-rrf)
- [Endpoint /search](#-endpoint-search)
- [Endpoint /ingest](#-endpoint-ingest)
- [Génération RAG locale](#-génération-rag-locale)
- [Endpoint /ask](#-endpoint-ask)
- [Fidélité RAG — protocole et verdicts](#-fidélité-rag--protocole-et-verdicts)
- [Métriques d'évaluation](#-métriques-dévaluation)
- [Endpoint /evaluate](#-endpoint-evaluate)
- [Significativité et tableaux finaux](#-significativité-et-tableaux-finaux)
- [Étude du chunking (décision : ne pas ajuster)](#-étude-du-chunking-décision--ne-pas-ajuster)
- [Quick Start](#-quick-start)
- [Limites et vigilance](#-limites-et-vigilance)

</details>

---

## 📂 Fichiers du module

| Fichier | Rôle |
|---|---|
| `ingestion/validate_corpus.py` | Gate qualité du corpus (whitelist de sources, intégrité SHA-256, extractibilité, métadonnées vs page 1, rapport) |
| `ingestion/pdf_parser.py` | **Extraction texte page par page (PyMuPDF) + nettoyage conservateur** → `data/processed/pages.jsonl` |
| `ingestion/chunker.py` | **Découpage configurable (~500 mots, overlap 75) + injection métadonnées + scan PII** → `data/processed/chunks.jsonl` |
| `ingestion/chunk_schema.py` | **Schéma Pydantic formel du chunk** (invariants texte/métadonnées, payload Qdrant) |
| `retrieval/dense.py` | **Indexation dense** : embeddings bge-m3 (Ollama local) → points Qdrant `bct_chunks` (REST httpx) |
| `retrieval/sparse.py` | **Indexation sparse** : normalisation FR (accents/casse) + BM25 (`rank_bm25`) → `data/processed/bm25_index.json` |
| `retrieval/reindex.py` | **Réindexation complète idempotente** dense+sparse + purge des points Qdrant obsolètes |
| `retrieval/query_cli.py` | **CLI de test** : même requête → top-5 dense (Qdrant) vs sparse (BM25), sanity check visuel |
| `retrieval/hybrid.py` | **Fusion hybride RRF** pondérée (module pur, sans I/O) : plusieurs classements → un classement fusionné |
| `api/search_service.py` | **Orchestration requête** : dense (Ollama+Qdrant) / sparse (BM25) / hybrid (RRF) / hybrid_rerank (RRF + cross-encoder), découplée de FastAPI |
| `api/main.py` | **API FastAPI** : `POST /search` + `POST /ask` + `POST /ingest` + `POST /evaluate` + `GET /models` + `GET /health` + `GET/POST/PUT/DELETE /conversations*`, Swagger `/docs` |
| `api/ingest_service.py` | **Pipeline d'ingestion upload** : validation → parsing → chunking (PII block) → schéma → double indexation, traçabilité sha256 |
| `api/ask_service.py` | **Service RAG `/ask`** : retrieval → contexte → génération + sources + latences + log d'audit `rag_queries.jsonl` (rétention 30 j) + persistance conversations SQLite |
| `api/conversation_store.py` | **Persistance des conversations** : CRUD SQLite (conversations + messages), schéma `database/conversations.db`, indépendant du corpus BCT ; **métriques persistées** (colonne `metrics` JSON — RAGAS / question-metrics, migration `ALTER TABLE` automatique) |
| `generation/local_llm.py` | **Génération RAG locale** : prompt système strict, politique générique « modèle local au choix » (`:cloud`/`-cloud` refusés), contexte citable [S\<n\>] |
| `evaluation/metrics.py` | **Métriques Recall@5 / NDCG@5 + Precision@5 / MRR@5 / Hit Rate@5** (module pur, formules gelées inchangées, métriques complémentaires additives Phase 9.3) + latence ms par requête (Phase 9.4) |
| `evaluation/evaluate_service.py` | **Service `/evaluate`** : jeu gelé (ou validation B) × 4 modes (dense/sparse/hybrid/hybrid_rerank) → métriques par question → agrégat macro mode × catégorie → CSV + summary MD |
| `evaluation/significance.py` | **Significativité** : IC 95 % bootstrap 1000 questions (seed 42) + Wilcoxon paired (α=0,05) — module pur |
| `evaluation/jalon5_report.py` | **Runner des tableaux finaux** : lit les CSV détaillés → `statistical_tests.json` + summary tables enrichies |
| `evaluation/ragas_report.py` | **Complément RAGAS** (génération) : faithfulness / answer-relevancy, judge local (défaut **qwen3.5:9b** `reasoning=False` — run publié : qwen3:8b ; override `HSL_RAGAS_JUDGE_MODEL`), 0 télémétrie |
| `evaluation/question_metrics.py` | **Métriques de retrieval par question** (`/question-metrics`) : Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 + latency_ms réels si la question correspond au jeu gelé ou au set B (k=5 figé, normalisation conservatrice) |
| `evaluation/answer_metrics.py` | **RAGAS par réponse** (`/evaluate-answer`) : faithfulness / answer-relevancy d'un triple (question, réponse, contextes) — juge local, à la demande |

## 🧰 Outils utilisés

| Outil | Rôle précis ici | Fichiers concernés | Prérequis / version |
|---|---|---|---|
| **Python 3.12** (venv `env/`) | Interpréteur de tous les scripts et tests | Tout `backend/`, `tests/` | `.\env\Scripts\python.exe <script>` depuis la racine |
| **PyMuPDF** (`fitz`) | Ouverture des PDF, `get_text()` page par page, statistiques d'extractibilité du gate | `validate_corpus.py`, `pdf_parser.py` | `1.24.12` — sans stubs typés (`mypy --ignore-missing-imports`) |
| **Pydantic** | Schéma formel du chunk + invariants re-vérifiés à chaque chargement (dense, sparse, reindex) | `chunk_schema.py` (+ consommateurs) | `2.10.4` |
| **httpx** (REST) | Client HTTP vers Ollama et Qdrant ; `MockTransport` pour les tests sans réseau. Le client qdrant natif est écarté (DLL bloquées par Windows Defender) | `dense.py`, `reindex.py`, `query_cli.py`, services API | présent dans le venv |
| **Ollama** (service local) | **bge-m3** transforme chaque chunk/requête en vecteur 1024 dims ; un **modèle local au choix** (défaut qwen3.5:9b) génère les réponses RAG | indexation dense, `/search`, `/ask`, `/models`, `local_llm.py` | `ollama serve` → `localhost:11434` ; modèles `:cloud` **et** `-cloud` refusés |
| **Qdrant** (serveur WSL) | Moteur vectoriel dense : collection `bct_chunks` (1024, Cosine), dashboard, scroll/delete pour la synchro | `dense.py`, `reindex.py`, `query_cli.py` | `v1.20.4` sur `localhost:6333`, stockage `data/qdrant` |
| **rank_bm25** (`BM25Okapi`) | Scoring lexical BM25 sur les tokens normalisés FR des chunks | `sparse.py`, `reindex.py`, `query_cli.py` | `0.2.2` |
| **FastAPI + uvicorn** | API HTTP (6 endpoints), schéma OpenAPI natif (Swagger `/docs`), services injectables en test | `api/` | `fastapi 0.115.6`, `uvicorn 0.34.0` |
| **ragas + langchain-ollama** | Métriques de génération (faithfulness / answer-relevancy) avec juge LLM local — 0 télémétrie | `ragas_report.py` | `ragas 0.4.4`, `langchain-ollama 1.2.0` |
| **pytest** (+ `TestClient`) | Suite unitaire (fonctions pures + transports mockés + endpoints FastAPI — le test `/health` interroge Qdrant live) | `tests/unit/` (**200 tests**) | `pytest 8.3.4` — `python -m pytest tests/unit -q` |
| **ruff / black / mypy** | Gates qualité statique (lint, formatage, types) | Tous les `.py` | `ruff 0.8.1`, `black 24.10.0`, `mypy 1.13.0` |

> [!IMPORTANT]
> **Prérequis services avant `dense.py` / `reindex.py` / `query_cli.py` (mode dense)** : Ollama en service avec `bge-m3` **et** Qdrant démarré (Docker — voir README racine §Installation — ou binaire WSL local). Sans eux, les CLI échouent avec un message explicite (aucun fallback silencieux) ; `sparse.py` seul ne demande que Python + `rank_bm25`.

---

## 📄 PDF parsing

### 🔄 Flux

```
data/raw/metadata.jsonl (statuts ACCEPTED uniquement)
   → pour chaque PDF : PyMuPDF page.get_text() (ordre natif, pagination PDF)
   → nettoyage conservateur par page (voir règles ci-dessous)
   → métadonnées du manifeste injectées (doc_id, titre, type, numéro, date, thème)
   → data/processed/pages.jsonl (1 ligne JSON / page — 212 pages)
```

### 🧹 Règles de nettoyage (conservatrices)

Aucun contenu rédactionnel n'est supprimé ; seuls les artefacts de mise en page PDF sont traités :

1. Normalisation Unicode **NFC**, fins de ligne unifiées (`\r\n`/`\r` → `\n`).
2. **Césures de mots** en fin de ligne recollées (`établis-\nsements` → `établissements`) — lettres uniquement : les numéros (« 2018-\n61 ») restent intacts.
3. Espaces/tabulations multiples réduits à un espace, fins de ligne nettoyées.
4. **Folio de page isolé** retiré : ligne ne contenant que le numéro (≤3 chiffres) en toute première/dernière ligne non vide de la page.
5. Lignes vides multiples compactées (max. une ligne vide entre paragraphes).

> [!WARNING]
> Les en-têtes/pieds répétés **ne sont pas** supprimés globalement (risque d'effacer du contenu) : seul le folio isolé de bord de page est retiré.

### 📤 Sortie : `data/processed/pages.jsonl`

Une ligne JSON par page, dans l'ordre document/page du manifeste : `doc_id`, `page` (1-indexée), `text`, `chars`, plus les métadonnées du manifeste enrichi (`title`, `type`, `numero`, `circulaire_num`, `date_publication`, `theme`, `langue`, `file`). Comptes vérifiés : 19 documents → 212 pages conformes au manifeste ; re-run idempotent (hash stable).

## ✂️ Chunking

### 🔄 Flux

```
data/processed/pages.jsonl
   → scan PII/secrets par page (email, tél. international, IBAN/RIB, carte, identifiant)
   → politique warn (défaut corpus audité) | block (refus) | redact ([REDACTED])
   → fenêtres de mots par page (~500 tokens, overlap 75, queue <50 absorbée)
   → métadonnées injectées + article_num (heuristique) + offsets char
   → data/processed/chunks.jsonl (1 ligne JSON / chunk — 212 chunks)
```

- **« Token » = mot** (proxy déterministe) : aucun tokenizer externe, **aucun appel Ollama au chunkage** — l'embedding bge-m3 intervient à l'indexation.
- Un chunk ne traverse **jamais** une frontière de page (citation page exacte) ; les pages vides sont ignorées et comptées dans les stats.
- Config CLI : `--chunk-tokens` (défaut 500), `--overlap-tokens` (75), `--min-tokens` (50), `--pii-policy warn|block|redact`, `--boundary-mode word|sentence` (opt-in, voir l'étude du chunking plus bas). Pour toute donnée non auditée ou dépôt utilisateur, utiliser `block` (défaut de `/ingest`).
- Les logs CLI ne contiennent que des comptes (par doc/catégorie PII) — **jamais le texte des chunks ni les valeurs détectées**.

### 📤 Sortie : `data/processed/chunks.jsonl`

| Champ | Contenu |
|---|---|
| `chunk_id`, `doc_id`, `page`, `chunk_index` | Identifiant déterministe (`doc_p03_c000`…), pagination, rang global au document |
| `text`, `token_count`, `char_start`, `char_end` | Texte du chunk (tranche exacte de la page), proxy mots, offsets dans la page |
| `article_num` | Première mention « Article n° » / « Art. n° » du chunk (heuristique, peut être `null`) |
| `title`, `type`, `numero`, `circulaire_num`, `date_publication`, `theme`, `langue`, `file` | Métadonnées héritées de la page (validées par le schéma Pydantic) |

Résultats réels : 19 docs → 212 chunks (211 pages non vides ; une page vide ignorée avec warning), max 547 / moyenne 264,6 tokens, `text == page[char_start:char_end]` sur 212/212, scan PII sur les chunks : 3 emails fonctionnels (boîte publiée d'une circulaire), 0 détection à haut risque. Le CLI affiche des échantillons déterministes pour vérification manuelle : `chunker.py --samples 3 --seed 42`.

## 🧩 Schéma Pydantic du chunk

`ingestion/chunk_schema.py` formalise le contrat entre chunking, indexation et API :

- Modèle **`Chunk` gelé** (`ConfigDict(frozen=True)`) : même champs que la sortie du chunker, `date_publication` typée `date`, motifs stricts (`doc_id` `[a-z0-9_]+`, numéros `AAAA-NN`, langue `fr`…).
- **Invariants vérifiés à la validation** : texte non vide, `char_end > char_start`, `token_count` == nombre de mots, `circulaire_num == numero`, année de `date_publication` == année du numéro.
- Propriété **`id`** = alias court de `chunk_id` ; méthode **`qdrant_payload()`** = payload des points Qdrant (texte + métadonnées visualisables).
- Corpus réel : **212/212 chunks valides** via `Chunk.model_validate(...)` — la validation est rejouée à chaque chargement (dense, sparse, reindex).

## 🧠 Indexation dense

### 🔄 Flux

```
data/processed/chunks.jsonl
   → validation schéma Pydantic par chunk
   → Ollama local bge-m3 : 1 embedding (1024 dims) par chunk, séquentiel
   → point Qdrant : UUID déterministe (uuid5 du chunk_id) + vecteur + payload
   → collection bct_chunks (Qdrant WSL 1.20.4, stockage data/qdrant)
```

- **REST httpx des deux côtés** (Ollama `/api/embeddings`, Qdrant `/collections/.../points`) : le client qdrant natif a des DLL bloquées par Windows Defender dans cet environnement ; le serveur Qdrant WSL est joignable sur `localhost:6333`.
- **Local uniquement** : tout modèle `:cloud` est refusé ; le texte ne quitte pas la machine, aucun ré-entraînement, logs en comptes uniquement (jamais de texte ni de vecteur).
- **Idempotence par construction** : même `chunk_id` → même UUID de point ; un re-upsert écrase le point sans doublon.
- **Visualisation** : le dashboard Qdrant liste les points de `bct_chunks` (payload visible par point).
- Config CLI : `--chunks`, `--ollama-url`, `--model`, `--qdrant-url`, `--collection`, `--batch-size` (32), `--limit` (smoke test).

Résultat réel : **212/212 embeddings + upserts**, `points_count=212`, recherche de contrôle « règles de contrôle interne contre le blanchiment » → top-3 = `bct_2018_09` (0,742/0,718/0,653). Note : `indexed_vectors_count=0` — le seuil HNSW (10 000 par défaut) n'est pas atteint à 212 points, la recherche en scan complet reste exacte à cette échelle.

## 🔤 Indexation sparse

### 🔄 Flux

```
data/processed/chunks.jsonl
   → re-validation schéma Pydantic
   → normalisation FR : minuscules, sans accents, ° retiré
   → tokenisation [a-z0-9]+ (numéros hyphenés conservés, apostrophes séparatrices)
   → BM25Okapi (rank_bm25) sur les 212 documents tokenisés
   → data/processed/bm25_index.json (chunks + tokens ; BM25 reconstruit au chargement)
```

- **Persistance JSON, pas pickle** : charger un pickle = exécuter du code arbitraire — une faille avec `/ingest` ; le JSON est relisible et reconstruit un index aux scores identiques (vérifié).
- API : `build_index(chunks)`, `index.search(query, top_k=5)` (requête vide → `[]`), `index.save(path)` / `SparseIndex.load(path)` (version d'index explicite).

Résultat réel : 212 chunks, **57 309 tokens, vocabulaire 4 133**. Requêtes de contrôle — « blanchiment d'argent… » → top-3 `bct_2018_09`, « gouvernance des banques » → `bct_2021_05`, « TUNIBOR » → `bct_2018_12`, « paiement mobile domestique » → `bct_2020_11` en rang 2 (un chunk tarification partageant le vocabulaire « conditions » passe devant en BM25 pur — comportement lexical attendu, mesuré par l'évaluation). Rebuild idempotent (hash stable).

## 🔁 Réindexation idempotente

### 🔄 Flux

```
chunks.jsonl (validés schéma)
   → dense : embeddings bge-m3 locaux + upsert UUID déterministes
   → sparse : rebuild BM25 déterministe + sauvegarde JSON
   → sync Qdrant : scroll des ids existants, delete des seuls obsolètes
   → compte final vérifié (points == chunks attendus)
```

- **Une commande, deux index convergents** : un re-run écrase les mêmes points (UUID) et réécrit le même JSON BM25 — aucun doublon, aucun résidu. Non-atomicité assumée entre Qdrant et le fichier sparse : en cas d'échec intermédiaire, relancer converge vers l'état cible.
- **Purge sûre** : seuls les points absents des chunks courants sont supprimés ; avec `--limit` (smoke test), la purge est **désactivée**.

Résultat réel : deux runs complets identiques — `dense_upserted=212, stale_deleted=0, points_total=212`, hash BM25 stable ; l'ensemble des ids Qdrant est exactement égal aux UUID attendus des 212 chunks.

## 🔎 CLI test requête

### 🔄 Flux

```
même requête
   → DENSE  : Ollama bge-m3 (embedding question) → Qdrant search top-K
   → SPARSE : BM25 local (index rechargé) top-K
   → affichage côte à côte : rang, doc/page/article, score, extrait (240 car.)
```

- **Aucune fusion ici** : les deux classements sont montrés séparément et bruts — la fusion RRF est dans `hybrid.py`. Aucune persistance des requêtes/résultats.
- Précurseur terminal du Search Playground frontend.

Deux requêtes réelles de sanity check : *« règles de contrôle interne contre le blanchiment d'argent… »* → dense top-1 = en-tête de `bct_2018_09` (0,7422), sparse top-1 = questionnaire d'agrément `bct_2019_20` (31,90) — divergence lexicale/sémantique nette, exactement ce que la comparaison hybride doit arbitrer ; *« TUNIBOR contributions sous-jacentes… »* → dense et sparse **convergent** sur l'annexe TUNIBOR de `bct_2018_12` en tête des deux classements.

---

## 🧬 Fusion hybride RRF

### 🔄 Formule

```
score(chunk) = somme_i  w_i / (k + rang_i(chunk))     k = 60 (défaut, valeur classique RRF)
```

- **Rangs 1-based** : le 1er d'une liste reçoit `1/(k+1)` ; un même id répété dans une même liste ne compte qu'à son premier rang.
- **Variante pondérée** : `weights[i]` pondère la liste i (défaut 1.0 partout) — la pondération sera arbitrée par l'évaluation, pas devinée.
- **Départage déterministe** des égalités de score : score décroissant, puis meilleur rang, puis ordre de première apparition (liste dense d'abord). Détail honnête : avec k=60, deux documents présents en positions (1,2)/(2,1) ont des scores RRF **arithmétiquement égaux** — le tie-break explicite est donc indispensable et testé.

### 📦 API du module

| Fonction | Rôle |
|---|---|
| `reciprocal_rank_fusion(rankings, k=60, weights=None)` | Cœur générique : N classements d'`chunk_id` → `list[FusedHit]` (score + rangs par liste source) |
| `rrf_fuse(rankings, k=60)` | Alias simple, accepte des tuples `(id, score)` → `[(chunk_id, score)]` |
| `fuse_two(dense_ids, sparse_ids, …)` | Raccourci dense+sparse pour l'endpoint `/search` |

Module **pur** (aucune I/O, aucun log, aucune dépendance service) : il consomme des listes d'ids déjà classées.

Vérification sur données réelles (fusion des top-10 des requêtes de sanity check) : *« blanchiment… »* → la fusion place `bct_2018_09_p001_c000` (rangs 1,2 ; 0,03252) **devant** le top-1 sparse (rang 5 côté dense ; 0,03178) : l'arbitrage sémantique gagne — exactement l'effet attendu du RRF ; *« TUNIBOR… »* → convergence, fusion top-1 `bct_2018_12_p009_c000` (rangs 1,1).

---

## 🌐 Endpoint /search

### 🔄 Flux

```
POST /search {"query": "...", "mode": "dense|sparse|hybrid|hybrid_rerank", "top_k": 5}
   → SearchService (backend/api/search_service.py, découplé de FastAPI)
       dense  : bge-m3 (Ollama) → /points/query Qdrant
       sparse : BM25 local (index chargé à la demande, hits score 0 exclus)
       hybrid : pool profond max(10, 4×top_k) par source
                → fuse_two RRF → troncature top_k, rangs par source
   → 200 : results = [{rank, chunk_id, doc_id, page, score, text, article_num,
                       circulaire_num, ranks?}]  (exactement ≤ top_k, tous modes)
   → 400 requête blanche · 422 validation FastAPI (mode/top_k) · 502 service amont down
   GET /health : état + points_count Qdrant (degraded si Qdrant injoignable)
```

Décisions de conception :

- **Troncature `top_k` propre** : la fusion hybrid interne utilise les deux top-K complets, mais la réponse est tronquée à `top_k` dans les 4 modes (contrat uniforme pour Swagger et l'évaluation).
- **Bruit BM25 filtré au niveau service** : les hits à score 0 (aucun terme matché) ne sont pas retournés — l'index garde son comportement brut.
- **Un seul appel Ollama par requête hybrid** (points Qdrant réutilisés pour la conversion en hits).
- **Aucune persistance** des requêtes/résultats (l'audit `rag_queries.jsonl` concerne `/ask`, pas `/search`) ; erreurs Qdrant/Ollama → 502, jamais de fallback silencieux.

Vérification en conditions réelles (« règles de contrôle interne contre le blanchiment… », top-5) : dense top-1 `bct_2018_09_p001_c000` (0,7358) ; sparse top-1 `bct_2019_20_p006_c000` (31,90) ; **hybrid top-1 `bct_2018_09_p001_c000` (0,0325, `ranks={dense:1, sparse:2}`)** devant le top-1 sparse (`ranks={dense:5, sparse:1}`) — l'arbitrage RRF est observable directement dans la réponse. Rejouable dans Swagger (`/docs` → Try it out).

---

## 📥 Endpoint /ingest

### 🔄 Flux

```
POST /ingest (multipart : fichier PDF ≤ 20 Mo)
   → validations d'entrée : en-tête %PDF, taille, doc_id dérivé du nom
     (motif ^[a-z0-9_]+$, refus si déjà indexé → 409)
   → parsing PyMuPDF page par page + rejet « scan » (< 100 car./page)
   → chunking 500/75/50 avec scan PII en politique BLOCK
     (upload = donnée non auditée) → rejet 400, comptes par catégorie seulement
   → validation schéma par chunk
   → archivage : data/raw/uploads/<doc_id>.pdf + sidecar .json
     (sha256, horodatage, source « upload_api », pages/chunks — sans contenu)
   → ajout à chunks.jsonl → dense (bge-m3 → Qdrant) → rebuild BM25 complet
   → 200 : {doc_id, pages, chunks, dense_upserted, bm25_chunks_total, sha256}
```

Garde-fous et décisions :

- **Corpus BCT figé préservé** : un upload ajoute un document *distinct* (doc_id propre, `type: "upload"`), jamais d'écrasement (409 sur doublon) ; la vérité terrain reste ancrée sur les 19 documents gelés.
- **PII `block` par défaut** (contrairement au corpus audité en `warn`) : toute détection refuse le document avant toute écriture, sans jamais journaliser la valeur.
- Traversée de chemin neutralisée (`Path.stem`) ; non-atomicité assumée comme la réindexation : `reindex.py` fait converger dense+sparse.

Boucle E2E vérifiée en conditions réelles (puis retour à l'état gelé, hashs identiques) : doublon → 409 · upload réel 2 pages → 200 (2 chunks, dense_upserted=2) · `/search` hybrid retrouve le doc rangs 1-2 · email dans un PDF → 400 « compte seul », sans artefact · PDF quasi vide → 400 « scan ». **Limite découverte** : un email coupé par une césure de ligne (`@exa\ntmple.com`) n'est pas détecté par le regex PII — le scan porte sur le texte extrait, pas sur le brut.

---

## 🤖 Génération RAG locale

### 🔄 Flux

```
question + hits /search (n'importe quel mode)
   → passage_from_hit : chaque hit devient un passage étiqueté
   → build_context : "[S1] (circulaire n°2018-09, article 2, page 4, chunk …)\n<texte>"
   → generate_answer : Ollama /api/chat (stream=false, think=false, temp 0.1)
       avec le SYSTEM_PROMPT RAG strict (verbatim) :
       répondre uniquement d'après le contexte · citations systématiques ·
       refus explicite hors corpus · pas de conseil juridique · français
   → LLMResult(answer, model, refused)
```

Garde-fongs — **politique générique « local uniquement »** :

- **Tout modèle de l'Ollama local est sélectionnable** (aucun nom codé en dur — llama3, mistral, etc. fonctionnent s'ils sont installés) ; la liste dynamique vient de `/api/tags` (`list_local_models`) et est exposée par **`GET /models`** (source du dropdown Chat RAG). Les modèles **non générateurs** (embedding/reranking — familles `bge`, `*rerank*`, `*embed*`) et `:cloud` en sont exclus (Tâche 9.1) : `GET /models` ne liste que les modèles de génération ; un `/ask` direct avec un modèle non générateur renvoie un **400 explicite** « embedding/reranking » (au lieu du 502 documenté auparavant). Défaut `qwen3.5:9b` + fallback `qwen-16k` (contexte 16k) ; la génération n'impose **aucun `num_ctx`** — contexte par défaut d'Ollama (zone mesurée 4062-4065 tokens).
- **Conventions cloud refusées durement** : suffixes `:cloud` **et** `-cloud` (les DEUX conventions réellement observées sur la machine, ex. `gpt-oss:120b-cloud`) — double sécurité : filtrage à l'énumération + rejet nominal dans `validate_model`.
- **Pas de contexte → refus immédiat** : sans passage, pas d'appel modèle, la phrase stricte « Je ne trouve pas cette information dans le corpus BCT fourni. » est renvoyée telle quelle.
- Module **sans journalisation** : le log d'audit `logs/rag_queries.jsonl` est côté endpoint (`/ask`).

> [!NOTE]
> Limite assumée : la fidélité aux sources dépend du modèle choisi (les petits modèles inventent davantage). Le choix du modèle est audité ligne par ligne. Constat honnête mesuré : `qwen3.5:4b` n'a pas montré de gain de vitesse mesurable sur cette machine (génération 32,0 s vs 31,1 s pour `qwen3:8b`, même question) — le « fallback vitesse » reste une hypothèse, pas un acquis.

---

## 💬 Endpoint /ask

### 🔄 Flux

```
POST /ask {"question": "...", "mode": "dense|sparse|hybrid|hybrid_rerank", "top_k": 3,
           "model": "<nom d'un modèle de GET /models>"}  ← défaut qwen3.5:9b
   → AskService (backend/api/ask_service.py)
       1. retrieval   : SearchService.search (mode au choix)      → retrieval_ms
       2. contexte    : hits → passages étiquetés [S<n>]
       3. génération  : modèle local au choix /api/chat           → generation_ms
                        (validé contre GET /models avant tout appel)
   → 200 : {question, mode, model, refused, answer,
            sources: [{rank, chunk_id, doc_id, circulaire_num, article_num, page, score}],
            retrieval_ms, generation_ms, latency_ms}
   → audit : logs/rag_queries.jsonl (1 ligne par appel)
```

Traçabilité & audit :

- Champs du log : `{timestamp, question, mode, retrieved_chunks, answer, latency_ms, model, refused}` ;
- **Aucun texte de chunk journalisé** : `retrieved_chunks` = **ids uniquement** (vérifié par test) ; la réponse générée est journalisée (exigence d'audit) ;
- **Rétention 30 jours** : purge des entrées expirées à chaque écriture (lignes illisibles conservées, jamais perdues) ;
- `logs/` est gitignoré ; un échec d'écriture du log remonte en erreur (pas de fallback silencieux — l'audit fait partie du contrat) ; les refus sont audités aussi.

Appel réel mesuré (hybrid, qwen3:8b, question LAB-FT) : latences retrieval 17,4 s / génération 31,1 s / total 48,4 s (premier appel = warm-up bge-m3 + chargement qwen3), réponse citée `[S3]`, 3 sources, log d'audit conforme. Un modèle hors liste locale (ex. `gpt-oss:120b-cloud`) → **400 sans aucun appel modèle ni écriture d'audit**.

---

## 🔎 Fidélité RAG — protocole et verdicts

### 🔄 Protocole

5 questions métier (4 in corpus + 1 contrôle hors corpus) via `POST /ask` (hybrid, top-3, `qwen3:8b`), puis jugement de **fidélité** : chaque affirmation de la réponse est recroisée avec le texte réel des chunks cités (extraits relus depuis `chunks.jsonl`, vérification par phrases clés). Les requêtes/réponses sont auditées dans `logs/rag_queries.jsonl`.

### 📊 Verdicts (qwen3:8b, latences réelles)

| # | Question | Verdict fidélité | Latence gen |
|---|---|---|---|
| Q1 | Dispositifs de contrôle interne LAB-FT | ✅ Fidèle — les 7 dispositifs sont verbatim du chunk `bct_2018_09_p009_c000` (a–f) ; rapports [S2] ancrés. ⚠️ **Un embellissement mineur** : dernière phrase « services de paiement… » au lieu de « nature de leur activité » (confusion possible avec `bct_2024_02`) | 35,5 s |
| Q2 | TUNIBOR : publication + horaire contributions | ✅ Fidèle — « 11H » verbatim art. 16 (`p007`) ; « avant 10H45 » art. 14 (`p006`) corroboré par l'annexe « Horaire limite : 10H45 » (`p009`) | 4,6 s |
| Q3 | Question nommant explicitement « circulaire 2020-13 » | ⚠️ **Refus correct MAIS trou de retrieval** — `bct_2020_13` absent du top-3 alors que la question nomme le numéro ; contrôle : requête reformulée → le doc arrive rangs 1-3. La génération a été fidèle à son contexte (refus strict) ; c'est le retrieval qui a manqué | 2,6 s (refus) |
| Q4 | Gouvernance/gestion des risques banques | ✅ Fidèle — les 9 points vérifiés un à un dans `bct_2021_05_p024_c000` (art. 51-53) | 18,9 s |
| Q5 | Contrôle hors corpus | ✅ Refus strict verbatim | 2,9 s (refus) |

**Bilan honnête** : fidélité de génération **4/5** (Q1 : un embellissement mineur consigné), refus **2/2**, et une **découverte précieuse** : une question nommant explicitement un document peut rater le retrieval hybride — exactement le cas « mots-clés » que le jeu de test couvre. Les refus sont aussi les réponses les plus rapides (2,6-2,9 s vs 19-36 s).

> [!TIP]
> **Correctif pool de fusion (après verdicts)** : le diagnostic a montré que le trou venait du **pool de fusion trop peu profond** (chaque source remontait exactement `top_k` ; avec top-3, aucun chunk n'était présent dans les DEUX top-3, donc aucun bonus RRF de double présence ne s'appliquait — `bct_2020_13_p007`, solide milieu de liste des deux côtés (dense 4, sparse 4), perdait face à des rangs-1 mono-liste). Correctif générique : pool profond `max(10, 4 × top_k)` par source avant fusion, troncature finale inchangée (pratique RRF standard, aucune valeur tunée sur le cas observé). **Vérifié en réel** : le document manquant arrive aux **rangs 1-2** du hybrid top-3 et dans les sources `/ask` (plus de refus) ; non-régression : top-1 identiques sur les requêtes de référence.

---

## 📐 Métriques d'évaluation

### 📏 Formules (figées — `backend/evaluation/metrics.py`, module pur)

- **Recall@k** = |relevant ∩ top-k| / |relevant| — `relevant` = champ `relevant_chunks` du ground truth gelé `eval/v1.2` (chunks notés 2 « réponse directe », convention documentée)
- **NDCG@k** = DCG@k / IDCG@k avec **gains linéaires** (le protocole impose « gains = relevance_scores (0/1/2) », pas d'exponentiel) : `DCG@k = Σ rel_i / log2(i+1)` sur les k premiers ; IDCG = ordre idéal des scores
- Cas limites **documentés et testés** : relevant vide → 0.0 ; IDCG = 0 (aucun gain) → NDCG 0.0 ; retrieved < k → somme tronquée ; ids inconnus → gain 0 ; doublons → 1re occurrence seule

Validation : 10 tests unitaires — recall parfait = 1.0 ; NDCG gradué ≈ 1.0 avec DCG = 2/log2(2) + 1/log2(3) = 2,63 vérifié à la valeur ; NDCG sous-optimal recalculé à la main (≈ 0,8597) ; dédoublonnage ; k invalide ; `evaluate_question` au format exact du ground truth gelé.

---

## 📊 Endpoint /evaluate

### 🔄 Flux

```
POST /evaluate {"dataset": "frozen" | "validation_b"}
   → EvaluateService (backend/evaluation/evaluate_service.py, search_fn injectée)
       pour chaque question du jeu (défaut : gelé eval/v1.2, 36q) :
         dense + sparse + hybrid via SearchService (retries Ollama 500 transitoires)
         → metrics.evaluate_question (k=5 FIGÉ, pas de paramètre)
   → agrégation macro mode × catégorie + ALL
   → artefacts sur disque :
       eval/results_detailed.csv   (scores PAR question + retrieved_chunk_ids — anti-biais)
       eval/summary_table.md       (tableau mode × catégorie)
   → 200 : {dataset, n_questions, k, summary, csv_path, md_path, duration_s}
```

`dataset: "validation_b"` exécute le jeu de validation indépendant (17q) avec artefacts suffixés `_setb` — rôle distinct du jeu gelé, jamais mélangé.

Run endpoint réel : `POST /evaluate {"dataset": "frozen"}` → 200 en **≈130 s** (36q × 4 modes, 144 recherches — reranker GPU `bge-reranker-v2-m3`) ; **cohérence exacte avec le runner hors-endpoint** (dense 0,7454/0,6309 · sparse 0,7824/0,6394 · hybrid 0,8287/0,6662 · hybrid_rerank 0,8380/0,7309 — index déterministes, l'endpoint est reproductible) ; `results_detailed.csv` = 144 lignes + en-tête. Jeu gelé intact (hash `48a70548…`).

---

## 🧮 Métriques par réponse (Chat RAG)

Deux endpoints compagnons alimentent les métriques **par réponse** de l'interface chat :

- **`POST /question-metrics`** `{"question", "mode"}` → **Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 + latency_ms réels** si la question correspond (normalisation conservatrice, pas de fuzzy) à une question du jeu gelé `eval/v1.2` (36q) ou du set B (17q) : rejoue le retrieval en **k=5 figé** + `metrics.evaluate_question`, vérités terrain en **lecture seule** (gel intact). Sans correspondance → `matched: false` (« hors jeu » — honnête). `question_metrics.py` — search_fn injectée (testable sans index).
- **`POST /evaluate-answer`** `{"question", "answer", "source_chunk_ids"}` → **RAGAS à la demande** sur une réponse : faithfulness + answer-relevancy (chemin canonique ragas 0.4.4, juge local — défaut **qwen3.5:9b** `reasoning=False` — + embeddings bge-m3 — **coût mesuré ~2-5 min**, timeouts explicites 600 s / `num_predict` 8192 / `RunConfig(timeout=600)` : réponses longues × juge 9b = 4-5k tokens). La **VRAM est libérée avant l'évaluation** (`release_generation_models` : le modèle de chat est déchargé s'il diffère du juge ; si chat == juge, l'instance est réutilisée). Le juge 2b (~45-90 s) a été **écarté** : ~20-30 % d'échecs de conformité JSON mesurés — A/B sur entrée identique : faithfulness 0,70 (2b) vs **0,875 (9b)** ; override `HSL_RAGAS_JUDGE_MODEL`. NaN → retry unique puis null honnête (jamais d'imputation) ; refus stricts non évalués (pas de contexte). `answer_metrics.py` — runner injectable (testable sans ragas/Ollama).
- **`POST /conversations/{conv_id}/messages/{message_id}/metrics`** `{"ragas"?, "q_metrics"?, "retrieval_judged"?}` → **persistance des métriques** (204, fusion clé par clé — l'une n'écrase pas l'autre ; **contrainte : les évaluations ÉCHOUÉES ne sont jamais persistées** — `ragas` à `faithfulness` nulle filtré, idem `retrieval_judged` à `precision_at_k` nulle ; 404 message introuvable/autre conversation, 400 vide). `POST /ask` renvoie `message_id` (id DB de l'assistant) → le frontend enregistre RAGAS, question-metrics et retrieval jugé au calcul → **rechargement de page sans relance** de l'évaluation (juge 2-5 min). Colonne `metrics` JSON + migration automatique (`database/README.md`).
- **`POST /evaluate-retrieval`** `{"question", "source_chunk_ids"}` → **métriques de retrieval à la demande** — juge LLM (`qwen3.5:9b` — même juge que RAGAS, override `HSL_RAGAS_JUDGE_MODEL`) + embeddings `bge-m3` : verdicts de pertinence par chunk 0/1/2 (JSON contraint par grammaire `format="json"`, `think=false`, timeout 600 s, `num_ctx=32768`) + similarité cosinus → métriques normalisées [0,1] (precision@k, hit@k, MRR@k, NDCG@k gradé, similarité moy/max). **Recall@k non calculé** (exige la vérité terrain complète — omission consignée, jamais imputée). Pour les questions hors jeu gelé. Persisté via l'endpoint metrics (clé `retrieval_judged` — les échecs ne sont pas persistés). `retrieval_judge.py` — runner/service injectables (testables sans Ollama).

12 tests unitaires (total **200 passed**) : métriques recalculées à la main (Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5, latence ms), normalisation, retry NaN, 502, contexte manquant, reranker (MockTransport). Vérification réelle : Q019 (texte exact, hybrid) → `matched, R@5 1.0, NDCG 0.922, k=5` — **identique à `results_detailed.csv`** (retrieval déterministe).

---

## 🏁 Significativité et tableaux finaux

### 📏 Méthode

- **IC 95 %** : bootstrap 1000 rééchantillonnages **au niveau questions** (`scipy.stats.bootstrap`, percentile, seed 42) sur chaque cellule mode × catégorie — `significance.py` (module pur)
- **Wilcoxon signed-rank paired par question** (α = 0,05) : hybrid vs dense et hybrid vs sparse, par métrique et par set ; best single identifié par NDCG ALL
- Livrables : `eval/statistical_tests.json` + `summary_table.md` / `summary_table_setb.md` enrichis — runner reproductible : `python backend/evaluation/jalon5_report.py`

### 📊 Résultats honnêtes (jeu A gelé 36q + validation B 17q)

| Set | Best single (NDCG ALL) | hybrid vs dense | hybrid vs sparse |
|---|---|---|---|
| **A gelé (36q)** | sparse | R p=0,19 · N p=0,55 → **non sig.** | R p=0,37 · N p=0,47 → **non sig.** |
| **B validation (17q)** | sparse | R p=1,0 · **N p=0,0058 → significatif** | R p=0,32 · N p=0,15 → non sig. |

**Lecture (résumé — interprétation complète dans [`RAPPORT_ANALYSE.md`](../RAPPORT_ANALYSE.md))** :

- L'hybride reste le **meilleur estimateur global sur les deux sets** (A : 0,8287/0,6662 ; B : 0,8824/0,7795) — mais sur le jeu A gelé, **l'avantage n'est pas statistiquement significatif** (p ≥ 0,19) : n=36 questions ne permet pas de trancher au seuil de 0,05. C'est le résultat honnête que le protocole impose de publier, pas une décevante.
- Seul test significatif : **B, NDCG, hybrid vs dense (p=0,0058)** — l'apport de la fusion se voit surtout face au dense seul sur le set indépendant.
- **Best single = sparse sur les deux sets** (NDCG ALL) — cohérent avec la force lexicale du corpus (n° d'articles, montants) ; hybrid vs sparse jamais significatif.
- Limite portée : corpus **régulateur unique (BCT)** — les métriques mesurent l'adéquation question↔textes BCT, pas la généralité.

---

## ✂️ Étude du chunking (décision : ne pas ajuster)

### 🔬 Protocole

1. **Diagnostic corpus-seul** des échecs hybrid du jeu gelé : **10/10 near-misses** (toujours le bon document, mauvaise page) — **0 far-miss** → le goulot est intra-document, pas sémantique
2. **Règle de décision PRÉ-ENREGISTRÉE avant de mesurer** : adopter ssi dev macro R@5 ≥ +0,05 **et** A gelé ≥ -0,02 (sinon : ne pas ajuster)
3. **Candidat** : `boundary_mode="sentence"` ajouté au chunker (opt-in, défaut `word` = baseline gelée strictement inchangée) — fin de chunk recalée sur la fin de phrase la plus proche (±150 car.)
4. **Piège chunk_ids paré** : comparaison au **niveau page** (`doc_id|page`, invariant au découpage) via le pont `eval/ground_truth_pages_v1.json` ; dev set annoté (`eval/dev_ground_truth_v1.jsonl`)
5. Candidat indexé dans une **collection temporaire** `bct_chunks_cand` + BM25 séparé (live intact), mesuré, puis **supprimé**

### 📊 Mesures (page-level, macro R@5/NDCG@5)

| Jeu | Config | dense | sparse | hybrid |
|---|---|---|---|---|
| A gelé (36q) | baseline | 0,7454 / 0,6428 | 0,7824 / 0,6513 | 0,8287 / 0,6781 |
| A gelé (36q) | candidat | 0,7454 / 0,6428 | 0,7824 / 0,6513 | 0,8287 / 0,6781 |
| dev (5q) | baseline | 0,6000 / 0,5395 | 0,7000 / 0,6345 | 0,6000 / 0,6601 |
| dev (5q) | candidat | 0,6000 / 0,5395 | 0,7000 / 0,6345 | 0,6000 / 0,6601 |

**Δ = +0,0000 partout** → règle pré-enregistrée : **NE PAS ADOPTER**. Et le mécanisme l'explique : **211/212 chunks candidats sont identiques** à la baseline (seul un chunk recadré 500→492) — les pages de ce corpus sont déjà des chunks unitaires (moyenne 264 tokens, 5 chunks > 500 seulement), il n'y avait presque aucune frontière à recâbler.

### 💡 Conclusion honnête

L'hypothèse « le découpage est un goulot » est **réfutée par la mesure** : les échecs sont des **classements inter-pages** (mauvaise page du bon document) — un problème de rang/embedding, pas de frontière de chunk. Aucune variante de découpage maintenant les pages intactes ne peut le corriger. Le mode `sentence` reste livré (testé, opt-in, défaut inchangé) pour corpus futurs aux pages plus longues. Artefacts conservés : `eval/ground_truth_pages_v1.json`, `eval/dev_ground_truth_v1.jsonl` ; candidats supprimés, corpus live intact (hashs `d367fb9d…`/`be2930b0…` revérifiés après nettoyage).

---

## 🚀 Quick Start

Depuis la racine du repo :

```powershell
# Windows (venv du projet)
.\env\Scripts\python.exe backend\ingestion\pdf_parser.py
.\env\Scripts\python.exe backend\ingestion\chunker.py --samples 3 --seed 42
# Indexation (Ollama + Qdrant doivent tourner : ollama serve local, Qdrant via Docker — README racine)
.\env\Scripts\python.exe backend\retrieval\reindex.py     # idempotent : remplace dense.py + sparse.py
.\env\Scripts\python.exe backend\retrieval\query_cli.py --query "règles de contrôle interne contre le blanchiment d'argent" --top-k 5
# API HTTP (Ollama + Qdrant requis) → Swagger sur http://localhost:8000/docs
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api
```

```bash
# Linux/macOS
python backend/ingestion/pdf_parser.py
python backend/ingestion/chunker.py --samples 3 --seed 42
python backend/retrieval/reindex.py
python backend/retrieval/query_cli.py --query "règles de contrôle interne contre le blanchiment d'argent" --top-k 5
```

Sortie attendue sur le corpus (19 documents) :

```
Parsed 19 docs -> 212 pages | out=...\data\processed\pages.jsonl
Chunked 19 docs -> 212 chunks | out=...\data\processed\chunks.jsonl
Reindexed 19 docs -> 212 chunks (dense_upserted=212, stale_deleted=0, points_total=212) + BM25 saved
Built BM25 index: 19 docs -> 212 chunks | tokens=57309 vocab=4133 | out=...\data\processed\bm25_index.json
```

---

## ⚠️ Limites et vigilance

- **Page vide source** : une page du corpus (`bct_2019_09` p6) ne contient que le folio dans le PDF d'origine. Le parser la conserve (`chars=0`) avec warning explicite ; **le chunker l'ignore** (vérifié : 211 pages non vides chunkées sur 212).
- **Pas de structure logique fine** : fenêtres de mots par page, sans frontières de phrases/paragraphes ; `article_num` est une heuristique (première mention « Article n° » du chunk, pas nécessairement l'article porteur) ; un chunk ne chevauche jamais 2 pages (citation propre, mais article coupé en milieu de page possible). Le comptage reste un proxy **mots**, pas le tokenizer réel de bge-m3.
- **Configuration de découpage évaluée — décision : conserver 500/75** : le candidat « fins de phrase » a été mesuré sans aucun gain (211/212 chunks identiques ; Δ=0,0000) — les échecs sont des classements inter-pages, pas des frontières de chunk. Le mode `sentence` reste disponible (opt-in).
- **Échelle** : à 212 points, le seuil HNSW de Qdrant (10 000) n'est pas atteint — recherche dense en scan complet, exacte mais à réévaluer si le corpus grossit.
- **BM25 pur** montre ses limites lexicales (« conditions » : un chunk tarification passe devant le bon document) — la fusion RRF arbitre ces cas, l'évaluation les mesure.
- **Corpus figé** : le parser ne lit que les documents `ACCEPTED` du manifeste enrichi ; tout nouveau PDF doit d'abord passer le gate `validate_corpus.py` complet.
- **500 transitoires Ollama** à la bascule bge-m3 ↔ qwen3 en mémoire — retries intégrés aux scripts d'évaluation (comportement documenté, pas un défaut des modules).

---

<p align="center">
  ← Retour au <a href="../README.md">README racine</a> • Corpus : <a href="../data/README.md"><code>data/README.md</code></a> • Évaluation : <a href="../eval/README.md"><code>eval/README.md</code></a>
</p>
