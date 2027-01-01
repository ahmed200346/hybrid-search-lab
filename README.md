# 🔍 HybridSearch Lab

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.115.6-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI" />
  <img src="https://img.shields.io/badge/Qdrant-1.20.4-336791?style=for-the-badge" alt="Qdrant 1.20.4" />
  <img src="https://img.shields.io/badge/Ollama-local%20(bge--m3%20%2B%20qwen3)-111111?style=for-the-badge" alt="Ollama local" />
  <img src="https://img.shields.io/badge/corpus-19%20docs%20BCT-2ea44f?style=for-the-badge" alt="corpus 19 documents BCT" />
  <img src="https://img.shields.io/badge/tests-200%20unitaires-8A2BE2?style=for-the-badge" alt="200 tests unitaires" />
</p>

<p align="center">
  <b>Recherche hybride (dense + sparse + RRF) et RAG local sur les PDF réglementaires de la BCT</b><br/>
  <i>Labo pédagogique 100 % local : index vectoriel Qdrant + BM25 + Ollama (bge-m3, qwen3.5:9b),
  évalué par Recall@5 / NDCG@5 sur un jeu de test gelé (36 questions) et un jeu de validation indépendant (17 questions).</i>
</p>

<details>
<summary>📑 Table des matières</summary>

- [Présentation du projet](#-présentation-du-projet)
- [Architecture détaillée](#-architecture-détaillée)
- [Démarrage rapide — tester le site web](#-démarrage-rapide--tester-le-site-web)
- [Outils et stack](#-outils-et-stack)
- [Installation, configuration et démarrage (de zéro)](#-installation-configuration-et-démarrage-de-zéro)
- [Interface web](#-interface-web)
- [Tests manuels](#-tests-manuels)
- [Résultats d'évaluation](#-résultats-dévaluation)
- [Documentation détaillée par module](#-documentation-détaillée-par-module)
- [Méthodologie de développement (skills)](#-méthodologie-de-développement-skills)
- [Limites connues](#-limites-connues)
- [Reproductibilité](#-reproductibilité)

</details>

---

## 🎯 Présentation du projet

HybridSearch Lab est un projet pédagogique complet : **recherche hybride** (dense + sparse + Reciprocal Rank Fusion) et **génération RAG**, sur **19 documents réglementaires de la Banque Centrale de Tunisie** (circulaires et décisions, 2017-2025), avec une **évaluation rigoureuse** — le tout 100 % local (Ollama + Qdrant), sans appel cloud ni télémétrie.

Ce que le projet démontre :

- **Comparaison de quatre modes de recherche** (dense bge-m3 / sparse BM25 / hybrid RRF / hybrid + rerank cross-encoder) sur un jeu de test **gelé** (36 questions, deux catégories : sémantique et mots-clés),
- **Évaluation anti-biais** : jeu gelé par tags git, jeu de validation indépendant (17 questions générées par LLM depuis des chunks tirés au sort, seed 42), intervalles de confiance 95 % (bootstrap), test de Wilcoxon apparié, résultats publiés tels quels,
- **RAG local à prompt strict** : réponses systématiquement citées (circulaire / article / page), refus hors corpus, audit des requêtes (rétention 30 jours),
- **Interface web complète** : Search Playground (4 colonnes), Chat RAG (sources + latences + modèles locaux + métriques par réponse + **historique des conversations persistant** SQLite), Benchmark Dashboard (runs réels),
- **Complément RAGAS** sur la génération (faithfulness / answer-relevancy, juge LLM local qwen3.5:9b).

**Statut du projet : complet** — pipeline, API, interface, évaluation et documentation livrés : **200 tests unitaires, suite entièrement verte (200/200)**, gates qualité (ruff / black / mypy côté Python ; tsc strict / oxlint côté frontend), reproductible de zéro (sections [Démarrage rapide](#-démarrage-rapide--tester-le-site-web) et [Installation](#-installation-configuration-et-démarrage-de-zéro)).

---

## 🏗️ Architecture détaillée

Pipeline en quatre temps — **PDF réglementaires → pages → chunks → double index (dense + sparse)** — exposé par une API FastAPI et une interface React, 100 % local :

```
data/raw/*.pdf (19 documents BCT officiels — gate qualité : whitelist, intégrité, métadonnées vs page 1)
   │  backend/ingestion/
   ├─ pdf_parser.py       → data/processed/pages.jsonl    (212 pages, PyMuPDF, nettoyage conservateur)
   ├─ chunker.py          → data/processed/chunks.jsonl   (212 chunks 500/75/50 mots, scan PII warn/block)
   └─ chunk_schema.py     → schéma Pydantic du chunk (invariants + payload Qdrant)
   │  backend/retrieval/
   ├─ dense.py            → Qdrant `bct_chunks` (embeddings bge-m3 1024 dims, REST httpx, UUID déterministe)
   ├─ sparse.py           → data/processed/bm25_index.json (BM25Okapi, normalisation FR, JSON versionné)
   ├─ reindex.py          → réindexation idempotente + purge des points obsolètes
   ├─ hybrid.py           → fusion RRF pondérable (k=60, module pur sans I/O)
   ├─ reranker.py         → client REST cross-encoder bge-reranker-v2-m3 (port 8081)
   └─ query_cli.py        → CLI top-K : même requête en dense vs sparse
   │  backend/generation/
   └─ local_llm.py        → qwen3.5:9b / qwen-16k via Ollama — prompt RAG strict, politique « local uniquement »
   │  backend/api/ (FastAPI, CORS restreint à localhost:5173)
   ├─ search_service.py   → POST /search (dense|sparse|hybrid|hybrid_rerank, pool hybrid max(10, 4×top_k))
   ├─ ask_service.py      → POST /ask (retrieval → contexte → génération + sources + latences, audit 30 j)
   ├─ ingest_service.py   → POST /ingest (upload PDF, PII block, corpus audité non écrasable)
   └─ main.py             → + POST /evaluate (jeu gelé ou validation B), POST /question-metrics,
                             POST /evaluate-answer (RAGAS par réponse), GET /models, GET /health
   │  backend/evaluation/
   ├─ metrics.py          → Recall@5 / NDCG@5 (gains linéaires, formules figées, module pur)
   ├─ evaluate_service.py → agrégation macro mode × catégorie + results_detailed.csv
   ├─ significance.py     → IC 95 % bootstrap 1000 questions (seed 42) + Wilcoxon paired (module pur)
   ├─ jalon5_report.py    → statistical_tests.json + summary tables enrichies
   ├─ ragas_report.py     → complément génération (faithfulness / answer-relevancy, ragas 0.4.4 local)
   ├─ question_metrics.py → métriques de retrieval PAR question (jeu gelé / set B, k=5 figé)
   └─ answer_metrics.py   → RAGAS PAR réponse (juge local, à la demande)
   │  eval/ (jeu gelé : 36 questions, 145 annotations 🔒 · validation indépendante : 17q · dev : 5q)
   │  frontend/ (React 19 + TypeScript 7 + Vite 8 + Recharts 3.11.3 en lazy)
   └─ SearchPlayground (4 colonnes) · ChatRag (sources + latences + modèles locaux + métriques par réponse) · BenchmarkDashboard
```

**Prérequis services** : Ollama `localhost:11434` (bge-m3, qwen3.5:9b, qwen-16k) · Qdrant `localhost:6333` (Docker ou installation manuelle WSL, stockage `data/qdrant/`) · backend `uvicorn` `127.0.0.1:8000` · frontend `npm run dev` `localhost:5173` · GPU **≥ 8 Go VRAM recommandé** (classe RTX 5050 — les latences et durées RAGAS publiées sont mesurées sur cette classe de matériel, cf. [TECHNIQUE.md](TECHNIQUE.md) §Limites connues).

### 🧩 Du PDF aux chunks — chaque étape

| Étape | Commande | Ce qu'elle fait | Sortie |
|---|---|---|---|
| 1. Gate corpus | `validate_corpus.py` | Whitelist des sources officielles (bct.gov.tn), intégrité SHA-256, métadonnées croisées avec la page 1 de chaque PDF | `metadata.jsonl` + `validation_report.md` |
| 2. Parsing PDF | `pdf_parser.py` | Extraction du texte page par page (PyMuPDF) + nettoyage conservateur (NFC, césures recollées, folios isolés) — aucun contenu rédactionnel supprimé | `pages.jsonl` (212 pages) |
| 3. **Chunking** | `chunker.py` | **Fenêtres de ~500 mots par page, overlap 75, queue < 50 mots absorbée** ; un chunk **ne chevauche jamais 2 pages** (citation de page exacte) ; scan PII (warn/block) ; « token » = proxy mots (pas de tokenizer externe) | `chunks.jsonl` (212 chunks) |
| 4. Double index | `reindex.py` | **Dense** : embeddings bge-m3 (1024 dims) → Qdrant (UUID déterministe) · **Sparse** : BM25Okapi normalisé FR → JSON versionné — idempotent, reconvergent | Qdrant `bct_chunks` (212 points) + `bm25_index.json` |

> [!IMPORTANT]
> **Rien n'est pré-construit dans le dépôt** : les 19 PDF (exclus du git), les chunks (`data/processed/`), l'index Qdrant (`data/qdrant/`) et le BM25 sont **régénérés localement** par ces quatre commandes (étape 4 du démarrage rapide) — chaque utilisateur construit **son propre Qdrant de zéro** (212 points). Détail : [`backend/README.md`](backend/README.md) · corpus : [`data/README.md`](data/README.md).

### 🗺️ Carte des modules

| Module | Rôle | Artefacts principaux | Détails |
|---|---|---|---|
| `backend/ingestion/` | Gate qualité du corpus, parsing PDF page par page, chunking 500/75/50 + scan PII, schéma Pydantic | `pages.jsonl`, `chunks.jsonl` (212 pages / 212 chunks) | [`backend/README.md`](backend/README.md) |
| `backend/retrieval/` | Double indexation : dense (bge-m3 → Qdrant) + sparse (BM25 FR), réindexation idempotente, fusion RRF | `bm25_index.json`, Qdrant `bct_chunks` (212 points) | [`backend/README.md`](backend/README.md) |
| `backend/generation/` | Génération RAG locale : prompt strict, citations [S\<n\>], politique « local uniquement » (`:cloud`/`-cloud` refusés) | — | [`backend/README.md`](backend/README.md) |
| `backend/api/` | API FastAPI : `/search` `/ask` `/ingest` `/evaluate` `/question-metrics` `/evaluate-answer` `/models` `/health` — Swagger `/docs`, CORS restreint | — | [`backend/README.md`](backend/README.md) |
| `backend/evaluation/` | Métriques Recall@5/NDCG@5, endpoint d'évaluation, IC 95 % + Wilcoxon, complément RAGAS, métriques par réponse | `statistical_tests.json`, `ragas_report.json` | [`eval/README.md`](eval/README.md) |
| `eval/` | Jeu de test gelé (36q, tag `eval/v1.2`), validation indépendante (17q), dev set (5q), artefacts de résultats | `ground_truth.jsonl`, `results_detailed.csv` | [`eval/README.md`](eval/README.md) |
| `data/` | Corpus BCT : 19 PDF officiels + manifestes + rapport du gate qualité | `metadata.jsonl`, `validation_report.md` | [`data/README.md`](data/README.md) |
| `database/` | Historique des conversations du Chat RAG (SQLite **runtime**, gitignoré — séparé du corpus BCT) | `conversations.db` (runtime) | [`database/README.md`](database/README.md) |
| `frontend/` | Interface React : Search Playground, Chat RAG, Benchmark Dashboard | — | [`frontend/README.md`](frontend/README.md) |
| `test/` | Jeu de test **manuel** de l'agent (questions du site + réponses de référence) | `QUESTIONS_TEST_MANUEL.md` | [`test/README.md`](test/README.md) |
| `tests/unit/` | 200 tests unitaires (services mockés — services mockés — exception : le test `/health` interroge Qdrant live) | — | [`TECHNIQUE.md`](TECHNIQUE.md) |

### 📂 Arborescence & rôles

```
HybridSearch/
├── backend/
│   ├── ingestion/          ← ⚙️ Le moteur amont : gate corpus, parsing PDF, chunking, schéma
│   ├── retrieval/          ← 🧭 La recherche : indexation dense/sparse, réindexation, CLI test, fusion RRF
│   ├── api/                ← 🌐 L'API HTTP : /search /ask /ingest /evaluate /question-metrics /evaluate-answer /models /health
│   ├── generation/         ← 🤖 La génération RAG locale (prompt strict, modèle local au choix)
│   └── evaluation/         ← 📊 L'évaluation : métriques, endpoint, significativité, RAGAS, métriques par réponse
├── data/
│   ├── raw/                ← 📥 La source : 19 PDF BCT officiels + manifestes + rapport de gate
│   ├── processed/          ← 📦 Les artefacts (régénérables, gitignorés) : pages, chunks, BM25
│   └── qdrant/             ← 🗄️ Le stockage vectoriel du serveur Qdrant (WSL)
├── database/               ← 💬 Historique des conversations du Chat RAG (SQLite runtime, gitignoré — schéma mermaid dans son README)
├── docs/screenshots/       ← 📸 Captures des 3 vues frontend (aperçu ci-dessous, section « Interface web »)
├── eval/                   ← 🎯 L'évaluation : jeu gelé 36q + validation indépendante 17q + dev 5q
├── test/                   ← 🧪 Jeu de test manuel de l'agent (README + scénario : questions + réponses de référence)
├── tests/unit/             ← 🧪 200 tests unitaires (services mockés)
└── frontend/               ← 🖥️ Le frontend React
    ├── src/api/client.ts       (client API typé — fetch natif, zéro dépendance)
    ├── src/App.tsx             (coquille : statut API/Qdrant/modèles + navigation 3 onglets + thème clair/sombre)
    ├── src/SearchPlayground.tsx (4 colonnes Dense/Sparse/Hybride/Hybride+Rerank, même requête)
    ├── src/ChatRag.tsx         (Q/R + sources citées + latences + métriques par réponse)
    └── src/BenchmarkDashboard.tsx (Recharts — run réel /evaluate, chunk lazy)
```

---

## ▶️ Démarrage rapide — tester le site web

Toutes les commandes pour passer d'un clone vierge au site en marche (détail complet et dépannage : [section Installation](#-installation-configuration-et-démarrage-de-zéro)) :

```powershell
# 1 — Environnement Python + requirements (une seule fois)
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt

# 2 — Ollama : service local + modèles (`ollama serve` à chaque session ; pulls une seule fois)
ollama serve
ollama pull bge-m3          # embeddings — 1024 dims (REQUIS pour la recherche)
ollama pull qwen3.5:9b      # génération RAG (REQUIS pour le Chat — défaut)
ollama pull qwen-16k        # optionnel — second modèle (contexte 16k)

# 3 — Qdrant (Docker — recommandé, cross-platform ; stockage persistant data/qdrant/)
docker run -d --name qdrant-hybridsearch -p 6333:6333 -p 6334:6334 -v ./data/qdrant:/qdrant/storage qdrant/qdrant

# 3.5 — Reranker bge-reranker-v2-m3 (Docker, conteneur isolé, port 8081)
#     Modèle local : bge-reranker-v2-m3 Q8_0 (GGUF 636 Mo, 568M params, arch bert)
#     Le GGUF doit être placé dans models/bge-reranker-v2-m3-Q8_0.gguf (extrait du blob Ollama pullé)
docker run -d --name reranker-bct --gpus all -p 127.0.0.1:8081:8081 -v ./models:/models:ro ghcr.io/ggml-org/llama.cpp:server-cuda -m /models/bge-reranker-v2-m3-Q8_0.gguf --reranking -ngl 99 -c 2048 -b 2048 -ub 2048 --host 0.0.0.0 --port 8081

# 4 — Corpus + index : reconstruction LOCALE de tout (PDF, chunks, Qdrant, BM25)
#     (déposer d'abord les 19 PDF BCT dans data/raw/ d'après le manifeste — les PDF sont exclus du git)
.\env\Scripts\python.exe backend\ingestion\validate_corpus.py   # gate qualité du corpus
.\env\Scripts\python.exe backend\ingestion\pdf_parser.py        # -> pages.jsonl (212 pages)
.\env\Scripts\python.exe backend\ingestion\chunker.py           # -> chunks.jsonl (212 chunks)
.\env\Scripts\python.exe backend\retrieval\reindex.py           # -> TON Qdrant local (212 points) + BM25

# 5 — Backend (terminal dédié — Ollama + Qdrant doivent tourner)
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api

# 6 — Frontend (autre terminal)
cd frontend
npm install          # une seule fois
npm run dev
```

→ Ouvrir **http://localhost:5173**. Vérifications : `http://localhost:8000/health` (API + Qdrant 212 points) · `http://127.0.0.1:8081/v1/rerank` (reranker) · Swagger `http://localhost:8000/docs` · barre de statut en haut de la page (API / Qdrant / modèles).

Pour tester l'agent lui-même (questions + réponses attendues) : dossier **[test/](test/README.md)**.

---

## 🧰 Outils et stack

| Outil | Rôle dans ce projet | Utilisé par | Version / prérequis |
|---|---|---|---|
| **Python 3.12** (venv `env/`) | Interpréteur de tous les scripts backend et tests | Tous les CLI `backend/` | venv du repo : `.\env\Scripts\python.exe <script>` |
| **PyMuPDF** (`fitz`) | Extraction du texte page par page + statistiques d'extractibilité du gate | `validate_corpus.py`, `pdf_parser.py` | `1.24.12` |
| **Pydantic** | Schéma formel et invariants du chunk (validation à chaque chargement) + corps/réponses de l'API | `chunk_schema.py`, services API | `2.10.4` |
| **httpx** (REST) | Appels HTTP vers Ollama et Qdrant — le client qdrant natif est écarté (DLL bloquées par Windows Defender) | `dense.py`, `reindex.py`, `query_cli.py`, services API | dépendance FastAPI/Ollama du venv |
| **Ollama** (local) | Inférence locale : **bge-m3** embeddings (1024 dims), **qwen3.5:9b** génération RAG (défaut) + qwen-16k (contexte 16k) | indexation dense, `/search`, `/ask`, `/models` | `ollama serve` → `localhost:11434` ; modèles `:cloud` et `-cloud` refusés ; embedding/reranker exclus de `GET /models` |
| **Qdrant** (serveur WSL) | Moteur vectoriel dense : collection `bct_chunks` (1024 dims, Cosine), dashboard de visualisation | `dense.py`, `reindex.py`, `/search` | `v1.20.4`, `localhost:6333`, stockage `data/qdrant` |
| **llama-server** (Docker) | Reranking local `bge-reranker-v2-m3` Q8_0 via REST `POST /v1/rerank` | `backend/retrieval/reranker.py`, mode `hybrid_rerank` | port `8081`, modèle `models/bge-reranker-v2-m3-Q8_0.gguf`, conteneur isolé |
| **rank_bm25** (`BM25Okapi`) | Index sparse lexical BM25 sur la normalisation FR des chunks | `sparse.py`, `reindex.py`, `/search` | `0.2.2` |
| **FastAPI + uvicorn** | API HTTP (8 endpoints), schéma OpenAPI natif (Swagger `/docs`), CORS restreint | `backend/api/` | `fastapi 0.115.6`, `uvicorn 0.34.0` |
| **ragas + langchain-ollama** | Complément d'évaluation de la génération (faithfulness / answer-relevancy), juge LLM local — 0 télémétrie | `ragas_report.py`, `answer_metrics.py` | `ragas 0.4.4`, `langchain-ollama 1.2.0` |
| **React 19 + TypeScript 7 + Vite 8 + Recharts 3.11.3** (Node 24) | Frontend local : client API typé, 3 vues, recharts en chunk lazy | `frontend/` | `npm run dev` → http://localhost:5173 |
| **pytest** (+ `hypothesis`, `MockTransport`, `TestClient`) | Suite unitaire (200 tests, services mockés) | `tests/unit/` | `pytest 8.3.4` |
| **ruff / black / mypy** | Gates qualité statique (lint, formatage, types) | Tous les `.py` | `ruff 0.8.1`, `black 24.10.0`, `mypy 1.13.0` |

---

## 🚀 Installation, configuration et démarrage (de zéro)

Procédure complète pour relancer ce projet **sur une machine vierge** (ou après suppression du workspace) — tout est reproductible depuis le dépôt + les sources publiques. **Le dépôt ne contient aucun artefact construit** (ni PDF, ni chunks, ni index Qdrant/BM25) : tout est régénéré par les étapes ci-dessous.

### 0. Prérequis

| Prérequis | Version utilisée ici | Rôle |
|---|---|---|
| **Python** | 3.12 (3.11+ recommandé — voir `requirements.txt`) | backend, pipeline, tests |
| **Node.js + npm** | Node 24 / npm 11 | frontend (Vite) |
| **Ollama** | [ollama.com](https://ollama.com) — service `localhost:11434` | embeddings **bge-m3** + génération **qwen3.5:9b** |
| **Qdrant** (serveur) | v1.20.4 — **Docker** (recommandé) ou binaire officiel (WSL/Linux) | index vectoriel dense, `localhost:6333` |
| **Reranker bge-reranker-v2-m3** | Docker — `ghcr.io/ggml-org/llama.cpp:server-cuda` (GPU : `--gpus all` + `-ngl 99`) | reranking cross-encoder local, port 8081 (mode `hybrid_rerank`) |
| **Docker / Docker Desktop** | — | chemin documenté : Qdrant et reranker en **conteneurs isolés** (stockage `data/qdrant/`, modèle `models/`) |

> [!NOTE]
> Le projet tourne **100 % en local** : aucun appel cloud (les modèles `:cloud` d'Ollama sont refusés par conception — voir `backend/generation/local_llm.py`).

### 1. Environnement Python

```powershell
py -3.12 -m venv env
.\env\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Ollama (modèles locaux)

```powershell
ollama serve                     # si pas déjà en service
ollama pull bge-m3               # embeddings — 1024 dims (REQUIS)
ollama pull qwen3.5:9b           # génération RAG (requis pour /ask — défaut)
curl http://localhost:11434/api/tags   # vérification
```

### 3. Qdrant (Docker — recommandé)

```powershell
docker run -d --name qdrant-hybridsearch -p 6333:6333 -p 6334:6334 -v ./data/qdrant:/qdrant/storage qdrant/qdrant
```

Dashboard : `http://localhost:6333/dashboard` — stockage persistant dans `data/qdrant/`.

Alternative **WSL/Linux sans Docker** : télécharger le binaire officiel depuis les [GitHub releases de Qdrant](https://github.com/qdrant/qdrant/releases) et le lancer en pointant le stockage vers `data/qdrant/` (selon la documentation officielle Qdrant).

### 3.5. Reranker bge-reranker-v2-m3 (Docker, conteneur isolé)

Le reranker est un **modèle local comme les autres** : GGUF `bge-reranker-v2-m3` Q8_0 (636 Mo, 568M paramètres, architecture `bert`, contexte 8K), quantifié depuis BAAI/bge-reranker-v2-m3. Il s'exécute dans son **propre conteneur Docker**, isolé de Qdrant, et est appelé par le backend en REST (`POST /v1/rerank`) — aucun partage de conteneur entre services.

```powershell
# Préparer le GGUF (une seule fois) : extrait du blob Ollama déjà pullé
# Le fichier doit se trouver à models/bge-reranker-v2-m3-Q8_0.gguf (636 Mo)
# — dossier models/ gitignoré (machine-local, reproductible via cette section).
# Intégrité vérifiée avant usage (voir skills data_ethics / corpus_validation) —
# SHA-256 attendu :
#   4bf51534d8d1aebced4de6eca4a8a39bd207170b42e3dcffa7718d194771a713
#   (contrôle : Get-FileHash models\bge-reranker-v2-m3-Q8_0.gguf)

# Lancer le conteneur reranker sur GPU (port 8081 ; offload complet des couches via -ngl 99)
docker run -d --name reranker-bct --gpus all -p 127.0.0.1:8081:8081 -v ./models:/models:ro ghcr.io/ggml-org/llama.cpp:server-cuda -m /models/bge-reranker-v2-m3-Q8_0.gguf --reranking -ngl 99 -c 2048 -b 2048 -ub 2048 --host 0.0.0.0 --port 8081
```

Vérification : `http://127.0.0.1:8081/v1/rerank` répond à un `POST` avec `query` + `documents`.

> [!NOTE] Image CUDA + repli CPU
> L'image `ghcr.io/ggml-org/llama.cpp:server-cuda` (~7 Go) est téléchargée au premier `docker run` (ou `docker pull ghcr.io/ggml-org/llama.cpp:server-cuda`). **Sans GPU NVIDIA**, utiliser l'image CPU `ghcr.io/ggml-org/llama.cpp:server` **sans** `--gpus all` ni `-ngl 99` — le mode `hybrid_rerank` fonctionne alors mais ~8× plus lentement (rerank de 20 documents ≈ 25 s sur CPU vs **0,32 s** sur GPU RTX 5050).

> [!NOTE]
> Les scripts utilitaires WSL utilisés pendant le développement sont volontairement **hors du dépôt** (chemins absolus machine-spécifiques) — Docker est le chemin documenté (une commande, cross-platform).

### 4. Corpus et index (depuis un clone vierge)

Les **PDF sont exclus du dépôt** (`.gitignore` : `data/raw/*.pdf`) — le manifeste `data/raw/metadata.jsonl` (19 documents BCT, gate qualité passé) est versionné, lui. Il faut donc :

1. déposer les **19 PDF BCT** dans `data/raw/` (noms de fichiers = colonne `file` du manifeste) ;
2. rejouer le pipeline dans l'ordre (détail de chaque étape : [Du PDF aux chunks](#-du-pdf-aux-chunks--chaque-étape)) :

```powershell
.\env\Scripts\python.exe backend\ingestion\validate_corpus.py   # gate qualité (whitelist, intégrité, métadonnées vs page 1)
.\env\Scripts\python.exe backend\ingestion\pdf_parser.py        # -> data/processed/pages.jsonl (212 pages)
.\env\Scripts\python.exe backend\ingestion\chunker.py           # -> data/processed/chunks.jsonl (212 chunks, scan PII warn)
.\env\Scripts\python.exe backend\retrieval\reindex.py           # dense bge-m3 -> Qdrant (212 points) + data/processed/bm25_index.json
```

`reindex.py` est **idempotent** (ré-exécutable sans doublons, purge les points obsolètes). Le jeu d'évaluation gelé est tagué **`eval/v1.2`** dans git (relecture : `git tag -l "eval/*"`).

### 5. Lancer le backend (API)

```powershell
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api
```

Vérifs : `http://localhost:8000/health` (statut + points Qdrant) · Swagger `http://localhost:8000/docs` (`/search`, `/ask`, `/ingest`, `/evaluate`, `/question-metrics`, `/evaluate-answer`, `/models`).

### 6. Lancer le frontend

```powershell
cd frontend
npm install          # une fois
npm run dev          # -> http://localhost:5173
```

Le backend n'accepte que les origines `localhost:5173` / `127.0.0.1:5173` (CORS restreint). Base API configurable via `VITE_API_URL` (défaut `http://localhost:8000`).

### 7. Vérifier que tout fonctionne

```powershell
.\env\Scripts\python.exe -m pytest tests\unit -q                                   # 200 tests (services mockés)
.\env\Scripts\python.exe backend\retrieval\query_cli.py --query "règles de contrôle interne blanchiment" --top-k 5
curl -X POST http://127.0.0.1:8000/evaluate -H "Content-Type: application/json" -d "{\"dataset\": \"frozen\"}"
```

### Notes de maintenance

- **`data/qdrant/`, `logs/`, `data/processed/`** : artefacts régénérables (gitignorés) — `reindex.py` reconverge Qdrant+BM25 ; `logs/rag_queries.jsonl` s'auto-purge à 30 jours.
- **Autre machine / autre OS** : mêmes étapes ; seul le choix Qdrant change (WSL vs Docker natif). Le chunker et la pipeline sont multiplateformes.
- **Qualité** : `npm run lint` + `npm run build` côté frontend ; `ruff` / `black` / `mypy` / `pytest` côté Python (versions épinglées dans `requirements.txt`).

---

## 🖥️ Interface web

Trois vues sur **http://localhost:5173** (statut API / Qdrant / modèles affiché en direct au montage, **thème clair/sombre commutable** et persisté, design moderne) :

| Vue | Rôle |
|---|---|
| **Search Playground** | Une requête → **4 colonnes Dense / Sparse / Hybride / Hybride+Rerank en parallèle** (un mode en échec n'emporte pas les autres), top-k 3/5/10, cartes de hits : rang, score, source (circulaire/doc/article/page/chunk), **rangs par source en hybrid**, score cross-encoder en hybrid+rerank, extrait dépliable |
| **Chat RAG** | Discussion question/réponse : dropdown des **modèles de génération locaux** (`GET /models` — embedding/reranker filtrés) + mode de retrieval, réponse **citée** avec badge pédagogique, **sources** (circ./article/page/chunk/score), **latences** retrieval/génération/total, refus signalés — **métriques par réponse** : Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 réels si la question appartient au jeu gelé (chip), couverture des citations, bouton « 🧮 Évaluer la réponse » (RAGAS à la demande, juge local qwen3.5:9b ~2-5 min) |
| **Benchmark Dashboard** | Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 par **4 modes (dense / sparse / hybrid / hybrid_rerank)** × catégorie (Recharts), alimentés par un **run réel de `/evaluate`** au clic (jeu gelé 36q ou validation 17q — aucun chiffre figé dans le bundle), tableau détaillé + pointeurs vers les artefacts IC 95 % / Wilcoxon. **Le mode `hybrid_rerank` (fusion RRF + reranker cross-encoder) est désormais évalué ici** — il surclasse `hybrid` sur le classement (NDCG/MRR) |

### 📸 Aperçu des trois vues

**🔎 Search Playground — une requête, quatre modes en parallèle**

![Search Playground : colonnes Dense (score cosinus), Sparse (BM25) et Hybride (RRF) sur une même requête LCB-FT](docs/screenshots/search-playground.png)

> À observer : le même hit nº1 (`bct_2018_09`, score dense 0,7140) remonte en hybride avec ses rangs par source (**dense 1 · sparse 2**) — l'arbitrage RRF est lisible sans quitter la page. La 4ᵉ colonne **Hybride + Rerank** (score cross-encoder) se trouve juste en dessous.

**💬 Chat RAG — réponse citée, historique persistant et métriques à la demande**

![Chat RAG : historique des conversations à gauche, réponse citée [S1] avec sources et boutons d'évaluation RAGAS / retrieval](docs/screenshots/chat-rag.png)

> À observer : la barre latérale (conversations persistées, restaurées au rechargement), la réponse **citée** avec badge pédagogique, les latences retrieval/génération, les sources (`chunk_id` + score + ✅ si citée dans la réponse) et les boutons **« Évaluer la réponse » (RAGAS)** et **« Juger le retrieval »**.

**📊 Benchmark Dashboard — les runs réels, aucun chiffre figé (4 modes dont hybrid_rerank)**

![Benchmark Dashboard : Recall@5 et NDCG@5 par mode (dense / sparse / hybrid / hybrid_rerank) et par catégorie, run réel de /evaluate](docs/screenshots/benchmark-dashboard.png)

> À observer : Recall@5 / NDCG@5 par **4 modes** × catégorie issus d'un **run réel** de `/evaluate` au clic (sélecteur : jeu gelé 36q ou validation indépendante 17q). **Le 4ᵉ mode `hybrid_rerank` (fusion RRF + reranker cross-encoder `bge-reranker-v2-m3`) est désormais évalué ici** : il remonte le chunk le plus pertinent en tête et surclasse `hybrid` sur le classement — NDCG 0,6662 → 0,7309 et MRR 0,6866 → 0,7602 sur le jeu gelé, Recall@5 1,0 sur le set B. Le tableau détaillé et les artefacts IC 95 % / Wilcoxon sont en dessous.

Chaque réponse du Chat RAG porte le badge : *🤖 modèle (local, Ollama) · 📚 corpus BCT · ⚠️ outil pédagogique — pas un avis juridique*.

---

## 🧪 Tests manuels

Le dossier **[`test/`](test/README.md)** contient le **jeu de test manuel** de l'agent — pour tout utilisateur vérifiant lui-même le site web : [`QUESTIONS_TEST_MANUEL.md`](test/QUESTIONS_TEST_MANUEL.md) (documentation du dossier : [`test/README.md`](test/README.md)) — requêtes Playground attendues, **9 questions Chat RAG avec réponses de référence vérifiées dans le corpus** (+ sources attendues), à poser aux **deux modèles qwen** (`qwen3.5:9b` et `qwen-16k:latest` — réponses proches mais jamais exactes), test de refus hors corpus et contrôle du Benchmark.

Exemples express :

| Onde | Exemple | Résultat attendu |
|---|---|---|
| Playground | « règles de contrôle interne blanchiment d'argent LAB-FT » | dense top-1 `bct_2018_09` (~0,74) ; sparse top-1 `bct_2019_20` (~32) ; **hybrid top-1 `bct_2018_09`** (rangs dense:1 / sparse:2) — l'arbitrage RRF est observable |
| Chat | « À quelle heure le TUNIBOR est-il publié chaque jour ouvré ? » | **11H du matin** (site BCT + Reuters/Bloomberg) — source attendue : circ. n°2018-12, article 16, page 7 ; chip 📊 Q019 : Recall@5 1,000 / NDCG@5 0,922 / Precision@5 1,000 / MRR@5 1,000 / Hit Rate@5 1,000 |
| Chat (refus) | « Quel est le salaire du gouverneur de la BCT ? » | **refus strict** (information hors corpus) — signalé visuellement |

---

## 📊 Résultats d'évaluation

**Retrieval** — Recall@5 / NDCG@5 (macro, k=5 figé) sur le jeu gelé A (36q) et la validation indépendante B (17q) :

| Set | Mode | Recall@5 | NDCG@5 |
|---|---|---:|---:|
| A gelé (36q) | dense | 0,7454 | 0,6309 |
| | sparse | 0,7824 | 0,6394 |
| | hybrid | 0,8287 | 0,6662 |
| | **hybrid_rerank** | **0,8380** | **0,7309** |
| B validation (17q) | dense | 0,8824 | 0,6752 |
| | sparse | 0,8235 | 0,7080 |
| | hybrid | 0,8824 | 0,7795 |
| | **hybrid_rerank** | **1,0000** | **0,8448** |

*`hybrid_rerank` (4ᵉ mode, **adopté Phase 11** — règle pré-enregistrée NDCG ≥ +0,03 satisfaite : +0,065 sur A) nécessite le reranker cross-encoder `bge-reranker-v2-m3` (conteneur Docker, port 8081) — mode **additif opt-in** ; la baseline `hybrid` reste le mode par défaut (`/search`, `/ask`). Meilleur classement : NDCG 0,6662 → 0,7309 (A) et Recall@5 1,0 (B), MRR 0,6866 → 0,7602 (A).*

> [!NOTE]
> **Métriques complémentaires (Phase 9.3)** : `Precision@5`, `MRR@5` et `Hit Rate@5` sont également collectées pour chaque question/mode dans `eval/results_detailed.csv` et `eval/summary_table.md` — additif, formules Recall@5 / NDCG@5 gelées inchangées. MRR@5 est la métrique clé pour évaluer le gain du reranking (position du premier résultat pertinent).
> **Latences (Phase 9.4)** : `latency_ms` par question/mode dans le CSV, et p50/p95 par mode dans `summary_table.md` (LLMOps).

**Génération (complément RAGAS)** — judge qwen3:8b local (run publié, artefacts inchangés), subset 10 questions, mode hybrid top-3 : **faithfulness 0,8464** (9 scorées ; un NaN consigné honnêtement) · **answer-relevancy 0,7982** (10/10). Le défaut du juge est depuis **qwen3.5:9b** (même classe — validé terrain : faithfulness 0,867 sur réponse complexe ; l'intermède qwen3.5:2b a été écarté : ~20-30 % d'échecs de conformité JSON mesurés, A/B sur entrée identique 0,70 vs 0,875).

> [!IMPORTANT]
> **Lecture honnête** : l'hybride est le meilleur estimateur **global sur les deux jeux**, mais son avantage n'est **pas statistiquement significatif sur A** (n=36, Wilcoxon p ≥ 0,19) ; seul test significatif du projet : B, NDCG, hybrid vs dense (p=0,0058). Le classement « mots-clés » est instable selon le jeu. Valeurs absolues non comparables entre A et B — seuls les classements le sont. Interprétation complète par catégorie : **[RAPPORT_ANALYSE.md](RAPPORT_ANALYSE.md)**.

---

## 📚 Documentation détaillée par module

| Partie | Documentation | Contenu |
|---|---|---|
| 🗄️ **Données / corpus** | [`data/README.md`](data/README.md) | Sources (whitelist BCT), diversité des 19 documents, rôle de chaque fichier, éthique, process de gate |
| ⚙️ **Backend** | [`backend/README.md`](backend/README.md) | Ingestion (dont le chunking en détail), indexation double, fusion RRF, API, génération RAG, évaluation — flux, commandes, décisions et limites |
| 🎯 **Jeu de test & évaluation** | [`eval/README.md`](eval/README.md) | Questions (36 gelées + 17 validation + 5 dev), conformité du protocole, process de gel, jeux de résultats |
| 🖥️ **Frontend React** | [`frontend/README.md`](frontend/README.md) | Client API typé, coquille applicative, quick start, CORS restreint |
| 🧪 **Test manuel de l'agent** | [`test/README.md`](test/README.md) | Scénarios de test du site web : questions + réponses de référence vérifiées dans le corpus |
| 🔧 **Référence technique** | [`TECHNIQUE.md`](TECHNIQUE.md) | Choix de conception argumentés, limites connues, reproductibilité |
| 📊 **Rapport d'analyse** | [`RAPPORT_ANALYSE.md`](RAPPORT_ANALYSE.md) | Interprétation des résultats par catégorie (sémantique / mots-clés), significativité, pistes d'amélioration |

---

## 🧠 Méthodologie de développement (skills)

Ce projet a été **construit et validé par des skills de développement** — une démarche de « vibe coding » assistée où l'IA exécute et les skills imposent la rigueur : aucune tâche n'est validée sans passer les gates correspondants (tests, qualité statique, protocole d'évaluation gelé, éthique des données). Les 6 skills sont versionnés dans **[`.opencode/skills/`](.opencode/skills/)** :

| Skill | Explication brève |
|---|---|
| [`project_tracking`](.opencode/skills/project_tracking.md) | Suivi tâche par tâche (`Tâches i.j`) : chaque tâche validée est consignée avec ses preuves — la liste de tâches + phases fait foi de l'avancement |
| [`code_quality`](.opencode/skills/code_quality.md) | Gates de qualité statique avant toute validation : `py_compile` / ruff / black / mypy (Python), tsc strict + oxlint (frontend) — verdicts consignés par tâche |
| [`testing_strategy`](.opencode/skills/testing_strategy.md) | Pyramide de tests anti-régression silencieuse : unitaires (services mockés — aucun Ollama/Qdrant live), intégration, régression d'évaluation, smoke E2E — **200 tests** |
| [`data_ethics`](.opencode/skills/data_ethics.md) | Éthique des données : 100 % local (modèles `:cloud`/`-cloud` refusés), scan PII avant chunking (blocage sur upload), audit des requêtes `/ask` (rétention 30 j), badge pédagogique |
| [`evaluation_protocol`](.opencode/skills/evaluation_protocol.md) | Protocole d'évaluation anti-biais : métriques figées (Recall@5 / NDCG@5, k=5), jeu de test **gelé avant toute métrique** (tags git), IC 95 % + Wilcoxon, aucun tuning sur le test |
| [`corpus_validation`](.opencode/skills/corpus_validation.md) | Quality gate du corpus : whitelist des sources officielles (bct.gov.tn), intégrité SHA-256, métadonnées croisées avec les PDF réels (page 1), statuts + rapport |

> [!NOTE]
> **Le projet a été fait et validé par ces skills** : chaque phase livre ses preuves (200 tests, artefacts, gates verts), l'évaluation est gelée avant toute métrique, et l'éthique (local uniquement, PII, audit) est appliquée par conception. C'est cette méthodologie qui rend les résultats crédibles — publiés tels quels, limites consignées ([`TECHNIQUE.md`](TECHNIQUE.md)).

---

## ⚠️ Limites connues

Résumé — le tableau complet (15 limites, par domaine) est dans [`TECHNIQUE.md`](TECHNIQUE.md) :

- **Corpus** : régulateur unique (BCT) — les métriques mesurent l'adéquation question↔textes BCT, pas la généralité ;
- **Statistique** : avantage hybrid non significatif sur A (n=36) ; classement keyword instable entre jeux ;
- **Retrieval** : goulot mesuré = classement **inter-pages** (10/10 échecs « near-miss » — bon document, mauvaise page) ; l'hypothèse chunking a été réfutée par la mesure (décision « ne pas ajuster ») ;
- **Génération** : fidélité dépendant du modèle local choisi ; un modèle d'embedding (bge-m3) sélectionné dans `/models` échoue en 502 (Ollama refuse la génération) ;
- **Méthode** : accord inter-annotateurs (κ) impossible en lab mono-personne — mitigé par triple vérification LLM + relecture ; jeu de validation B annoté par règles + juge.

---

## 🔁 Reproductibilité

```bash
# évaluation (serveurs requis)
.\env\Scripts\python.exe -m pytest tests\unit -q                                  # 200 tests
curl -X POST http://127.0.0.1:8000/evaluate -H "Content-Type: application/json" -d "{\"dataset\": \"frozen\"}"
.\env\Scripts\python.exe backend\evaluation\jalon5_report.py                      # IC 95 % + Wilcoxon
.\env\Scripts\python.exe backend\evaluation\ragas_report.py                       # complément RAGAS
```

**Repères figés** : jeu gelé `eval/v1.2` (hash `48a70548…`, 36 questions, 145 annotations) · corpus `chunks.jsonl` `d367fb9d…` · index BM25 `be2930b0…` · Qdrant 212 points · tags git `eval/v1`, `eval/v1.1`, `eval/v1.2` · versions : Python 3.12, ragas 0.4.4, numpy 2.2.6, scipy 1.14.1, fastapi 0.115.6, Qdrant 1.20.4 (WSL), React 19.3.1, Vite 8.4.3, Recharts 3.11.3.
