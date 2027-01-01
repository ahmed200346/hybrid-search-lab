# Skill: project_tracking

# Project Tracking — HybridSearch Lab

Liste des tâches et des phases (suivi d'avancement). Les protocoles du projet (qualité code, tests, éthique des données, évaluation, validation du corpus) sont définis par les skills **`.opencode/skills/`** (`code_quality`, `testing_strategy`, `data_ethics`, `evaluation_protocol`, `corpus_validation`) et documentés dans la documentation du repo (`README.md` racine, `TECHNIQUE.md`, README de module). Mise à jour après chaque tâche validée.

---

## Phase 0 — Mise en place

- [x] Tâches 0.1 — Environnement Python 3.12 : imports critiques OK
- [x] Tâches 0.2 — venv Python 3.12 + dépendances (DLL bloquées par Windows Defender → REST httpx)
- [x] Tâches 0.3 — Smoke Ollama : qwen3:8b + bge-m3 (embeddings 1024 dims)
- [x] Tâches 0.4 — Git + structure de dossiers (premier commit bbdca49)
- [x] Tâches 0.5 — Qdrant WSL 1.20.4 + collection `bct_chunks` (1024, Cosine, float32, index payload)

## Phase 1 — Corpus BCT

- [x] Tâches 1.1 — 19 PDF BCT collectés (sources officielles, provenance HTTP 200 + SHA-256 19/19)
- [x] Tâches 1.2 — Métadonnées enrichies `metadata.jsonl` (croisées page 1 ; correction tracée bct_2018_16→bct_2018_61)
- [x] Tâches 1.3 — Contrôle qualité : 19/19 texte natif, 0 scanné, 0 doublon
- [x] Tâches 1.4 — Corpus validé : `validation_report.md` GATE PASSED (13 thèmes, 2017-2025)

## Phase 2 — Ingestion

- [x] Tâches 2.1 — `pdf_parser.py` → 212 pages (nettoyage conservateur, idempotent)
- [x] Tâches 2.2 — `chunker.py` 500/75/50 → 212 chunks (scan PII, proxy mots)
- [x] Tâches 2.3 — Schéma Pydantic `chunk_schema.py` (invariants gelés + qdrant_payload)
- [x] Tâches 2.4 — **Jalon 1** : CLI « 19 docs → 212 chunks » + échantillons (seed 42)

## Phase 3 — Indexation double

- [x] Tâches 3.1 — `dense.py` : bge-m3 → Qdrant (REST httpx, uuid5) — 212/212 points green
- [x] Tâches 3.2 — `sparse.py` : BM25Okapi normalisation FR → JSON versionné (57 309 tokens, vocab. 4 133)
- [x] Tâches 3.3 — `reindex.py` idempotent (2 runs identiques, hash stable)
- [x] Tâches 3.4 — **Jalon 2** : CLI top-5 dense vs sparse (divergence/convergence observées)

## Phase 4 — Retrieval + API

- [x] Tâches 4.1 — `hybrid.py` : RRF pondérable (k=60 figé, module pur)
- [x] Tâches 4.2 — `POST /search` (dense|sparse|hybrid|hybrid_rerank) + `GET /health`
- [x] Tâches 4.3 — `POST /ingest` (PII block, 409 doublon, non-écrasement, sidecar sha256)
- [x] Tâches 4.4 — **Jalon 3** : même requête en 3 modes via Swagger (diff observable)

## Phase 5 — Génération RAG locale

- [x] Tâches 5.1 — `local_llm.py` (prompt strict, citations [S\<n\>], politique « local uniquement »)
- [x] Tâches 5.2 — `POST /ask` (sources + latences + audit `rag_queries.jsonl` rétention 30 j)
- [x] Tâches 5.3 — Paramètre `model` + `GET /models` (politique locale générique, `:cloud`/`-cloud` refusés)
- [x] Tâches 5.4 — **Jalon 4** : fidélité 4/5, refus 2/2 → trou Q3 corrigé (pool `max(10, 4×top_k)`)

## Phase 6 — Jeu de test & évaluation

- [x] Tâches 6.1 — 36 questions gelées (18 sémantiques + 18 mots-clés) + dev set 5 questions
- [x] Tâches 6.2 — Vérité terrain 145 annotations ; triple vérification ; gels `eval/v1` → `v1.1` → `v1.2` (hash 48a70548…)
- [x] Tâches 6.3 — `metrics.py` : Recall@5 / NDCG@5 (formules figées, gains linéaires)
- [x] Tâches 6.4 — `POST /evaluate` + artefacts `results_detailed.csv` / `summary_table.md`
- [x] Tâches 6.5 — **Jalon 5** : résultats honnêtes + IC 95 % + Wilcoxon (A : hybrid non sig. p≥0,19 ; B : p=0,0058)
- [x] Tâches 6.6 — Chunking étudié : Δ=+0,0000 → NE PAS ADOPTER (goulot inter-pages, 10/10 near-miss)

## Phase 7 — Frontend React

- [x] Tâches 7.1 — Scaffold Vite + client API typé + CORS restreint 5173
- [x] Tâches 7.2 — Search Playground (4 colonnes en parallèle)
- [x] Tâches 7.3 — Chat RAG (sources citées + latences + modèles locaux)
- [x] Tâches 7.4 — Benchmark Dashboard (Recharts lazy, runs réels `/evaluate`)

## Phase 8 — Rapport & documentation

- [x] Tâches 8.0 — Complément RAGAS (faithfulness 0,8464 / relevancy 0,7982, judge qwen3:8b local)
- [x] Tâches 8.1 — `TECHNIQUE.md` (choix de conception, limites, reproductibilité)
- [x] Tâches 8.1b — Récapitulatif pédagogique docx (local, personnel)
- [x] Tâches 8.2 — `RAPPORT_ANALYSE.md` (interprétation par catégorie)
- [x] Tâches 8.2b — Nettoyage README + jeu de test manuel (`test/`) + préparation workspace
- [x] Tâches 8.2c — Neutralisation du code (étape A) + quickstart README racine + redesign frontend (panneau métriques Chat RAG + boutons/chips)
- [x] Tâches 8.2d — Métriques PAR réponse dans le Chat RAG (demande utilisateur — niveau A+B choisi) : `POST /question-metrics` (R@5/NDCG réels si correspondance au jeu gelé 36q ou set B — k=5 figé, normalisation conservatrice pas de fuzzy, GT lecture seule) + `POST /evaluate-answer` (RAGAS à la demande — juge local qwen3:8b, coût mesuré ~100-380 s, NaN retry unique + consignation honnête, refus non évalués) + couverture des citations ([S<n>]) + panneau statique remplacé par les métriques dans les bulles + questions suggérées = textes exacts du jeu gelé ; 12 tests (125 passed exit 0, gates verts) ; réel : Q019 exact hybrid → matched R@5 1.0 / NDCG 0,922 = identique à results_detailed.csv ; docs alignées (backend/README section « Métriques par réponse », frontend/README, README racine, test/QUESTIONS)
- [x] Tâches 8.2e — README racine restructuré (demande utilisateur — « le setup doit être après l'architecture, avec lien du README pour chaque partie, car l'user n'aura pas mon Qdrant local ») : ordre vue générale → **architecture** → setup ; nouvelle section « 🧩 Du PDF aux chunks — chaque étape » (tableau gate → parsing → **chunking 500/75/50, overlap 75, jamais à cheval sur 2 pages, scan PII** → double index) ; note IMPORTANTE « **rien n'est pré-construit dans le dépôt** » (PDF/chunks/Qdrant/BM25 régénérés localement — l'user construit son propre Qdrant de zéro, étape 4 du démarrage rapide) ; carte des modules avec colonne « Détails » (liens backend/eval/data/frontend/test README) + ligne `test/` ajoutée (tableau doc ET carte) ; démarrage rapide déplacé après l'architecture ; 113→125 tests partout (root ×7, TECHNIQUE ×2, frontend/README, backend/README ×2, skill code_quality) — grep « 113 » = 0 dans les .md
- [x] Tâches 8.2f — Forme finale du dépôt GitHub (demande utilisateur — « logs et scripts hors repo, seulement code source + data + skills mentionnés dans README racine avec explication brief de chaque skill + mentionnement projet fait et validé par ces skills (vibe coding) ») : `scripts/` dés tracké (4 fichiers WSL/utilitaires — conservés en local pour la machine, `.gitignore` complété ; `logs/` + `.pytest_cache/` déjà exclus) → structure trackée finale = code source (backend, frontend, test, tests, eval) + data (manifestes + rapport gate) + `.opencode/skills/` (6 skills) + docs + requirements ; références `scripts/` réécrites partout (grep = 0) : README racine ×7 (démarrage rapide étape 3 → Docker, installation §3 Docker + alternative binaire officiel WSL + note « scripts hors dépôt », prérequis, arborescence, prérequis services), TECHNIQUE ×2 (limite infra + reproductibilité), backend/README ×2, test/QUESTIONS ×1 ; **section README racine « 🧠 Méthodologie de développement (skills) »** : tableau des 6 skills avec explication brève + NOTE « le projet a été fait et validé par ces skills » (vibe coding assisté — gates, gel avant métriques, éthique par conception) + TOC. Workspace propre.
- [x] Tâches 8.3 — **Push GitHub complet** ✅ *Validé 17/12/2026 (feu vert utilisateur « Maintenant pushez vers le github ») — pré-push : 99 fichiers trackés, grep sensible = 0 (aucun nom / chemin absolu perso dans le contenu), dépôt PUBLIC confirmé. Histoire propre : sauvegarde locale de l'ancienne histoire (ère Phase 0-1) sur la branche NON pushée `history-avant-push` → `git checkout --orphan clean-main` → **commit racine unique `fbc24f1`** (99 fichiers, 18 642 insertions — message descriptif complet, sans jargon phase/tâche) → `git checkout -B main` → **`git push --force origin main`** (`c3ad05b → fbc24f1`, forced update, exit 0). Vérification remote : `origin/main` = fbc24f1 ; racine GitHub = `.gitignore`, `.opencode`, `RAPPORT_ANALYSE.md`, `README.md`, `TECHNIQUE.md`, `backend`, `data`, `eval`, `frontend`, `requirements.txt`, `test`, `tests` (PAS scripts/, logs/, docx) ; `.opencode/skills/` = les 6 skills publiés. Dépôt : https://github.com/ahmed200346/hybrid-search-lab — suite backend 125 passed, gates verts au moment du push. **Phase 8 close (règle 6 : README racine déjà conforme DESIGN.md — restructuré en 8.2e : badges/TOC/sections/callouts, liens vérifiés, aucun vestige de l'ancien projet) → PROJET COMPLET : phases 0-8 toutes cochées et pushées.***

---

## Phase 9 — Advanced RAG : reranking & métriques IR (TERMINÉE)

- [x] Tâches 9.0 — Infrastructure reranker ✅ (Docker, port 8081, smoke OK)
- [x] Tâches 9.1 — Alignement modèles ✅ (qwen3.5:9b défaut, filtrage non-générateurs)
- [x] Tâches 9.2 — Métriques IR ✅ (Precision@5, MRR@5, Hit Rate@5, courbes)
- [x] Tâches 9.3 — Agrégation API + CSV/MD + question-metrics étendu ✅
- [x] Tâches 9.4 — Latences p50/p95 ✅ (collectées dans runs d'évaluation)
- [x] Tâches 9.5 — Règle de décision pré-enregistrée ✅ (avant mesure, publiée as-is)
- [x] Tâches 9.6 — Intégration reranker ✅ (mode hybrid_rerank, additif, baseline inchangée)
- [x] Tâches 9.7 — Tests reranker ✅ (MockTransport, 148 tests passés)
- [x] Tâches 9.8 — Mesure gelé A + validation B ✅ (reproductibilité confirmée)
- [x] Tâches 9.9 — Frontend ✅ (4e colonne Playground, dropdown Chat)
- [x] Tâches 9.10 — Documentation finale ✅

## 🔧 Amélioration post-Phase 9 : gestion automatique VRAM Ollama pour RAGAS

- [x] Tâches 9.11 — Gestion automatique VRAM Ollama avant RAGAS ✅ (`backend/generation/ollama_model_manager.py` — `unload_model()`/`load_model()` via `ollama stop`/`ollama pull` ; décharge le modèle de génération + le juge avant RAGAS, cohabite avec bge-m3 sur GPU 8 Go ; override `HSL_RAGAS_JUDGE_MODEL`)

---

## Phase 10 — Persistance des conversations (historique Chat RAG)

**Objectif** : permettre à l'utilisateur de retrouver ses conversations précédentes dans le Chat RAG (actuellement perdues au rechargement de la page). Stockage SQLite local dans `database/conversations.db` (à la racine du projet, **séparé de `data/` qui contient le corpus BCT et l'index Qdrant**).

- [x] Tâches 10.1 — Schéma SQLite + module d'accès aux données ✅ (`backend/api/conversation_store.py` — tables `conversations`/`messages` + CRUD ; `database/conversations.db` créé automatiquement au 1er démarrage, séparé de `data/`)
- [x] Tâches 10.2 — Endpoints API pour les conversations ✅ (`GET/POST /conversations`, messages, `PUT .../title`, `DELETE` ; modèles Pydantic + dépendance injectable `get_conversation_store`)
- [x] Tâches 10.3 — Intégration dans `/ask` ✅ (persistance automatique user + assistant ; création implicite de conversation si absent ; `conversation_id` dans `AskResult` / requête-réponse)
- [x] Tâches 10.4 — Frontend : barre latérale « Historique » ✅ (liste des conversations + bouton « Nouvelle conversation »)
- [x] Tâches 10.5 — Frontend : chargement d'une conversation existante ✅ (restauration complète des messages + métadonnées)
- [x] Tâches 10.6 — Frontend : création, renommage (✏️), suppression (🗑️) ✅ (sidebar + CSS hover ; TypeScript compile)
- [x] Tâches 10.7 — Tests unitaires : endpoints conversations + `/ask` ✅ (`tests/unit/test_conversations.py` ; fixes `Depends`/`Response`/`NameError`/dataclass frozen/création implicite)
- [x] Tâches 10.8 — Documentation README + gates qualité ✅ (README racine/backend/frontend ; black/ruff/mypy/pytest + tsc/oxlint)
- [x] Tâches 10.9 — Push GitHub final ✅ + post LinkedIn (brouillon fourni) *Push effectué et vérifié : commit **`8c73bb5`** (46 fichiers — 37 modifiés + 9 ajoutés dont `database/README.md`) → `origin/main` (`dc62b70..8c73bb5`, fast-forward sans force ; `git ls-remote origin main` confirme le remote à `8c73bb51cb3f…`). Inventaire conforme aux règles utilisateur : **pas de db / scripts / env / `.pytest_cache` / logs / models / PDF** — uniquement code source + data (manifestes `metadata.jsonl`/`validation_report.md`/`b*.jsonl`) + tests + skills/docs/eval. Audit contenu sensible (`Ahmed`/`C:\Users`) = **0 correspondance**. Suite **200/200** verte au moment du push. Post LinkedIn : brouillon fourni à l'utilisateur (à publier). **PROJET COMPLET : phases 0-10 toutes closeées et poussées — https://github.com/ahmed200346/hybrid-search-lab***

## 🔧 Correctifs post-10.8 (consolidés — validés terrain)

- [x] Tâches 10.7b–10.8b — Vague de correctifs post-10.8 ✅ *Persistance complète des métriques (colonne `metrics` JSON + migration auto + fusion clé par clé + **contrainte : évaluations échouées / `faithfulness` NaN jamais persistées** ; dont fix du bug endpoint `retrieval_judged` + test de régression) ; juge RAGAS **qwen3.5:9b** (A/B 0,875 vs 0,70 — 2b écarté ; `reasoning=False`, timeout 1200 s, `num_ctx=32768`) + libération VRAM automatique ; feature **« 📊 Juger le retrieval »** (`/evaluate-retrieval` — juge LLM + embeddings bge-m3, verdicts 0/1/2 par chunk, métriques normalisées [0,1], recall N/C honnête) ; unicité des conversations (par id, titre jamais clé) ; chips frontend (citations par chunk_id, retry honnête, restauration sans relance) ; limites GPU (≥ 8 Go VRAM, classe RTX 5050) documentées + tous les README à jour. **Validés terrain** : ADV-1/ADV-2 (RAGAS 0,667-0,933), Q003 (GT gelée Recall@5 0,000 vs jugement LLM Precision@5 1,000 — deux lentilles honnêtes, « goulot inter-pages »). Détails : README racine/backend/frontend, `TECHNIQUE.md`, `database/README.md`.*
- [x] Tâches 10.7y — Suite **200/200** : correctifs des 3 derniers échecs ✅ *CORS ×2 = pollution d'état global (`test_conversations` installait un mock dans `app.state.service` sans reset → `/health` propageait son `AssertionError` « chemin inattendu ») → fixture autouse de remise à zéro ; rerank = mock renvoyant un score normalisé alors que `reranker.py` applique la sigmoid à des **logits bruts** → mock en logits (`logit(p)=ln(p/(1-p))`, précédents `test_reranker.py`). Gates : black/ruff/mypy ✓ + pytest **200/200**.*

---

## 🔧 Phase 11 — Évaluation Benchmark Dashboard avec Hybrid Rerank (consolidé — validé terrain)

**Objectif** : le Benchmark Dashboard n'évaluait pas le 4ᵉ mode `hybrid_rerank` (ajouté en Phase 9 pour `/search` et `/ask` mais **absent du chemin `/evaluate` + du frontend**). Correction de bout en bout + migration du reranker sur GPU. Demandé par l'utilisateur (« le projet est incomplet, il manque l'évaluation avec Hybrid Rerank au dashboard benchmark »).

- [x] Tâches 11.1–11.6 — Correction + migration GPU + validation ✅ *Backend `backend/evaluation/evaluate_service.py` : `MODES += hybrid_rerank` (aggregate / latences p50-p95 / CSV / MD gèrent le 4ᵉ mode automatiquement) ; frontend `frontend/src/BenchmarkDashboard.tsx` : 4 modes (graphiques + tableau) ; tests `tests/unit/test_evaluate_endpoint.py` mis à jour → **200/200 vert (exit 0)**. **Diagnostic** « pas de hybrid_rerank au dashboard » = **processus backend périmé** (démarré avant l'édition du code) → simple redémarrage requis. **Migration GPU** : conteneur `reranker-bct` recréé avec `ghcr.io/ggml-org/llama.cpp:server-cuda` + `--gpus all` + `-ngl 99` → rerank 20 docs = **0,32 s** (vs ~25 s CPU, **~8×**), `/health` `reranker_error: null`. **Validation** : `/evaluate` gelé 36q → 144 recherches en **130,6 s**, `hybrid_rerank|ALL` NDCG 0.6662→**0.7309** / MRR 0.6866→**0.7602** (surclasse hybrid) ; set B 17q → Recall@5 **1.0** / NDCG 0.8448. Artefacts régénérés frozen + set B (4 modes cohérents). **README** : nouvelle capture dashboard (4 modes) + mention hybrid_rerank + commande Docker GPU + note repli CPU. **Test manuel utilisateur validé.***