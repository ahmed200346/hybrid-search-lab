# 🔧 Référence technique — HybridSearch Lab

<p align="center">
  <b>Choix de conception argumentés et limites connues — le document de référence ingénieur du projet.</b>
</p>

<p align="center">
  <i>L'architecture détaillée vit dans le <a href="README.md">README racine</a> ; ce document couvre le pourquoi des décisions, les limites assumées et la reproductibilité.</i>
</p>

---

> [!NOTE]
> Ce document complète le [README racine](README.md) (architecture détaillée, installation, résultats) et les README de module
> ([`backend/`](backend/README.md) · [`frontend/`](frontend/README.md) · [`eval/`](eval/README.md) · [`data/`](data/README.md)).
> Tous les chiffres cités sont réels et traçables dans les artefacts du repo (aucune invention).

---

## 🧭 Choix de conception (et pourquoi)

| Choix | Rationale | Alternative écartée |
|---|---|---|
| **REST httpx** vers Ollama/Qdrant | Le client qdrant natif et FAISS ont des DLL natives bloquées par Windows Defender dans cet environnement | qdrant-client, faiss-cpu |
| **BM25 persisté en JSON versionné** (pas pickle) | Sécurité : `/ingest` accepte des uploads — désérialiser du pickle serait une faille ; le JSON est relisible et reconstruit un index aux scores identiques | pickle |
| **RRF k=60 figé, variante pondérée disponible** | Pas de tuning sur le jeu de test (règle anti-biais) ; la pondération sera arbitrée par l'évaluation, pas devinée | grid-search k/poids |
| **Pool hybrid `max(10, 4×top_k)`** | Correctif d'un trou de retrieval mesuré : avec top-3, aucun chunk présent dans les DEUX top-3 → aucun bonus RRF de double présence ; pratique standard « pool profond + troncature » | pool = top_k (trou mesuré sur une question nommant un document) |
| **Vérité terrain gelée par tags git** (`eval/v1` → `v1.1` → `v1.2`) | Traçabilité anti-biais ; chaque re-gel avant toute métrique (zéro p-hacking possible) | jeu non versionné |
| **Pont page-level `doc_id|page`** (étude du chunking) | Redécouper invalide les chunk_ids annotés ; le niveau page est invariant au découpage | re-annotation complète |
| **Règle de décision pré-enregistrée avant mesure** (chunking) | Adopter ssi dev ≥ +0,05 ET gelé ≥ -0,02 — fixé AVANT de mesurer le candidat | décision a posteriori |
| **Règle d'adoption du reranking `hybrid_rerank`** (Phase 9) | Adopter ssi NDCG@5 gelé A (`hybrid_rerank`) ≥ `hybrid` + 0,03 ET aucune catégorie (sémantique/mots-clés) en régression > 0,05 sur A — fixé AVANT toute mesure sur le gelé | décision a posteriori |
| **Jeu de validation B généré par LLM depuis chunks tirés au sort (seed 42)** | Casser le biais « créateur partagé » (questions + annotations + système par le même agent) — l'agent ne choisit ni chunks ni questions | questions rédigées par l'agent seul |
| **numpy 2.2.6 épinglé** | pyarrow/ragas exigent numpy ≥ 2.0 ; 2.2.6 compatible scipy 1.14.1 (< 2.3). L'ancien pin 1.26.4 (faiss-cpu) est obsolète — faiss abandonné | numpy 1.26.4 (cassé pyarrow) / 2.5.x (cassé scipy) |
| **ragas 0.4.4 : singletons `_faithfulness`/`_answer_relevance`** | Les métriques `collections` (InstructorLLM) sont rejetées par `evaluate()` (hiérarchie `Metric` ancienne) — chemin canonique tracé par smoke tests ; NaN ragas → retry unique + consignation honnête (jamais de moyenne sur NaN) | collections/InstructorLLM (incompatible `evaluate()`) |
| **Modèles : politique « local uniquement » générique** (`/api/tags`, `:cloud`/`-cloud` ET embedding/reranker filtrés) | Portabilité (llama3, mistral…) sans whitelist figée ; les DEUX conventions cloud réellement observées sur la machine sont couvertes ; les modèles non générateurs (familles `bge`/`*rerank*`/`*embed*`) sont exclus de `GET /models` et `/ask` direct renvoie un 400 explicite (Tâche 9.1) | whitelist statique de modèles |
| **CORS restreint** localhost:5173/127.0.0.1:5173 | Le lab ne s'expose pas au réseau | CORS ouvert |
| **Chunker `boundary_mode="sentence"` opt-in** | Défaut `word` = baseline gelée strictement inchangée ; candidat mesuré puis non adopté (voir limites) | replace du défaut |

---

## ⚠️ Limites connues (consignées, pas cachées)

| Domaine | Limite | Statut |
|---|---|---|
| Corpus | **Régulateur unique (BCT)** — pas de diversité de sources ; les métriques mesurent l'adéquation question↔textes BCT, pas la généralité | documenté (`RAPPORT_ANALYSE.md`) |
| Évaluation | **Avantage hybrid non significatif sur A** (n=36, p≥0,19) ; seul test significatif : B NDCG hybrid vs dense p=0,0058 ; « sparse meilleur sur keyword » ne généralise pas entre jeux | publié as-is (`RAPPORT_ANALYSE.md`) |
| Évaluation | Accord inter-annotateurs (κ) impossible (lab mono-personne) → mitigé par triple vérification LLM (précision/recall/answerabilité) + relecture ; écart consigné | `eval/README.md` |
| Retrieval | **Goulot mesuré = classement inter-pages** (10/10 near-misses, 0 far-miss) — hors portée du chunking ; pool/pondération/reranker au-delà du correctif pool non explorés | étude chunking (hypothèse réfutée) |
| Retrieval | Question nommant explicitement un document : retrieval raté si reformulation défavorable (trou corrigé côté pool ; classement keyword instable entre jeux) | validation de fidélité + RAPPORT |
| Index | Chunks **jamais à cheval sur 2 pages** (citations propres, mais article coupé en milieu de page possible) ; `article_num` heuristique (première mention) ; proxy **mots** (pas le tokenizer bge-m3) | documenté (`backend/README.md`) |
| Index | Seulement 5 chunks > 500 tokens (pages déjà unitaires, moyenne 264) | étude chunking |
| PII | Email **coupé par césure de ligne** dans le PDF non détecté (scan sur texte extrait, pas sur le brut) | documenté (`backend/README.md`) |
| Génération | ~~bge-m3 listé par `/models` → sélection = échec 502~~ **corrigé Phase 9 (Tâche 9.1)** : embedding/reranker exclus de `GET /models` (heuristique de nom `bge`/`rerank`/`embed`) ; `/ask` direct avec un tel modèle → 400 explicite « embedding/reranking » | corrigé |
| Génération | 500 transitoires Ollama à la bascule bge-m3↔qwen3 en mémoire → retries intégrés (évaluations) | documenté |
| Génération | ragas : NaN interne sur une question même après retry (instabilité du juge local sur ce sample) → consigné honnêtement, pas de moyenne sur NaN | `eval/ragas_report.json` |
| Frontend | Chat RAG : `/ask` reste stateless **par appel**, mais l'**historique des conversations est persisté** (SQLite `database/conversations.db` — Phase 10 : sidebar, chargement, renommage, suppression ; unicité par id, jamais par titre) ; l'audit vit côté serveur | corrigé Phase 10 — [`database/README.md`](database/README.md) |
| Infra | les scripts utilitaires WSL (chemins absolus machine-spécifiques) sont **hors dépôt** — chemin Qdrant documenté : Docker (une commande, cross-platform) | README racine §Installation |
| Infra | Re-chunking = ré-indexation complète + re-évaluation (non-atomicité Qdrant/fichier assumée, convergence `reindex.py`) | documenté |
| **Matériel / GPU** | **Les performances publiées supposent un GPU classe RTX 5050 Laptop 8 Go (ou équivalent ≥ 8 Go VRAM)** — juge RAGAS qwen3.5:9b (Q4_K ~5,2 Go + projeteur vision mmproj ~1,1 Go) + bge-m3 (~0,7 Go) ≈ 7 Go/8 Go : déjà un léger offload CPU (31/33 couches sur GPU, ~26-30 t/s) sur cette machine (i7-13650HX, 16 Go RAM). GPU plus faible → saturation possible (la libération automatique de VRAM avant RAGAS protège mais dégrade les temps) ou juge allégé (qwen3.5:2b — conformité JSON mesurée ~70-80 %, faithfulness 0,70 vs 0,875 sur la même entrée). **Latences et durées RAGAS (~2-5 min) crédibles uniquement sur matériel équivalent** — c'est une condition de reproductibilité, pas un détail | assumé — contexte matériel consigné (tâches 10.7k/l/n) |
| Retrieval | **Dilution du retrieval sur requêtes composées** — une question multi-domaines biaise l'embedding : le top-k est dominé par un seul document. Constat terrain : la circulaire n°2025-03 « Plateforme Electronique Unique des Chèques » (en corpus, thème « chèques », GT Q009/Q031) jamais récupérée sur la question « écosystème de paiement » (top-5 : 4× bct_2020_11 mobile + 1× bct_2018_61) → réponse honnête « aucune information » mais incomplète (le modèle ne voit pas ce qu'il ne récupère pas). Mitigations : `hybrid_rerank` (pool 20 rescoring), décomposition de la question | assumé — constat terrain (tâche 10.7i) |
| Génération | **Juges « thinking » (famille qwen3.5)** — le mode thinking deraille les prompts courts de ragas (verdicts, questions hypothétiques) : ~250 s de raisonnement → contenu vide → TimeoutError/NaN ; mitigé par `reasoning=False` systématique sur le ChatOllama juge. Juge par défaut **qwen3.5:9b** (conformité JSON fiable — classe du juge publié qwen3:8b) ; le 2b (défaut intermédiaire tâches 9.11→10.7f) déroutait le schéma `{statements:[…]}` dans ~20-30 % des appels (OutputParserException → NaN consigné honnêtement). Règle théorique : **le juge doit être au moins aussi capable que le système évalué** | corrigé + consigné (tâches 10.7d/k/l) |

---

## 🔁 Reproductibilité

```bash
# environnement (de zéro — détail complet dans README racine §Installation)
py -3.12 -m venv env && .\env\Scripts\python.exe -m pip install -r requirements.txt
ollama pull bge-m3 && ollama pull qwen3.5:9b && ollama pull qwen-16k
docker run -d --name qdrant-hybridsearch -p 6333:6333 -p 6334:6334 -v ./data/qdrant:/qdrant/storage qdrant/qdrant

# pipeline corpus (PDF déposés dans data/raw/ d'après le manifeste)
.\env\Scripts\python.exe backend\ingestion\validate_corpus.py
.\env\Scripts\python.exe backend\ingestion\pdf_parser.py
.\env\Scripts\python.exe backend\ingestion\chunker.py
.\env\Scripts\python.exe backend\retrieval\reindex.py     # idempotent

# serveurs
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api
cd frontend ; npm install ; npm run dev                    # http://localhost:5173

# évaluation
.\env\Scripts\python.exe -m pytest tests\unit -q           # 181 tests
curl -X POST http://127.0.0.1:8000/evaluate -H "Content-Type: application/json" -d "{\"dataset\": \"frozen\"}"
.\env\Scripts\python.exe backend\evaluation\jalon5_report.py   # IC 95 % + Wilcoxon
.\env\Scripts\python.exe backend\evaluation\ragas_report.py    # complément faithfulness/relevancy
```

**Repères figés** : jeu gelé `eval/v1.2` (hash `48a70548…`, 36q, 145 annotations) · corpus `chunks.jsonl` `d367fb9d…` · BM25 `be2930b0…` · Qdrant 212 points · tags git `eval/v1`, `eval/v1.1`, `eval/v1.2` · versions : Python 3.12, ragas 0.4.4, numpy 2.2.6, scipy 1.14.1, fastapi 0.115.6, Qdrant 1.20.4 (WSL), React 19.3.1, Vite 8.4.3, Recharts 3.11.3 · **contexte matériel** : i7-13650HX, 16 Go RAM, **RTX 5050 Laptop 8 Go** (GPU ≥ 8 Go VRAM recommandé pour retrouver les latences publiées — cf. limites ci-dessus).

---

## 🧪 Qualité

- **181 tests unitaires** backend (`tests/unit/`, services mockés — exception : le test `/health` interroge Qdrant live, donc sensible à l'état du service ; 184 collectés, 3 échecs préexistants CORS/rerank consignés)
- Gates qualité à chaque livraison (lint / formatage / types) : `py_compile` / `ruff` / `black` / `mypy` ; frontend : `tsc` strict + oxlint
- Frontend : `npm run build` + `npm run lint` (0 vulnérabilité npm install ; recharts isolés en chunk lazy)
