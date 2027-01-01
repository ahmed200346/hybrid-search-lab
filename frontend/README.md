# 🖥️ Frontend React — HybridSearch Lab

<p align="center">
  <b>Interface du lab : Search Playground (4 colonnes), Chat RAG avec sources citées + historique persistant et Benchmark Dashboard — 100 % local.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=white" alt="React 19" />
  <img src="https://img.shields.io/badge/TypeScript-7-3178C6?style=for-the-badge&logo=typescript&logoColor=white" alt="TypeScript" />
  <img src="https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite&logoColor=white" alt="Vite" />
  <img src="https://img.shields.io/badge/Recharts-3.11.3-F9C440?style=for-the-badge" alt="Recharts" />
</p>

---

## 📂 Structure

| Fichier | Rôle |
|---|---|
| `src/api/client.ts` | **Client API typé** (fetch natif, zéro dépendance) : `search()`, `ask()`, `getModels()`, `getHealth()`, `evaluate()` — types alignés sur les schémas FastAPI + `ApiError` normalisé |
| `src/App.tsx` | Coquille applicative : statut API/Qdrant/modèles en direct au montage, navigation 3 onglets, **bascule light/dark** (persistée en localStorage, suit la préférence système par défaut, appliqué avant le premier rendu — pas de flash), pied de page « outil pédagogique — pas un avis juridique » |
| `src/SearchPlayground.tsx` | **Search Playground** : requête unique → 4 colonnes Dense/Sparse/Hybride/Hybride+Rerank en parallèle (`Promise.allSettled` — un mode en échec n'emporte pas les autres), top-k 3/5/10, cartes de hits (rang, score, doc/page/article, **rangs par source en hybrid**, score cross-encoder en hybrid+rerank, extrait dépliable), erreur isolée par colonne |
| `src/ChatRag.tsx` | **Chat RAG** : Q/R avec **historique des conversations persistant** (sidebar gauche, SQLite backend), dropdown des **modèles de génération locaux** (`GET /models` — embedding/reranker filtrés) + mode de retrieval, réponses citées (badge modèle local + corpus + disclaimer pédagogique, sources circ./art./page/chunk, latences retrieval/génération/total), refus signalés (bordure ambre), erreurs API isolées — **métriques par réponse** : Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 réels si la question appartient au jeu gelé ou au set B (`/question-metrics`, k=5 figé, chip vert), couverture des citations ([S\<n\>]), bouton « 🧮 Évaluer la réponse » → RAGAS à la demande (`/evaluate-answer`, juge local qwen3.5:9b ~2-5 min, NaN honnêtes), bouton « 📊 Juger le retrieval » → métriques retrieval jugées LLM (qwen3.5:9b) + embeddings (bge-m3), normalisées [0,1] (`/evaluate-retrieval`, ~1-2 min, recall non calculé sans GT complète — verdicts ⚖️ 0/1/2 par source), métriques persistées (les échecs ne sont jamais persistés), questions suggérées = textes exacts du jeu gelé, **renommage/suppression conversations** (boutons ✏️🗑️ au hover) |
| `src/BenchmarkDashboard.tsx` | **Benchmark Dashboard** : Recall@5 / NDCG@5 / Precision@5 / MRR@5 / Hit Rate@5 par **4 modes (dense/sparse/hybrid/hybrid_rerank)** × catégorie (Recharts, barres groupées sémantique/mots-clés/global), alimenté par un **run réel `/evaluate`** (jeu gelé 36q ou validation 17q — aucun chiffre figé dans le bundle). **Le mode `hybrid_rerank` (RRF + reranker cross-encoder) est évalué ici** — il surclasse `hybrid` sur NDCG/MRR. Tableau détaillé + pointeurs vers les artefacts IC 95 % / Wilcoxon. **Chargé en lazy** (`React.lazy` — recharts 434 kB isolés du bundle initial 230 kB) |

Base URL de l'API : `VITE_API_URL` ou `http://127.0.0.1:8000` par défaut. Le backend n'accepte **que** les origines `localhost:5173` / `127.0.0.1:5173` (CORS restreint, `backend/api/main.py` — aucune origine distante).

## 🚀 Quick Start

```bash
# terminal 1 — backend (Ollama + Qdrant requis)
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api

# terminal 2 — frontend
cd frontend
npm install        # une fois
npm run dev        # http://localhost:5173
```

Vérifications : `npm run build` (tsc strict + vite — recharts isolés en chunk lazy, bundle initial 230,9 kB + dashboard 434,8 kB) · `npm run lint` (oxlint, exit 0) · CORS vérifié en réel · suite backend 200 passed / 200 collectés (suite entièrement verte).

> [!NOTE]
> Chaque réponse du Chat RAG porte le badge « 🤖 modèle (local, Ollama) · 📚 corpus BCT · ⚠️ outil pédagogique — pas un avis juridique ». Les modèles d'embedding/reranking (bge-m3, bge-reranker-v2-m3) sont **filtrés** depuis la Tâche 9.1 : le dropdown ne liste que les modèles de génération (l'ancien échec 502 par sélection n'est plus atteignable ; un `/ask` direct avec un tel modèle renvoie un 400 explicite).

---

*Liens : [README racine](../README.md) · [backend/README.md](../backend/README.md) (API consommée) · [test/QUESTIONS_TEST_MANUEL.md](../test/QUESTIONS_TEST_MANUEL.md) (scénarios de test manuel)*
