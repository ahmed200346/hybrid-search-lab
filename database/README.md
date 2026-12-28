# 🗄️ `database/` — persistance des conversations (runtime)

Base **SQLite locale** de l'historique du Chat RAG : `conversations.db`.

> ⚠️ **Données runtime — jamais versionnées.** Le fichier `conversations.db`
> (et ses journaux `*.db-journal`, `*.db-wal`, `*.db-shm`) est exclu par
> `.gitignore` (`database/*.db*`). Seul ce README est poussé sur GitHub.
> La base est **créée automatiquement** au premier démarrage du backend
> (`ConversationStore.init_db()`, `CREATE TABLE IF NOT EXISTS`).

Ce dossier est **volontairement séparé de [`data/`](../data/)** : `data/`
contient le corpus BCT (chunks, index BM25, manifestes) — ici ne vivent que
les conversations du chat (questions/réponses de l'utilisateur).

## Emplacement et accès

| Élément | Valeur |
|---|---|
| Fichier | `database/conversations.db` (racine du repo) |
| Définition code | `DB_PATH` dans [`backend/api/conversation_store.py`](../backend/api/conversation_store.py) |
| Accès | classe `ConversationStore` (module pur — SQLite standard, zéro dépendance Ollama/Qdrant) |
| Endpoints | `GET/POST /conversations`, `GET/POST /conversations/{id}/messages`, `PUT /conversations/{id}/title`, `DELETE /conversations/{id}` |
| Persistance `/ask` | `POST /ask` enregistre automatiquement le message utilisateur **et** la réponse assistant dans la conversation (création implicite si `conversation_id` absent) |

## Schéma

```mermaid
erDiagram
    conversations ||--o{ messages : "contient (ON DELETE CASCADE)"

    conversations {
        INTEGER id PK "AUTOINCREMENT — clé d'unicité"
        TEXT title "défaut 'Nouvelle conversation' (tronqué à 50 car. par le frontend)"
        TIMESTAMP created_at "UTC ISO 8601"
        TIMESTAMP updated_at "UTC ISO 8601 (refresh à chaque message)"
    }

    messages {
        INTEGER id PK "AUTOINCREMENT"
        INTEGER conversation_id FK "- conversations.id (CASCADE)"
        TEXT role "CHECK 'user' | 'assistant' | 'error'"
        TEXT text "contenu du message"
        TEXT sources "JSON — sources citées [S<n>], nullable (user = null)"
        INTEGER retrieval_ms "nullable (assistant)"
        INTEGER generation_ms "nullable (assistant)"
        INTEGER latency_ms "nullable (assistant)"
        TEXT model "nullable (ex. qwen3.5:9b)"
        TEXT mode "nullable (dense/sparse/hybrid/hybrid_rerank)"
        TEXT metrics "JSON — ragas/q_metrics persistés (nullable)"
        TIMESTAMP created_at "UTC ISO 8601"
    }
```

### Contraintes et clés

- **`conversations.id`** — `INTEGER PRIMARY KEY AUTOINCREMENT` : **c'est la
  clé d'unicité** des conversations.
- **`messages.conversation_id`** — clé étrangère vers `conversations(id)`
  avec `ON DELETE CASCADE` (`PRAGMA foreign_keys = ON` à chaque connexion) :
  supprimer une conversation supprime tous ses messages.
- **`messages.role`** — `CHECK (role IN ('user', 'assistant', 'error'))`.
- **Index `idx_messages_conv`** sur `messages(conversation_id, created_at)` :
  chargement rapide de l'historique d'une conversation trié chronologiquement.

### Unicité : id, jamais le titre

Le **titre n'est pas une clé** — il peut y avoir plusieurs conversations de
même titre (la même question posée deux fois). Chacune est **unique par son
`id`** et se distingue dans la sidebar par **titre + date** (affichée en
heure locale ; stockée en UTC). Le backend ne fusionne jamais deux
conversations sur la base d'un titre. Cas limite : un `conversation_id`
fourni à `/ask` mais inexistant (supprimé entre-temps) → le backend crée une
conversation implicite plutôt que de renvoyer une erreur de clé étrangère.

### Format du champ `sources` (messages assistant)

Colonne `TEXT` — JSON sérialisé (`ensure_ascii=False`), `NULL` pour les
messages utilisateur :

```json
[
  {
    "rank": 1,
    "chunk_id": "bct_2018_12_p002_c000",
    "doc_id": "bct_2018_12",
    "circulaire_num": "2018-12",
    "article_num": "14",
    "page": 2,
    "score": 0.0317
  }
]
```

Le frontend désérialise ce champ pour afficher le panneau « Sources
récupérées » et recalculer la couverture des citations (`[S<n>]` dans le
texte de la réponse).

### Métriques persistées (colonne `metrics`)

Les résultats **RAGAS** (faithfulness / answer-relevancy — bouton
« 🧮 Évaluer la réponse »), les **métriques de retrieval gelées**
(`/question-metrics` — Recall@5, NDCG@5…) et les **métriques de retrieval
jugées LLM + embeddings** (`/evaluate-retrieval` — bouton « 📊 Juger le
retrieval ») sont **persistés** dans la colonne JSON `metrics`, fusionnés
**clé par clé** (`ragas` n'écrase pas `q_metrics`, et inversement) :

```json
{
  "ragas": {
    "faithfulness": 0.867,
    "answer_relevancy": 0.674,
    "n_contexts": 5,
    "duration_s": 126.0,
    "error": ""
  },
  "q_metrics": {
    "question_id": "Q019",
    "matched": true,
    "recall_at_5": 1.0
  },
  "retrieval_judged": {
    "precision_at_k": 0.8,
    "hit_rate_at_k": 1.0,
    "mrr_at_k": 1.0,
    "ndcg_at_k": 0.95,
    "judge_model": "qwen3.5:9b",
    "embeddings_model": "bge-m3"
  }
}
```

> **Contrainte — les évaluations ÉCHOUÉES ne sont jamais persistées** :
> un résultat à métrique nulle avec erreur consignée (ex. `faithfulness NaN`
> de ragas, jugement retrieval invalide) est **filtré par
> `update_message_metrics`** — seule une résultat exploitable entre en base.
> Après rechargement, le chip reste masqué et le bouton d'évaluation
> redevient disponible pour relancer.

`POST /ask` renvoie `message_id` (id DB du message assistant) → le
frontend enregistre les métriques via
`POST /conversations/{conv_id}/messages/{message_id}/metrics` (204).
**Le rechargement de page ne relance plus l'évaluation** (juge 2-5 min
sur réponses complexes) — les chips sont restaurées telles quelles.

**Migration** : les bases créées avant l'existence de cette colonne sont
migrées automatiquement au démarrage du backend
(`ALTER TABLE messages ADD COLUMN metrics TEXT` —
`ConversationStore.init_db`).

## 🛠️ Création manuelle (DDL)

Le schéma est créé **automatiquement au démarrage du backend**
(`ConversationStore.init_db()` — `CREATE TABLE IF NOT EXISTS`, idempotent ;
migration `ALTER TABLE` automatique pour les bases antérieures à la colonne
`metrics`). Pour le recréer manuellement (client SQLite, inspection, base
neuve) — commandes complètes :

```sql
PRAGMA foreign_keys = ON;  -- requis pour ON DELETE CASCADE (activé à chaque connexion)

CREATE TABLE IF NOT EXISTS conversations (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    title        TEXT NOT NULL DEFAULT 'Nouvelle conversation',
    created_at   TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at   TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS messages (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id  INTEGER NOT NULL REFERENCES conversations(id)
                            ON DELETE CASCADE,
    role             TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'error')),
    text             TEXT NOT NULL,
    sources          TEXT,  -- JSON : sources citées [S<n>] (assistant)
    retrieval_ms     INTEGER,
    generation_ms    INTEGER,
    latency_ms       INTEGER,
    model            TEXT,
    mode             TEXT,
    metrics          TEXT,  -- JSON : ragas / q_metrics / retrieval_judged
    created_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_messages_conv
    ON messages(conversation_id, created_at);

-- Uniquement pour migrer une base antérieure à la colonne metrics (10.7r) :
-- ALTER TABLE messages ADD COLUMN metrics TEXT;
```

## Réinitialisation

Aucune migration versionnée : le schéma est créé idempotemment au démarrage.
Pour repartir de zéro : arrêter le backend puis supprimer
`database/conversations.db` (les données utilisateur sont perdues — le
corpus BCT dans `data/` n'est pas impacté).

---

*Détails du module d'accès : [`backend/README.md`](../backend/README.md)
(section conversations). Métriques par réponse et évaluation : voir
[`eval/README.md`](../eval/README.md).*