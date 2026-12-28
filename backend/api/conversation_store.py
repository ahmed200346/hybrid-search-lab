"""Gestion du stockage des conversations — HybridSearch Lab.

Module PUR (aucune dépendance Ollama/Qdrant) implémentant la persistance
des conversations du Chat RAG dans une base SQLite locale.

Emplacement du fichier : ``database/conversations.db`` (dossier dédié aux
données runtime, à la racine du repo). Ce fichier est **indépendant du
corpus BCT** qui vit dans ``data/`` : les chunks, l'index Qdrant et le BM25
restent dans ``data/`` ; seules les conversations du chat vivent ici.

Schéma :

* ``conversations`` : id, title, created_at, updated_at
* ``messages``    : id, conversation_id, role (user/assistant/error),
                    text, sources (JSON), retrieval_ms, generation_ms,
                    latency_ms, model, mode, metrics (JSON : ragas /
                    q_metrics persistés), created_at

Usage::

    from conversation_store import ConversationStore

    store = ConversationStore()
    conv_id = store.create_conversation("Ma discussion")
    store.add_message(conv_id, "user", "Qu'est-ce que le TUNIBOR ?")
    store.add_message(conv_id, "assistant", "Le TUNIBOR est publié...",
                      sources=[...], retrieval_ms=..., generation_ms=...)
    messages = store.get_messages(conv_id)
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


DB_PATH = Path("database/conversations.db")


class ConversationStore:
    """Accès aux conversations stockées dans SQLite."""

    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def init_db(self) -> None:
        """Crée les tables si elles n'existent pas encore."""
        with self._connect() as conn:
            conn.executescript(
                """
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
                    sources          TEXT,  -- JSON string des sources citées
                    retrieval_ms     INTEGER,
                    generation_ms    INTEGER,
                    latency_ms       INTEGER,
                    model            TEXT,
                    mode             TEXT,
                    metrics          TEXT,  -- JSON : métriques persistées (ragas, q_metrics)
                    created_at       TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conv
                    ON messages(conversation_id, created_at);
            """
            )
            # Migration : bases créées avant la colonne `metrics` (métriques
            # RAGAS / question-metrics persistées — rechargement sans relance
            # de l'évaluation). CREATE TABLE IF NOT EXISTS ne modifie pas une
            # table existante → ALTER TABLE explicite.
            cols = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
            if "metrics" not in cols:
                conn.execute("ALTER TABLE messages ADD COLUMN metrics TEXT")

    # ------------------------------------------------------------------
    # Conversations
    # ------------------------------------------------------------------

    def create_conversation(self, title: str = "Nouvelle conversation") -> int:
        """Crée une nouvelle conversation et retourne son id."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, created_at, updated_at) "
                "VALUES (?, ?, ?)",
                (title, now, now),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def list_conversations(self) -> list[dict[str, Any]]:
        """Retourne toutes les conversations triées par date de mise à jour
        décroissante (la plus récente en premier)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, title, created_at, updated_at
                FROM conversations
                ORDER BY updated_at DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_conversation(self, conv_id: int) -> dict[str, Any] | None:
        """Retourne une conversation par son id, ou None si absente."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id, title, created_at, updated_at "
                "FROM conversations WHERE id = ?",
                (conv_id,),
            ).fetchone()
            return dict(row) if row else None

    def update_conversation_title(self, conv_id: int, title: str) -> bool:
        """Met à jour le titre d'une conversation. Retourne False si absente."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (title, now, conv_id),
            )
            return cur.rowcount > 0

    def delete_conversation(self, conv_id: int) -> bool:
        """Supprime une conversation et tous ses messages (cascade)."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conv_id,))
            return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def add_message(
        self,
        conversation_id: int,
        role: str,
        text: str,
        sources: list[dict[str, Any]] | None = None,
        retrieval_ms: int | None = None,
        generation_ms: int | None = None,
        latency_ms: int | None = None,
        model: str | None = None,
        mode: str | None = None,
    ) -> int:
        """Ajoute un message à une conversation et retourne son id."""
        sources_json = json.dumps(sources, ensure_ascii=False) if sources else None
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, text, sources, retrieval_ms,
                     generation_ms, latency_ms, model, mode, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    text,
                    sources_json,
                    retrieval_ms,
                    generation_ms,
                    latency_ms,
                    model,
                    mode,
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            assert cur.lastrowid is not None
            return int(cur.lastrowid)

    def get_messages(self, conversation_id: int) -> list[dict[str, Any]]:
        """Retourne tous les messages d'une conversation triés par date
        croissante (le plus ancien en premier)."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, conversation_id, role, text, sources,
                       retrieval_ms, generation_ms, latency_ms,
                       model, mode, metrics, created_at
                FROM messages
                WHERE conversation_id = ?
                ORDER BY created_at ASC
                """,
                (conversation_id,),
            ).fetchall()
            results: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                if d["sources"]:
                    d["sources"] = json.loads(d["sources"])
                if d["metrics"]:
                    try:
                        d["metrics"] = json.loads(d["metrics"])
                    except json.JSONDecodeError:
                        d["metrics"] = None
                results.append(d)
            return results

    def get_message(self, message_id: int) -> dict[str, Any] | None:
        """Retourne un message par son id (sources/metrics désérialisés),
        None s'il n'existe pas."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, conversation_id, role, text, sources,
                       retrieval_ms, generation_ms, latency_ms,
                       model, mode, metrics, created_at
                FROM messages WHERE id = ?
                """,
                (message_id,),
            ).fetchone()
            if row is None:
                return None
            d = dict(row)
            if d["sources"]:
                d["sources"] = json.loads(d["sources"])
            if d["metrics"]:
                try:
                    d["metrics"] = json.loads(d["metrics"])
                except json.JSONDecodeError:
                    d["metrics"] = None
            return d

    def update_message_metrics(self, message_id: int, metrics: dict[str, Any]) -> bool:
        """Fusionne `metrics` (clés ``ragas`` / ``q_metrics`` /
        ``retrieval_judged``) dans le message — clé par clé : enregistrer
        ragas n'écrase pas q_metrics.

        **Contrainte** : une évaluation ÉCHOUÉE (métrique nulle + erreur
        consignée — cas « faithfulness NaN » de ragas, jugement retrieval
        invalide) n'est JAMAIS persistée : seul un résultat exploitable entre
        en base. Après rechargement, le chip reste masqué et le bouton
        d'évaluation redevient disponible pour relancer.

        Retourne False si le message n'existe pas.
        """
        with self._connect() as conn:
            row = conn.execute(
                "SELECT metrics FROM messages WHERE id = ?", (message_id,)
            ).fetchone()
            if row is None:
                return False
            current: dict[str, Any] = {}
            if row["metrics"]:
                try:
                    current = json.loads(row["metrics"])
                except json.JSONDecodeError:
                    current = {}
            clean: dict[str, Any] = {}
            ragas = metrics.get("ragas")
            if isinstance(ragas, dict) and ragas.get("faithfulness") is not None:
                clean["ragas"] = ragas
            judged = metrics.get("retrieval_judged")
            if isinstance(judged, dict) and judged.get("precision_at_k") is not None:
                clean["retrieval_judged"] = judged
            qm = metrics.get("q_metrics")
            if isinstance(qm, dict):
                clean["q_metrics"] = qm
            current.update(clean)
            conn.execute(
                "UPDATE messages SET metrics = ? WHERE id = ?",
                (json.dumps(current, ensure_ascii=False), message_id),
            )
            return True

    def delete_conversation_messages(self, conv_id: int) -> int:
        """Supprime tous les messages d'une conversation (sans la supprimer)."""
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM messages WHERE conversation_id = ?", (conv_id,)
            )
            return cur.rowcount
