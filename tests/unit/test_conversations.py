"""Tests unitaires — persistance des conversations (Phase 10).

Couvre :
1. `ConversationStore` (module pur SQLite) — CRUD complet.
2. Endpoints API `/conversations*` — via TestClient + FastAPI.
3. Intégration `/ask` avec `conversation_id` — sauvegarde auto.

Aucune dépendance Ollama/Qdrant : SQLite temporaire via `tmp_path`.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))
sys.path.insert(0, str(_ROOT / "backend" / "ingestion"))
sys.path.insert(0, str(_ROOT / "backend" / "api"))

import main  # noqa: E402
from conversation_store import ConversationStore  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_app_state():
    """Remet l'état global de l'app à zéro APRÈS chaque test.

    Les tests d'intégration `/ask` installent des mocks dans
    ``main.app.state`` (``service`` / ``ask_service``) ; sans remise à
    zéro, ils contaminent les fichiers de test suivants — `test_cors`
    appelle `/health` qui utilise le service mocké → AssertionError
    « chemin inattendu » propagée jusqu'au test CORS. Convention
    alignée sur `test_search_endpoint.py::_reset_state`.
    """
    yield
    main.app.state.service = None
    main.app.state.ask_service = None


# =====================================================================
# 1. ConversationStore — module pur SQLite
# =====================================================================


class TestConversationStore:
    """Tests unitaires du module ConversationStore (SQLite pur)."""

    def test_create_conversation(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation("Ma discussion")
        assert conv_id > 0
        conv = store.get_conversation(conv_id)
        assert conv is not None
        assert conv["title"] == "Ma discussion"

    def test_create_conversation_default_title(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation()
        conv = store.get_conversation(conv_id)
        assert conv is not None
        assert conv["title"] == "Nouvelle conversation"

    def test_list_conversations(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        store.create_conversation("Première")
        store.create_conversation("Seconde")
        convs = store.list_conversations()
        assert len(convs) == 2
        # Triées par updated_at décroissant (la plus récente en premier)
        assert convs[0]["title"] in ("Première", "Seconde")

    def test_get_conversation_not_found(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        assert store.get_conversation(999) is None

    def test_update_conversation_title(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation("Ancien titre")
        assert store.update_conversation_title(conv_id, "Nouveau titre") is True
        conv = store.get_conversation(conv_id)
        assert conv is not None
        assert conv["title"] == "Nouveau titre"

    def test_update_conversation_title_not_found(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        assert store.update_conversation_title(999, "X") is False

    def test_delete_conversation(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation("À supprimer")
        assert store.delete_conversation(conv_id) is True
        assert store.get_conversation(conv_id) is None

    def test_delete_conversation_cascade(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation("Test cascade")
        store.add_message(conv_id, "user", "Question ?")
        store.add_message(conv_id, "assistant", "Réponse.")
        # Suppression de la conversation → messages supprimés en cascade
        store.delete_conversation(conv_id)
        assert store.get_messages(conv_id) == []

    def test_update_message_metrics_merges(self, tmp_path: Path):
        """Colonne `metrics` : fusion clé par clé — ragas n'écrase pas
        q_metrics et inversement (chips restaurés au rechargement)."""
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv = store.create_conversation("Metrics")
        mid = store.add_message(conv, "assistant", "Réponse.", model="qwen3.5:9b")
        assert (
            store.update_message_metrics(mid, {"ragas": {"faithfulness": 0.87}}) is True
        )
        store.update_message_metrics(mid, {"q_metrics": {"question_id": "Q019"}})
        msgs = store.get_messages(conv)
        assert msgs[0]["metrics"] == {
            "ragas": {"faithfulness": 0.87},
            "q_metrics": {"question_id": "Q019"},
        }
        m = store.get_message(mid)
        assert m is not None
        assert m["metrics"]["ragas"]["faithfulness"] == 0.87
        assert store.update_message_metrics(999, {"ragas": {}}) is False
        assert store.get_message(999) is None

    def test_update_message_metrics_rejects_failed_evaluations(self, tmp_path: Path):
        """Contrainte utilisateur : une évaluation ÉCHOUÉE (faithfulness NaN +
        erreur — cas ragas observé terrain sur ADV-1) n'est JAMAIS persistée ;
        seul un résultat exploitable entre en base."""
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv = store.create_conversation("Contrainte NaN")
        mid = store.add_message(conv, "assistant", "Réponse.")
        # ragas en échec (faithfulness null + erreur) → non persisté
        store.update_message_metrics(
            mid,
            {
                "ragas": {
                    "faithfulness": None,
                    "answer_relevancy": None,
                    "n_contexts": 0,
                    "duration_s": 10.0,
                    "error": "faithfulness NaN — retry",
                }
            },
        )
        # retrieval jugé en échec (precision null) → non persisté
        store.update_message_metrics(
            mid,
            {
                "retrieval_judged": {
                    "precision_at_k": None,
                    "error": "juge : JSON invalide",
                }
            },
        )
        m = store.get_message(mid)
        assert m is not None
        assert m["metrics"] == {}
        # ragas réussi → persisté
        store.update_message_metrics(
            mid, {"ragas": {"faithfulness": 0.87, "error": ""}}
        )
        m = store.get_message(mid)
        assert m is not None
        assert m["metrics"] == {"ragas": {"faithfulness": 0.87, "error": ""}}
        # fusion : q_metrics conservé à côté du ragas réussi
        store.update_message_metrics(mid, {"q_metrics": {"question_id": "Q019"}})
        m = store.get_message(mid)
        assert m is not None
        assert m["metrics"]["q_metrics"] == {"question_id": "Q019"}

    def test_init_db_migrates_legacy_schema(self, tmp_path: Path):
        """Base existante SANS la colonne `metrics` (schéma pré-persistance) :
        init_db migre (ALTER TABLE) — écriture de métriques possible ensuite."""
        path = tmp_path / "legacy.db"
        conn = sqlite3.connect(path)
        conn.executescript(
            """
            CREATE TABLE conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL DEFAULT 'Nouvelle conversation',
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL REFERENCES conversations(id)
                    ON DELETE CASCADE,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'error')),
                text TEXT NOT NULL,
                sources TEXT,
                retrieval_ms INTEGER,
                generation_ms INTEGER,
                latency_ms INTEGER,
                model TEXT,
                mode TEXT,
                created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
            """
        )
        conn.execute("INSERT INTO conversations (title) VALUES ('Legacy')")
        conn.execute(
            "INSERT INTO messages (conversation_id, role, text) "
            "VALUES (1, 'assistant', 'Réponse.')"
        )
        conn.commit()
        conn.close()
        store = ConversationStore(db_path=path)  # init_db → ALTER TABLE metrics
        msgs = store.get_messages(1)
        assert msgs[0]["metrics"] is None
        assert (
            store.update_message_metrics(
                msgs[0]["id"], {"ragas": {"faithfulness": 0.5}}
            )
            is True
        )
        assert store.get_messages(1)[0]["metrics"] == {"ragas": {"faithfulness": 0.5}}

    def test_add_message(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation()
        msg_id = store.add_message(conv_id, "user", "Qu'est-ce que le TUNIBOR ?")
        assert msg_id > 0
        messages = store.get_messages(conv_id)
        assert len(messages) == 1
        assert messages[0]["role"] == "user"
        assert messages[0]["text"] == "Qu'est-ce que le TUNIBOR ?"

    def test_add_message_with_sources(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation()
        sources = [{"rank": 1, "chunk_id": "c1", "score": 0.8}]
        store.add_message(
            conv_id,
            "assistant",
            "Le TUNIBOR est publié à 11h.",
            sources=sources,
            retrieval_ms=100,
            generation_ms=200,
            latency_ms=300,
            model="qwen3.5:9b",
            mode="hybrid",
        )
        messages = store.get_messages(conv_id)
        assert len(messages) == 1
        assert messages[0]["sources"] == sources
        assert messages[0]["retrieval_ms"] == 100
        assert messages[0]["generation_ms"] == 200
        assert messages[0]["latency_ms"] == 300
        assert messages[0]["model"] == "qwen3.5:9b"
        assert messages[0]["mode"] == "hybrid"

    def test_get_messages_order(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation()
        store.add_message(conv_id, "user", "Q1")
        store.add_message(conv_id, "assistant", "R1")
        store.add_message(conv_id, "user", "Q2")
        messages = store.get_messages(conv_id)
        assert len(messages) == 3
        assert messages[0]["text"] == "Q1"
        assert messages[1]["text"] == "R1"
        assert messages[2]["text"] == "Q2"

    def test_delete_conversation_messages(self, tmp_path: Path):
        store = ConversationStore(db_path=tmp_path / "test.db")
        conv_id = store.create_conversation()
        store.add_message(conv_id, "user", "Q1")
        store.add_message(conv_id, "assistant", "R1")
        deleted = store.delete_conversation_messages(conv_id)
        assert deleted == 2
        assert store.get_messages(conv_id) == []
        # La conversation existe toujours
        assert store.get_conversation(conv_id) is not None


# =====================================================================
# 2. Endpoints API /conversations* — TestClient
# =====================================================================


def _make_api_client(tmp_path: Path) -> TestClient:
    """Crée un TestClient avec un ConversationStore temporaire."""
    store = ConversationStore(db_path=tmp_path / "conversations.db")
    main.app.state.conversation_store = store
    return TestClient(main.app)


@pytest.fixture(autouse=True)
def _reset_conversation_store():
    main.app.state.conversation_store = None
    yield
    main.app.state.conversation_store = None


class TestConversationsAPI:
    """Tests des endpoints /conversations* via TestClient."""

    def test_get_conversations_empty(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        resp = client.get("/conversations")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_create_conversation(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        resp = client.post("/conversations", json={"title": "Test"})
        assert resp.status_code == 200
        body = resp.json()
        assert body["title"] == "Test"
        assert body["id"] > 0

    def test_create_conversation_default_title(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        resp = client.post("/conversations", json={})
        assert resp.status_code == 200
        assert resp.json()["title"] == "Nouvelle conversation"

    def test_list_conversations(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        client.post("/conversations", json={"title": "A"})
        client.post("/conversations", json={"title": "B"})
        resp = client.get("/conversations")
        assert resp.status_code == 200
        convs = resp.json()
        assert len(convs) == 2

    def test_get_conversation_messages_empty(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        resp = client.get(f"/conversations/{conv['id']}/messages")
        assert resp.status_code == 200
        assert resp.json() == []

    def test_add_message(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        resp = client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "user", "text": "Question ?"},
        )
        assert resp.status_code == 200
        msg = resp.json()
        assert msg["role"] == "user"
        assert msg["text"] == "Question ?"

    def test_add_message_with_full_metadata(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        resp = client.post(
            f"/conversations/{conv['id']}/messages",
            json={
                "role": "assistant",
                "text": "Réponse complète.",
                "sources": [{"rank": 1, "chunk_id": "c1"}],
                "retrieval_ms": 100,
                "generation_ms": 200,
                "latency_ms": 300,
                "model": "qwen3.5:9b",
                "mode": "hybrid",
            },
        )
        assert resp.status_code == 200
        msg = resp.json()
        assert msg["sources"] == [{"rank": 1, "chunk_id": "c1"}]
        assert msg["retrieval_ms"] == 100
        assert msg["model"] == "qwen3.5:9b"

    def test_get_messages_after_add(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "user", "text": "Q1"},
        )
        client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "assistant", "text": "R1"},
        )
        resp = client.get(f"/conversations/{conv['id']}/messages")
        assert resp.status_code == 200
        messages = resp.json()
        assert len(messages) == 2
        assert messages[0]["text"] == "Q1"
        assert messages[1]["text"] == "R1"

    def test_get_messages_roundtrip_with_sources(self, tmp_path: Path):
        """Régégression : GET /conversations/{id}/messages avec sources.

        Le store désérialise déjà ``sources`` (JSON → list). Un second
        ``json.loads`` dans l'endpoint provoquait un TypeError → 500 et
        empêchait le frontend de charger l'historique d'une conversation.
        """
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "user", "text": "Question ?"},
        )
        client.post(
            f"/conversations/{conv['id']}/messages",
            json={
                "role": "assistant",
                "text": "Réponse.",
                "sources": [{"rank": 1, "chunk_id": "c1", "score": 0.8}],
                "retrieval_ms": 100,
                "generation_ms": 200,
                "latency_ms": 300,
                "model": "qwen3.5:9b",
                "mode": "hybrid",
            },
        )
        resp = client.get(f"/conversations/{conv['id']}/messages")
        assert resp.status_code == 200
        messages = resp.json()
        assert len(messages) == 2
        assert messages[0]["sources"] is None
        assert messages[1]["sources"] == [{"rank": 1, "chunk_id": "c1", "score": 0.8}]
        assert messages[1]["retrieval_ms"] == 100
        assert messages[1]["generation_ms"] == 200
        assert messages[1]["latency_ms"] == 300
        assert messages[1]["model"] == "qwen3.5:9b"
        assert messages[1]["mode"] == "hybrid"

    def test_update_conversation_title(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Ancien"}).json()
        resp = client.put(
            f"/conversations/{conv['id']}/title",
            json={"title": "Nouveau"},
        )
        assert resp.status_code == 200
        # Vérifier que le titre a été mis à jour
        convs = client.get("/conversations").json()
        updated = [c for c in convs if c["id"] == conv["id"]][0]
        assert updated["title"] == "Nouveau"

    def test_delete_conversation(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "À supprimer"}).json()
        resp = client.delete(f"/conversations/{conv['id']}")
        assert resp.status_code == 204
        # Vérifier que la conversation n'existe plus
        convs = client.get("/conversations").json()
        assert len(convs) == 0

    def test_delete_conversation_cascade(self, tmp_path: Path):
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "Test"}).json()
        client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "user", "text": "Q"},
        )
        resp = client.delete(f"/conversations/{conv['id']}")
        assert resp.status_code == 204
        # La conversation n'existe plus → 404 (messages supprimés en cascade
        # via la clé étrangère ON DELETE CASCADE)
        resp = client.get(f"/conversations/{conv['id']}/messages")
        assert resp.status_code == 404
        convs = client.get("/conversations").json()
        assert all(c["id"] != conv["id"] for c in convs)

    def test_message_metrics_endpoint(self, tmp_path: Path):
        """POST .../messages/{id}/metrics : 204, fusion ragas/q_metrics/
        retrieval_judged, 404 message inexistant, 400 rien à enregistrer,
        jugement ÉCHOUÉ jamais persisté (contrainte)."""
        client = _make_api_client(tmp_path)
        conv = client.post("/conversations", json={"title": "M"}).json()
        msg = client.post(
            f"/conversations/{conv['id']}/messages",
            json={"role": "assistant", "text": "Réponse."},
        ).json()
        r = client.post(
            f"/conversations/{conv['id']}/messages/{msg['id']}/metrics",
            json={
                "ragas": {
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.8,
                    "n_contexts": 3,
                    "duration_s": 10.0,
                    "error": "",
                }
            },
        )
        assert r.status_code == 204
        client.post(
            f"/conversations/{conv['id']}/messages/{msg['id']}/metrics",
            json={"q_metrics": {"question_id": "Q019", "matched": True}},
        )
        msgs = client.get(f"/conversations/{conv['id']}/messages").json()
        assert msgs[0]["metrics"]["ragas"]["faithfulness"] == 0.9
        assert msgs[0]["metrics"]["q_metrics"]["question_id"] == "Q019"
        # retrieval jugé réussi → persisté + fusion avec ragas/q_metrics
        # (régression 10.7x : l'endpoint omettait la clé `retrieval_judged`
        # du payload → 400 avalé en console côté frontend → chip live mais
        # JAMAIS persisté → perdu au rechargement)
        r = client.post(
            f"/conversations/{conv['id']}/messages/{msg['id']}/metrics",
            json={
                "retrieval_judged": {
                    "n_chunks": 5,
                    "precision_at_k": 1.0,
                    "mrr_at_k": 1.0,
                    "hit_rate_at_k": 1.0,
                    "ndcg_at_k": 0.958,
                    "similarity_mean": 0.687,
                    "judge_model": "qwen3.5:9b",
                    "embeddings_model": "bge-m3",
                    "duration_s": 57.0,
                    "error": "",
                    "verdicts": [
                        {
                            "rank": 1,
                            "chunk_id": "bct_2021_05_p003_c000",
                            "relevance": 2,
                            "similarity": 0.64,
                            "reason": "chunk utile",
                        }
                    ],
                }
            },
        )
        assert r.status_code == 204
        msgs = client.get(f"/conversations/{conv['id']}/messages").json()
        assert msgs[0]["metrics"]["retrieval_judged"]["precision_at_k"] == 1.0
        assert msgs[0]["metrics"]["ragas"]["faithfulness"] == 0.9
        assert msgs[0]["metrics"]["q_metrics"]["question_id"] == "Q019"
        # jugement ÉCHOUÉ (precision_at_k null) → jamais persisté
        client.post(
            f"/conversations/{conv['id']}/messages/{msg['id']}/metrics",
            json={
                "retrieval_judged": {
                    "precision_at_k": None,
                    "error": "juge : JSON invalide",
                }
            },
        )
        msgs = client.get(f"/conversations/{conv['id']}/messages").json()
        assert msgs[0]["metrics"]["retrieval_judged"]["precision_at_k"] == 1.0
        # 404 : id inexistant
        r = client.post(
            f"/conversations/{conv['id']}/messages/99999/metrics",
            json={"ragas": {}},
        )
        assert r.status_code == 404
        # 400 : aucune métrique fournie
        r = client.post(
            f"/conversations/{conv['id']}/messages/{msg['id']}/metrics",
            json={},
        )
        assert r.status_code == 400


# =====================================================================
# 3. Intégration /ask avec conversation_id
# =====================================================================


class TestAskIntegration:
    """Tests de l'intégration de la persistance dans /ask."""

    def test_ask_with_conversation_id(self, tmp_path: Path):
        """Si conversation_id est fourni, les messages sont sauvegardés."""
        store = ConversationStore(db_path=tmp_path / "conv.db")
        conv_id = store.create_conversation("Test /ask")
        main.app.state.conversation_store = store

        # Mock minimal des dépendances de /ask
        from ask_service import AskConfig, AskService
        from search_service import SearchConfig, SearchService
        from chunk_schema import Chunk
        import sparse

        def _make_chunk(chunk_id: str, text: str) -> Chunk:
            return Chunk(
                chunk_id=chunk_id,
                doc_id="bct_2024_01",
                page=1,
                chunk_index=0,
                text=text,
                token_count=len(text.split()),
                char_start=0,
                char_end=len(text),
                type="circulaire",
                circulaire_num="2024-01",
                numero="2024-01",
                file="bct_2024_01.pdf",
            )

        def mock_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1] * 1024})
            if path == "/collections/bct_chunks/points/query":
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                {
                                    "id": "u1",
                                    "score": 0.7,
                                    "payload": {
                                        "chunk_id": "c1",
                                        "doc_id": "bct_2024_01",
                                        "page": 1,
                                        "text": "TUNIBOR publié à 11h.",
                                        "article_num": "16",
                                        "circulaire_num": "2018-12",
                                    },
                                }
                            ]
                        }
                    },
                )
            if path == "/api/chat":
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Le TUNIBOR est publié à 11h [S1].",
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")

        search = SearchService(
            client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
            config=SearchConfig(bm25_index=Path("inert")),
        )
        search._sparse_index = sparse.build_index(
            [_make_chunk("c1", "TUNIBOR publié à 11h.")]
        )
        config = AskConfig(log_path=tmp_path / "logs" / "rag_queries.jsonl")
        main.app.state.service = search
        main.app.state.ask_service = AskService(
            search_service=search, config=config, store=store
        )

        client = TestClient(main.app)
        resp = client.post(
            "/ask",
            json={
                "question": "À quelle heure le TUNIBOR ?",
                "mode": "hybrid",
                "conversation_id": conv_id,
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["conversation_id"] == conv_id
        # message_id retourné = cible de la persistance des métriques
        assert body["message_id"] is not None
        m = store.get_message(body["message_id"])
        assert m is not None
        assert m["role"] == "assistant"

        # Vérifier que les messages ont été sauvegardés
        messages = store.get_messages(conv_id)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[0]["text"] == "À quelle heure le TUNIBOR ?"
        assert messages[1]["role"] == "assistant"
        assert "TUNIBOR" in messages[1]["text"]

    def test_ask_with_stale_conversation_id_falls_back(self, tmp_path: Path):
        """conversation_id fourni mais INEXISTANT (supprimé entre-temps,
        ex. autre onglet) : pas d'erreur de clé étrangère (500) — création
        implicite d'une nouvelle conversation et sauvegarde dedans.
        L'unicité des conversations est garantie par l'id (AUTOINCREMENT),
        jamais par le titre : la même question fait deux conversations
        distinctes (distinguées par id + date)."""
        store = ConversationStore(db_path=tmp_path / "conv.db")
        main.app.state.conversation_store = store

        from ask_service import AskConfig, AskService
        from search_service import SearchConfig, SearchService
        from chunk_schema import Chunk
        import sparse

        def _make_chunk(chunk_id: str, text: str) -> Chunk:
            return Chunk(
                chunk_id=chunk_id,
                doc_id="bct_2024_01",
                page=1,
                chunk_index=0,
                text=text,
                token_count=len(text.split()),
                char_start=0,
                char_end=len(text),
                type="circulaire",
                circulaire_num="2024-01",
                numero="2024-01",
                file="bct_2024-01.pdf",
            )

        def mock_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1] * 1024})
            if path == "/collections/bct_chunks/points/query":
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                {
                                    "id": "u1",
                                    "score": 0.7,
                                    "payload": {
                                        "chunk_id": "c1",
                                        "doc_id": "bct_2024_01",
                                        "page": 1,
                                        "text": "TUNIBOR publié à 11h.",
                                        "article_num": "16",
                                        "circulaire_num": "2018-12",
                                    },
                                }
                            ]
                        }
                    },
                )
            if path == "/api/chat":
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Le TUNIBOR est publié à 11h [S1].",
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")

        search = SearchService(
            client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
            config=SearchConfig(bm25_index=Path("inert")),
        )
        search._sparse_index = sparse.build_index(
            [_make_chunk("c1", "TUNIBOR publié à 11h.")]
        )
        config = AskConfig(log_path=tmp_path / "logs" / "rag_queries.jsonl")
        main.app.state.service = search
        main.app.state.ask_service = AskService(
            search_service=search, config=config, store=store
        )

        client = TestClient(main.app)
        resp = client.post(
            "/ask",
            json={
                "question": "À quelle heure le TUNIBOR ?",
                "mode": "hybrid",
                "conversation_id": 999,  # inexistant (jamais créé)
            },
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        new_id = body["conversation_id"]
        assert new_id is not None and new_id != 999
        assert store.get_conversation(new_id) is not None
        messages = store.get_messages(new_id)
        assert len(messages) == 2
        assert messages[0]["role"] == "user"
        assert messages[1]["role"] == "assistant"

    def test_ask_without_conversation_id_creates_one(self, tmp_path: Path):
        """Si conversation_id n'est pas fourni, une nouvelle conversation est créée."""
        store = ConversationStore(db_path=tmp_path / "conv.db")
        main.app.state.conversation_store = store

        from ask_service import AskConfig, AskService
        from search_service import SearchConfig, SearchService
        from chunk_schema import Chunk
        import sparse

        def _make_chunk(chunk_id: str, text: str) -> Chunk:
            return Chunk(
                chunk_id=chunk_id,
                doc_id="bct_2024_01",
                page=1,
                chunk_index=0,
                text=text,
                token_count=len(text.split()),
                char_start=0,
                char_end=len(text),
                type="circulaire",
                circulaire_num="2024-01",
                numero="2024-01",
                file="bct_2024_01.pdf",
            )

        def mock_handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path == "/api/tags":
                return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})
            if path == "/api/embeddings":
                return httpx.Response(200, json={"embedding": [0.1] * 1024})
            if path == "/collections/bct_chunks/points/query":
                return httpx.Response(
                    200,
                    json={
                        "result": {
                            "points": [
                                {
                                    "id": "u1",
                                    "score": 0.7,
                                    "payload": {
                                        "chunk_id": "c1",
                                        "doc_id": "bct_2024_01",
                                        "page": 1,
                                        "text": "Réponse mockée.",
                                        "article_num": "1",
                                        "circulaire_num": "2024-01",
                                    },
                                }
                            ]
                        }
                    },
                )
            if path == "/api/chat":
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Réponse [S1].",
                        }
                    },
                )
            raise AssertionError(f"chemin inattendu : {path}")

        search = SearchService(
            client=httpx.Client(transport=httpx.MockTransport(mock_handler)),
            config=SearchConfig(bm25_index=Path("inert")),
        )
        search._sparse_index = sparse.build_index(
            [_make_chunk("c1", "Réponse mockée.")]
        )
        config = AskConfig(log_path=tmp_path / "logs" / "rag_queries.jsonl")
        main.app.state.service = search
        main.app.state.ask_service = AskService(
            search_service=search, config=config, store=store
        )

        client = TestClient(main.app)
        resp = client.post(
            "/ask",
            json={"question": "Question sans conversation ?", "mode": "hybrid"},
        )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Une conversation a été créée automatiquement
        assert body["conversation_id"] is not None
        assert body["conversation_id"] > 0

        # Vérifier qu'elle existe en base
        conv = store.get_conversation(body["conversation_id"])
        assert conv is not None
        messages = store.get_messages(body["conversation_id"])
        assert len(messages) == 2
