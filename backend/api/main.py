"""API FastAPI HybridSearch Lab — endpoint `/search`.

Expose le SearchService (dense | sparse | hybrid) en HTTP, avec schéma
OpenAPI natif pour le test via Swagger :

    POST /search   {"query": "...", "mode": "dense|sparse|hybrid", "top_k": 5}
    GET  /health   état du service (comptes Qdrant, mode par défaut)

Aucune persistance des requêtes ni des résultats (le log
d'audit `rag_queries.jsonl` concerne `/ask`, pas ici).
Les erreurs des services (Ollama/Qdrant down) -> HTTP 502, jamais un
fallback silencieux.

Usage:
    uvicorn backend.api.main:app --port 8000        (depuis la racine)
    python backend/api/main.py                       (équivalent, port 8000)
    Swagger UI : http://localhost:8000/docs
"""

from __future__ import annotations

import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, File, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _ROOT / "backend" / "retrieval",
    _ROOT / "backend" / "ingestion",
    _ROOT / "backend" / "generation",
    _ROOT / "backend" / "evaluation",
    _ROOT / "backend" / "api",
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import answer_metrics as ans_mod  # noqa: E402
import retrieval_judge as rj_mod  # noqa: E402
import conversation_store  # noqa: E402
import dense  # noqa: E402
import evaluate_service as eval_mod  # noqa: E402
import local_llm  # noqa: E402
import question_metrics as qm_mod  # noqa: E402
from ask_service import AskResult, AskService  # noqa: E402
from ingest_service import (  # noqa: E402
    IngestDuplicate,
    IngestRejection,
    IngestResult,
    IngestService,
)
from search_service import MODES, SearchConfig, SearchService  # noqa: E402


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, description="question/requête en français")
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=20)


class Hit(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    page: int
    score: float
    text: str
    article_num: str | None = None
    circulaire_num: str | None = None
    ranks: dict[str, int] | None = Field(
        default=None, description="mode hybrid : rang dans chaque classement source"
    )
    rerank_score: float | None = Field(
        default=None, description="mode hybrid_rerank : score cross-encoder du reranker"
    )


class SearchResponse(BaseModel):
    query: str
    mode: str
    top_k: int
    results: list[Hit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="question en français")
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=10)
    model: str = Field(
        default="qwen3.5:9b",
        description=(
            "modèle de génération local — tout modèle de GÉNÉRATION présent "
            "dans GET /models (Ollama local ; :cloud ET embedding/reranker "
            "exclus) ; défaut qwen3.5:9b, fallback recommandé qwen-16k. "
            "Hors liste : 400"
        ),
    )
    conversation_id: int | None = Field(
        default=None,
        description="ID de conversation existante pour rattacher ce message. "
        "Si absent, une nouvelle conversation est créée.",
    )


class Source(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    circulaire_num: str | None = None
    article_num: str | None = None
    page: int
    score: float


class AskResponse(BaseModel):
    question: str
    mode: str
    model: str
    refused: bool
    answer: str
    sources: list[Source]
    retrieval_ms: int
    generation_ms: int
    latency_ms: int
    conversation_id: int | None = None
    message_id: int | None = None  # id du message assistant (persistance métriques)


class EvaluateRequest(BaseModel):
    dataset: Literal["frozen", "validation_b"] = Field(
        default="frozen",
        description=(
            "frozen = jeu gelé eval/v1.2 (36 questions, officiel) ; "
            "validation_b = jeu de validation indépendant (17 questions)"
        ),
    )


class EvaluateResponse(BaseModel):
    dataset: str
    n_questions: int
    k: int
    summary: dict[str, dict[str, Any]]
    csv_path: str
    md_path: str
    duration_s: float


class QuestionMetricsRequest(BaseModel):
    question: str = Field(min_length=1, description="question posée dans le chat")
    mode: Literal["dense", "sparse", "hybrid", "hybrid_rerank"] = "hybrid"


class QuestionMetricsResponse(BaseModel):
    matched: bool = Field(description="question présente dans le jeu gelé ou le set B")
    question_id: str | None = None
    source_set: str | None = None
    category: str | None = None
    mode: str
    k: int
    recall_at_5: float | None = None
    ndcg_at_5: float | None = None
    precision_at_5: float | None = None
    mrr_at_5: float | None = None
    hit_rate_at_5: float | None = None
    relevant_chunks: list[str] | None = None
    retrieved_chunk_ids: list[str] | None = None
    duration_s: float = 0.0


class EvaluateAnswerRequest(BaseModel):
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunk_ids des sources de la réponse (contextes pour le juge)",
    )


class EvaluateAnswerResponse(BaseModel):
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    n_contexts: int
    duration_s: float
    error: str = ""


class EvaluateRetrievalRequest(BaseModel):
    question: str = Field(min_length=1)
    source_chunk_ids: list[str] = Field(
        default_factory=list,
        description="chunk_ids des sources récupérées (jugées par le LLM + embeddings)",
    )


class RetrievalVerdictOut(BaseModel):
    rank: int
    chunk_id: str
    relevance: int  # 0 = non pertinent, 1 = partiel, 2 = entièrement (juge LLM)
    reason: str = ""
    similarity: float | None = None  # cosinus bge-m3 (question ↔ chunk)


class EvaluateRetrievalResponse(BaseModel):
    n_chunks: int
    precision_at_k: float | None = None
    hit_rate_at_k: float | None = None
    mrr_at_k: float | None = None
    ndcg_at_k: float | None = None
    similarity_mean: float | None = None
    similarity_max: float | None = None
    judge_model: str = ""
    embeddings_model: str = ""
    duration_s: float = 0.0
    verdicts: list[RetrievalVerdictOut] = Field(default_factory=list)
    error: str = ""


# ------------------------------------------------------------------
# Conversations (historique Chat RAG)
# ------------------------------------------------------------------


class MessageCreate(BaseModel):
    role: str = Field(
        ..., description="rôle du message : 'user', 'assistant' ou 'error'"
    )
    text: str = Field(min_length=1, description="contenu du message")
    sources: list[dict[str, Any]] | None = Field(
        default=None, description="sources citées (chunk_id, page, etc.)"
    )
    retrieval_ms: int | None = None
    generation_ms: int | None = None
    latency_ms: int | None = None
    model: str | None = None
    mode: str | None = None


class Message(BaseModel):
    id: int
    conversation_id: int
    role: str
    text: str
    sources: list[dict[str, Any]] | None = None
    retrieval_ms: int | None = None
    generation_ms: int | None = None
    latency_ms: int | None = None
    model: str | None = None
    mode: str | None = None
    metrics: dict[str, Any] | None = None
    created_at: str


class MessageMetricsUpdate(BaseModel):
    ragas: dict[str, Any] | None = Field(
        default=None,
        description=(
            "résultat RAGAS persisté (faithfulness, answer_relevancy, "
            "n_contexts, duration_s, error)"
        ),
    )
    q_metrics: dict[str, Any] | None = Field(
        default=None,
        description="métriques de retrieval persistées (/question-metrics)",
    )
    retrieval_judged: dict[str, Any] | None = Field(
        default=None,
        description=(
            "métriques de retrieval jugées LLM + embeddings persistées "
            "(/evaluate-retrieval)"
        ),
    )


class Conversation(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str


class ConversationCreate(BaseModel):
    title: str = Field(default="Nouvelle conversation", min_length=1, max_length=200)


class ConversationListItem(BaseModel):
    id: int
    title: str
    created_at: str
    updated_at: str


class IngestResponse(BaseModel):
    doc_id: str
    pages: int
    chunks: int
    dense_upserted: int
    bm25_chunks_total: int
    sha256: str
    file: str
    pii_policy: str = "block"
    message: str


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    yield
    service: SearchService | None = getattr(application.state, "service", None)
    if service is not None:
        service.close()


# CORS restreint au frontend local : le dev server Vite tourne
# sur localhost:5173 ; aucune origine distante n'est autorisée
# (pas d'exposition réseau du lab).
ALLOWED_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173"]

app = FastAPI(
    lifespan=lifespan,
    title="HybridSearch Lab API",
    version="0.1.0",
    description=(
        "Recherche dense (bge-m3/Qdrant), sparse (BM25) et hybride (RRF) "
        "sur 19 circulaires/décisions BCT — lab pédagogique local."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service(request: Request) -> SearchService:
    """Dépendance : service partagé (app.state), injectable en test."""
    service = getattr(request.app.state, "service", None)
    if service is None:
        service = SearchService(config=SearchConfig())
        request.app.state.service = service
    return service


def get_ingest_service(request: Request) -> IngestService:
    """Dépendance : service d'ingestion partagé, injectable en test."""
    service = getattr(request.app.state, "ingest_service", None)
    if service is None:
        service = IngestService(client=get_service(request).client)
        request.app.state.ingest_service = service
    return service


def get_ask_service(request: Request) -> AskService:
    """Dépendance : service RAG /ask, injectable en test (client partagé)."""
    service = getattr(request.app.state, "ask_service", None)
    if service is None:
        store = getattr(request.app.state, "conversation_store", None)
        if store is None:
            store = conversation_store.ConversationStore()
            request.app.state.conversation_store = store
        service = AskService(search_service=get_service(request), store=store)
        request.app.state.ask_service = service
    return service


def get_evaluate_service(request: Request, dataset: str) -> eval_mod.EvaluateService:
    """Dépendance : service d'évaluation, injectable en test.

    search_fn branchée sur le SearchService partagé (retries intégrées au
    service d'évaluation). Artefacts distincts pour le set B (rôle ≠ jeu gelé).
    """
    override = getattr(request.app.state, "evaluate_service", None)
    if override is not None:
        return override
    search = get_service(request)

    def search_fn(question: str, mode: str, top_k: int) -> list[str]:
        return [
            h.chunk_id for h in search.search(question, mode=mode, top_k=top_k).results
        ]

    if dataset == "validation_b":
        config = eval_mod.EvaluateConfig(
            gt_path=eval_mod.DEFAULT_GT_SET_B,
            csv_path=eval_mod.DEFAULT_CSV_SET_B,
            md_path=eval_mod.DEFAULT_MD_SET_B,
        )
    else:
        config = eval_mod.EvaluateConfig()
    return eval_mod.EvaluateService(search_fn=search_fn, config=config)


def get_question_metrics_service(request: Request) -> qm_mod.QuestionMetricsService:
    """Dépendance : métriques de retrieval par question, injectable en test."""
    override = getattr(request.app.state, "question_metrics_service", None)
    if override is not None:
        return override
    search = get_service(request)

    def search_fn(question: str, mode: str, top_k: int) -> list[str]:
        return [
            h.chunk_id for h in search.search(question, mode=mode, top_k=top_k).results
        ]

    return qm_mod.QuestionMetricsService(search_fn=search_fn)


def get_answer_metrics_service(request: Request) -> ans_mod.AnswerMetricsService:
    """Dépendance : métriques RAGAS par réponse, injectable en test."""
    override = getattr(request.app.state, "answer_metrics_service", None)
    if override is not None:
        return override
    return ans_mod.AnswerMetricsService()


def get_retrieval_judge_service(request: Request) -> rj_mod.RetrievalJudgeService:
    """Dépendance : métriques de retrieval jugées (LLM + embeddings), injectable."""
    override = getattr(request.app.state, "retrieval_judge_service", None)
    if override is not None:
        return override
    return rj_mod.RetrievalJudgeService()


def get_conversation_store(request: Request) -> conversation_store.ConversationStore:
    """Dépendance : magasin de conversations, injectable en test."""
    store = getattr(request.app.state, "conversation_store", None)
    if store is None:
        store = conversation_store.ConversationStore()
        request.app.state.conversation_store = store
    return store


@app.get("/models")
def models(request: Request) -> dict[str, Any]:
    """Modèles de génération sélectionnables : l'Ollama LOCAL réel, :cloud ET
    non-générateurs (embedding/reranking) filtrés.

    Source pour le dropdown du Chat RAG ; politique locale uniquement
    « local uniquement », sans modèle codé en dur.
    """
    service: SearchService = get_service(request)
    try:
        available = local_llm.list_local_models(
            service.client, service.config.ollama_url
        )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Ollama injoignable : {type(exc).__name__}",
        ) from exc
    default = (
        local_llm.DEFAULT_MODEL
        if local_llm.DEFAULT_MODEL in available
        else (available[0] if available else None)
    )
    return {"models": available, "default": default}


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    service: SearchService = get_service(request)
    points: int | None = None
    qdrant_error: str | None = None
    try:
        points = dense.count_points(
            service.client, service.config.qdrant_url, service.config.collection
        )
    except httpx.HTTPError as exc:
        qdrant_error = f"{type(exc).__name__}: Qdrant injoignable"
    reranker_error: str | None = None
    try:
        with httpx.Client(timeout=5.0) as rc:
            rc.post(
                f"{service.config.reranker_url}/v1/rerank",
                json={"query": "healthcheck", "documents": ["test"], "top_n": 1},
            )
    except httpx.HTTPError as exc:
        reranker_error = f"{type(exc).__name__}: reranker injoignable"
    return {
        "status": "ok" if points is not None and reranker_error is None else "degraded",
        "modes": list(MODES),
        "default_mode": "hybrid",
        "qdrant_points": points,
        "qdrant_error": qdrant_error,
        "reranker_error": reranker_error,
    }


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest, request: Request) -> SearchResponse:
    service: SearchService = get_service(request)
    try:
        result = service.search(body.query, mode=body.mode, top_k=body.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, httpx.HTTPError) as exc:
        # Service amont (Ollama/Qdrant) en échec : pas de fallback silencieux.
        raise HTTPException(
            status_code=502,
            detail=f"service de retrieval en échec : {type(exc).__name__}",
        ) from exc
    return SearchResponse(
        query=result.query,
        mode=result.mode,
        top_k=result.top_k,
        results=[
            Hit(
                rank=h.rank,
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                page=h.page,
                score=h.score,
                text=h.text,
                article_num=h.article_num,
                circulaire_num=h.circulaire_num,
                ranks=h.ranks,
                rerank_score=h.rerank_score,
            )
            for h in result.results
        ],
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    service: AskService = get_ask_service(request)
    try:
        result: AskResult = service.ask(
            body.question,
            mode=body.mode,
            top_k=body.top_k,
            model=body.model,
            conversation_id=body.conversation_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, httpx.HTTPError) as exc:
        # Ollama/Qdrant en échec (retrieval ou génération) : pas de fallback.
        raise HTTPException(
            status_code=502,
            detail=f"service RAG en échec : {type(exc).__name__}",
        ) from exc
    return AskResponse(
        question=result.question,
        mode=result.mode,
        model=result.model,
        refused=result.refused,
        answer=result.answer,
        sources=[Source(**s.__dict__) for s in result.sources],
        retrieval_ms=result.retrieval_ms,
        generation_ms=result.generation_ms,
        latency_ms=result.latency_ms,
        conversation_id=result.conversation_id,
        message_id=result.message_id,
    )


@app.post("/evaluate", response_model=EvaluateResponse)
def evaluate(body: EvaluateRequest, request: Request) -> EvaluateResponse:
    service: eval_mod.EvaluateService = get_evaluate_service(request, body.dataset)
    try:
        result = service.run()
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"évaluation en échec : {type(exc).__name__}",
        ) from exc
    return EvaluateResponse(
        dataset=result.dataset,
        n_questions=result.n_questions,
        k=result.k,
        summary=result.summary,
        csv_path=result.csv_path,
        md_path=result.md_path,
        duration_s=result.duration_s,
    )


@app.post("/question-metrics", response_model=QuestionMetricsResponse)
def question_metrics(
    body: QuestionMetricsRequest, request: Request
) -> QuestionMetricsResponse:
    """Recall@5 / NDCG@5 RÉELS si la question correspond au jeu gelé ou au set B.

    k=5 figé (protocole d'évaluation) ; correspondance par normalisation
    conservatrice (pas de fuzzy) ; sans correspondance : matched=false
    (« hors jeu » — honnête). Vérités terrain en lecture seule.
    """
    service: qm_mod.QuestionMetricsService = get_question_metrics_service(request)
    try:
        result = service.run(body.question, mode=body.mode)
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        raise HTTPException(
            status_code=502,
            detail=f"retrieval en échec : {type(exc).__name__}",
        ) from exc
    return QuestionMetricsResponse(
        matched=result.matched,
        question_id=result.question_id,
        source_set=result.source_set,
        category=result.category,
        mode=result.mode,
        k=result.k,
        recall_at_5=result.recall_at_5,
        ndcg_at_5=result.ndcg_at_5,
        precision_at_5=result.precision_at_5,
        mrr_at_5=result.mrr_at_5,
        hit_rate_at_5=result.hit_rate_at_5,
        relevant_chunks=result.relevant_chunks,
        retrieved_chunk_ids=result.retrieved_chunk_ids,
        duration_s=result.duration_s,
    )


@app.post("/evaluate-answer", response_model=EvaluateAnswerResponse)
def evaluate_answer(
    body: EvaluateAnswerRequest, request: Request
) -> EvaluateAnswerResponse:
    """RAGAS À LA DEMANDE sur UNE réponse (faithfulness + answer relevancy).

    Juge local (défaut qwen3.5:9b) + embeddings bge-m3 — coût mesuré ~100-380 s :
    requête longue, appelée par le frontend au clic (« Évaluer cette réponse »).
    NaN ragas → retry unique puis null honnête (jamais d'imputation) ; refus
    stricts non évalués (pas de contexte).
    """
    service: ans_mod.AnswerMetricsService = get_answer_metrics_service(request)
    result = service.evaluate(body.question, body.answer, body.source_chunk_ids)
    return EvaluateAnswerResponse(
        faithfulness=result.faithfulness,
        answer_relevancy=result.answer_relevancy,
        n_contexts=result.n_contexts,
        duration_s=result.duration_s,
        error=result.error,
    )


@app.post("/evaluate-retrieval", response_model=EvaluateRetrievalResponse)
def evaluate_retrieval(
    body: EvaluateRetrievalRequest, request: Request
) -> EvaluateRetrievalResponse:
    """Métriques de retrieval À LA DEMANDE sur UNE réponse — **juge LLM
    (qwen, défaut qwen3.5:9b — même juge que RAGAS, override
    `HSL_RAGAS_JUDGE_MODEL`) + embeddings bge-m3**.

    Pour les questions HORS jeu gelé (Recall@5/NDCG@5 exigent une vérité
    terrain humaine complète) : verdict de pertinence par chunk (0/1/2, JSON
    contraint par grammaire `format="json"`, `think=false`, timeout 600 s) +
    similarité cosinus — métriques normalisées [0,1] : precision@k, hit@k,
    MRR@k, NDCG@k gradé, similarité moyenne/max. **Recall@k non calculé**
    (exige la GT complète — omission consignée, jamais imputée).
    """
    service: rj_mod.RetrievalJudgeService = get_retrieval_judge_service(request)
    result = service.evaluate(body.question, body.source_chunk_ids)
    return EvaluateRetrievalResponse(
        n_chunks=result.n_chunks,
        precision_at_k=result.precision_at_k,
        hit_rate_at_k=result.hit_rate_at_k,
        mrr_at_k=result.mrr_at_k,
        ndcg_at_k=result.ndcg_at_k,
        similarity_mean=result.similarity_mean,
        similarity_max=result.similarity_max,
        judge_model=result.judge_model,
        embeddings_model=result.embeddings_model,
        duration_s=result.duration_s,
        verdicts=[RetrievalVerdictOut(**v.__dict__) for v in result.verdicts],
        error=result.error,
    )


# =====================================================================
# Conversations (historique Chat RAG)
# =====================================================================


@app.get("/conversations", response_model=list[ConversationListItem])
def list_conversations(
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> list[ConversationListItem]:
    """Liste toutes les conversations (triées par mise à jour décroissante)."""
    return [
        ConversationListItem(
            id=r["id"],
            title=r["title"],
            created_at=r["created_at"],
            updated_at=r["updated_at"],
        )
        for r in store.list_conversations()
    ]


@app.post("/conversations", response_model=Conversation)
def create_conversation(
    body: ConversationCreate,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> Conversation:
    """Crée une nouvelle conversation."""
    conv_id = store.create_conversation(body.title)
    row = store.get_conversation(conv_id)
    if row is None:
        raise HTTPException(status_code=500, detail="échec création conversation")
    return Conversation(
        id=row["id"],
        title=row["title"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


@app.get("/conversations/{conv_id}/messages", response_model=list[Message])
def get_conversation_messages(
    conv_id: int,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> list[Message]:
    """Retourne tous les messages d'une conversation."""
    # Vérifier que la conversation existe
    if store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="conversation introuvable")
    messages = store.get_messages(conv_id)
    return [
        Message(
            id=m["id"],
            conversation_id=m["conversation_id"],
            role=m["role"],
            text=m["text"],
            # Le store désérialise déjà `sources` (JSON → list) ; pas de
            # second json.loads ici (sinon TypeError → 500).
            sources=m["sources"],
            retrieval_ms=m["retrieval_ms"],
            generation_ms=m["generation_ms"],
            latency_ms=m["latency_ms"],
            model=m["model"],
            mode=m["mode"],
            metrics=m["metrics"],
            created_at=m["created_at"],
        )
        for m in messages
    ]


@app.post("/conversations/{conv_id}/messages", response_model=Message)
def add_conversation_message(
    conv_id: int,
    body: MessageCreate,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> Message:
    """Ajoute un message à une conversation."""
    if store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="conversation introuvable")
    msg_id = store.add_message(
        conversation_id=conv_id,
        role=body.role,
        text=body.text,
        sources=body.sources,
        retrieval_ms=body.retrieval_ms,
        generation_ms=body.generation_ms,
        latency_ms=body.latency_ms,
        model=body.model,
        mode=body.mode,
    )
    messages = store.get_messages(conv_id)
    msg = next(m for m in messages if m["id"] == msg_id)
    return Message(
        id=msg["id"],
        conversation_id=msg["conversation_id"],
        role=msg["role"],
        text=msg["text"],
        sources=msg["sources"],
        retrieval_ms=msg["retrieval_ms"],
        generation_ms=msg["generation_ms"],
        latency_ms=msg["latency_ms"],
        model=msg["model"],
        mode=msg["mode"],
        metrics=msg["metrics"],
        created_at=msg["created_at"],
    )


@app.put("/conversations/{conv_id}/title")
def update_conversation_title(
    conv_id: int,
    body: ConversationCreate,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> dict[str, str]:
    """Renomme une conversation."""
    if store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="conversation introuvable")
    if not store.update_conversation_title(conv_id, body.title):
        raise HTTPException(status_code=404, detail="conversation introuvable")
    return {"status": "ok", "title": body.title}


@app.delete("/conversations/{conv_id}", status_code=204)
def delete_conversation(
    conv_id: int,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> Response:
    """Supprime une conversation et tous ses messages."""
    if store.get_conversation(conv_id) is None:
        raise HTTPException(status_code=404, detail="conversation introuvable")
    store.delete_conversation(conv_id)
    return Response(status_code=204)


@app.post("/conversations/{conv_id}/messages/{message_id}/metrics", status_code=204)
def update_message_metrics(
    conv_id: int,
    message_id: int,
    body: MessageMetricsUpdate,
    request: Request,
    store: conversation_store.ConversationStore = Depends(get_conversation_store),
) -> Response:
    """Persiste les métriques d'un message (RAGAS / question-metrics /
    retrieval jugé).

    Fusion clé par clé : enregistrer ``ragas`` n'écrase pas ``q_metrics``
    (et inversement) — les chips survivent au rechargement de la page.
    404 si le message n'existe pas ou n'appartient pas à cette conversation.
    """
    msg = store.get_message(message_id)
    if msg is None or msg["conversation_id"] != conv_id:
        raise HTTPException(status_code=404, detail="message introuvable")
    payload: dict[str, Any] = {}
    if body.ragas is not None:
        payload["ragas"] = body.ragas
    if body.q_metrics is not None:
        payload["q_metrics"] = body.q_metrics
    if body.retrieval_judged is not None:
        payload["retrieval_judged"] = body.retrieval_judged
    if not payload:
        raise HTTPException(status_code=400, detail="aucune métrique fournie")
    store.update_message_metrics(message_id, payload)
    return Response(status_code=204)


@app.post("/ingest", response_model=IngestResponse)
async def ingest(
    request: Request,
    file: UploadFile = File(description="PDF réglementaire (texte natif, <= 20 Mo)"),
) -> IngestResponse:
    service: IngestService = get_ingest_service(request)
    pdf_bytes = await file.read()
    filename = file.filename or "upload.pdf"
    try:
        result: IngestResult = service.ingest_pdf(pdf_bytes, filename)
    except IngestDuplicate as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except IngestRejection as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, ValueError, httpx.HTTPError) as exc:
        # Service amont (Ollama/Qdrant) en échec ou anomalie (dimension de
        # vecteur inattendue) : pas de fallback silencieux ; reindex.py converge.
        raise HTTPException(
            status_code=502,
            detail=f"service d'indexation en échec : {type(exc).__name__}",
        ) from exc
    return IngestResponse(
        doc_id=result.doc_id,
        pages=result.pages,
        chunks=result.chunks,
        dense_upserted=result.dense_upserted,
        bm25_chunks_total=result.bm25_chunks_total,
        sha256=result.sha256,
        file=result.file,
        message=(
            f"Document '{result.doc_id}' indexé (dense + sparse) — "
            "document utilisateur non audité, hors corpus BCT figé."
        ),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
