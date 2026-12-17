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
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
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
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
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


class SearchResponse(BaseModel):
    query: str
    mode: str
    top_k: int
    results: list[Hit]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, description="question en français")
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = Field(default=3, ge=1, le=10)
    model: str = Field(
        default="qwen3:8b",
        description=(
            "modèle de génération local — tout modèle présent dans GET /models "
            "(Ollama local, :cloud refusés) ; défaut qwen3:8b, fallback "
            "recommandé qwen3.5:4b. Hors liste : 400"
        ),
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
    mode: Literal["dense", "sparse", "hybrid"] = "hybrid"


class QuestionMetricsResponse(BaseModel):
    matched: bool = Field(description="question présente dans le jeu gelé ou le set B")
    question_id: str | None = None
    source_set: str | None = None
    category: str | None = None
    mode: str
    k: int
    recall_at_5: float | None = None
    ndcg_at_5: float | None = None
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
        service = AskService(search_service=get_service(request))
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


@app.get("/models")
def models(request: Request) -> dict[str, Any]:
    """Modèles de génération sélectionnables : l'Ollama LOCAL réel, :cloud filtrés.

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
    return {
        "status": "ok" if points is not None else "degraded",
        "modes": list(MODES),
        "default_mode": "hybrid",
        "qdrant_points": points,
        "qdrant_error": qdrant_error,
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
            )
            for h in result.results
        ],
    )


@app.post("/ask", response_model=AskResponse)
def ask(body: AskRequest, request: Request) -> AskResponse:
    service: AskService = get_ask_service(request)
    try:
        result: AskResult = service.ask(
            body.question, mode=body.mode, top_k=body.top_k, model=body.model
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
        relevant_chunks=result.relevant_chunks,
        retrieved_chunk_ids=result.retrieved_chunk_ids,
        duration_s=result.duration_s,
    )


@app.post("/evaluate-answer", response_model=EvaluateAnswerResponse)
def evaluate_answer(
    body: EvaluateAnswerRequest, request: Request
) -> EvaluateAnswerResponse:
    """RAGAS À LA DEMANDE sur UNE réponse (faithfulness + answer relevancy).

    Juge local qwen3:8b + embeddings bge-m3 — coût mesuré ~100-380 s :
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
