/**
 * Client API HybridSearch Lab — typé, sans dépendance externe.
 *
 * Couvre toute la surface FastAPI : /search, /ask, /models, /health,
 * /evaluate, /question-metrics, /evaluate-answer
 * (/ingest multipart prévu pour une future vue upload).
 * Base URL : VITE_API_URL ou http://127.0.0.1:8000 par défaut.
 */

export const API_BASE: string =
  (import.meta.env.VITE_API_URL as string | undefined) ?? "http://127.0.0.1:8000";

export type SearchMode = "dense" | "sparse" | "hybrid" | "hybrid_rerank";
export type DatasetName = "frozen" | "validation_b";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(`HTTP ${status} : ${detail}`);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, init);
  } catch (cause) {
    throw new ApiError(0, `API injoignable sur ${API_BASE} (${String(cause)})`);
  }
  if (!response.ok) {
    let detail = response.statusText;
    try {
      const body = (await response.json()) as { detail?: unknown };
      if (typeof body.detail === "string") detail = body.detail;
      else if (body.detail !== undefined) detail = JSON.stringify(body.detail);
    } catch {
      /* corps non JSON : on garde le statusText */
    }
    throw new ApiError(response.status, detail);
  }
  // 204 No Content (ex. DELETE /conversations/{id}) : corps vide,
  // rien à désérialiser — response.json() lèverait SyntaxError.
  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

/* ---------------------------------- /search --------------------------------- */

export interface SearchHit {
  rank: number;
  chunk_id: string;
  doc_id: string;
  page: number;
  score: number;
  text: string;
  article_num: string | null;
  circulaire_num: string | null;
  /** Mode hybrid : rang du chunk dans chaque classement source. */
  ranks: Record<string, number> | null;
  /** Mode hybrid_rerank : score cross-encoder du reranker. */
  rerank_score: number | null;
}

export interface SearchResponse {
  query: string;
  mode: string;
  top_k: number;
  results: SearchHit[];
}

export function search(
  query: string,
  mode: SearchMode = "hybrid",
  top_k = 5,
): Promise<SearchResponse> {
  return request<SearchResponse>("/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, mode, top_k }),
  });
}

/* ----------------------------------- /ask ----------------------------------- */

export interface AskSource {
  rank: number;
  chunk_id: string;
  doc_id: string;
  circulaire_num: string | null;
  article_num: string | null;
  page: number;
  score: number;
}

export interface AskResponse {
  question: string;
  mode: string;
  model: string;
  refused: boolean;
  answer: string;
  sources: AskSource[];
  retrieval_ms: number;
  generation_ms: number;
  latency_ms: number;
  /** Conversation où /ask a persisté user + assistant (création implicite
   *  si aucun id n'était transmis). */
  conversation_id: number | null;
  /** Id DB du message assistant — cible de la persistance des métriques
   *  (RAGAS, question-metrics) : POST .../messages/{id}/metrics. */
  message_id: number | null;
}

export interface AskOptions {
  mode?: SearchMode;
  top_k?: number;
  model?: string;
  /** Id de la conversation : /ask y enregistre user + assistant (sinon
   *  création implicite côté backend). Évite les doublons même titre. */
  conversation_id?: number;
}

export function ask(question: string, options: AskOptions = {}): Promise<AskResponse> {
  const { mode = "hybrid", top_k = 3, model = "qwen3.5:9b", conversation_id } = options;
  return request<AskResponse>("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode, top_k, model, conversation_id }),
  });
}

/* --------------------------------- /models ---------------------------------- */

export interface ModelsResponse {
  models: string[];
  default: string | null;
}

export function getModels(): Promise<ModelsResponse> {
  return request<ModelsResponse>("/models");
}

/* --------------------------------- /health ---------------------------------- */

export interface HealthResponse {
  status: string;
  modes: string[];
  default_mode: string;
  qdrant_points: number | null;
  qdrant_error: string | null;
}

export function getHealth(): Promise<HealthResponse> {
  return request<HealthResponse>("/health");
}

/* -------------------------------- /evaluate --------------------------------- */

export interface EvaluateCell {
  n: number;
  "recall@5": number;
  "ndcg@5": number;
  "precision@5": number;
  "mrr@5": number;
  "hit_rate@5": number;
}

export interface EvaluateResponse {
  dataset: string;
  n_questions: number;
  k: number;
  summary: Record<string, EvaluateCell>;
  csv_path: string;
  md_path: string;
  duration_s: number;
}

export function evaluate(dataset: DatasetName = "frozen"): Promise<EvaluateResponse> {
  return request<EvaluateResponse>("/evaluate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset }),
  });
}

/* --------------------------- /question-metrics --------------------------- */

export interface QuestionMetricsResponse {
  matched: boolean;
  question_id: string | null;
  source_set: string | null;
  category: string | null;
  mode: string;
  k: number;
  recall_at_5: number | null;
  ndcg_at_5: number | null;
  precision_at_5: number | null;
  mrr_at_5: number | null;
  hit_rate_at_5: number | null;
  relevant_chunks: string[] | null;
  retrieved_chunk_ids: string[] | null;
  duration_s: number;
}

/** Recall@5 / NDCG@5 RÉELS si la question appartient au jeu gelé ou au set B. */
export function questionMetrics(
  question: string,
  mode: SearchMode = "hybrid",
): Promise<QuestionMetricsResponse> {
  return request<QuestionMetricsResponse>("/question-metrics", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode }),
  });
}

/* --------------------------- /evaluate-answer --------------------------- */

export interface EvaluateAnswerResponse {
  faithfulness: number | null;
  answer_relevancy: number | null;
  n_contexts: number;
  duration_s: number;
  error: string;
}

/**
 * RAGAS à la demande sur UNE réponse (faithfulness + answer relevancy) —
 * juge local qwen3.5:9b : coût mesuré ~2-5 min (requête longue).
 */
export function evaluateAnswer(
  question: string,
  answer: string,
  sourceChunkIds: string[],
): Promise<EvaluateAnswerResponse> {
  return request<EvaluateAnswerResponse>("/evaluate-answer", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, answer, source_chunk_ids: sourceChunkIds }),
  });
}

/* ------------------------- /evaluate-retrieval ------------------------- */

export interface RetrievalVerdict {
  rank: number;
  chunk_id: string;
  /** 0 = non pertinent, 1 = partiel, 2 = entièrement (juge LLM). */
  relevance: number;
  reason: string;
  /** Cosinus bge-m3 (question ↔ chunk), null si embeddings indisponibles. */
  similarity: number | null;
}

export interface EvaluateRetrievalResponse {
  n_chunks: number;
  precision_at_k: number | null;
  hit_rate_at_k: number | null;
  mrr_at_k: number | null;
  ndcg_at_k: number | null;
  similarity_mean: number | null;
  similarity_max: number | null;
  judge_model: string;
  embeddings_model: string;
  duration_s: number;
  verdicts: RetrievalVerdict[];
  error: string;
}

/** Métriques de retrieval à la demande — juge LLM (qwen3.5:9b, même juge que
 *  RAGAS) + embeddings (bge-m3) : verdicts par chunk 0/1/2 + métriques
 *  normalisées [0,1]. Recall non calculé (exige la vérité terrain complète —
 *  omission consignée, jamais imputée). Persisté via saveMessageMetrics. */
export function evaluateRetrieval(
  question: string,
  sourceChunkIds: string[],
): Promise<EvaluateRetrievalResponse> {
  return request<EvaluateRetrievalResponse>("/evaluate-retrieval", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, source_chunk_ids: sourceChunkIds }),
  });
}

/* ----------------------------- /conversations ----------------------------- */

export interface Conversation {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
}

export interface ConversationCreate {
  title?: string;
}

/** Métriques persistées sur le message (colonne SQLite `metrics` JSON —
 *  fusion clé par clé côté backend : ragas et q_metrics coexistent). */
export interface MessageMetrics {
  ragas?: EvaluateAnswerResponse | null;
  q_metrics?: QuestionMetricsResponse | null;
  retrieval_judged?: EvaluateRetrievalResponse | null;
}

export interface Message {
  id: number;
  conversation_id: number;
  role: "user" | "assistant" | "error";
  text: string;
  sources: any[] | null;
  retrieval_ms: number | null;
  generation_ms: number | null;
  latency_ms: number | null;
  model: string | null;
  mode: string | null;
  /** Métriques persistées (RAGAS + question-metrics) — null si aucune. */
  metrics?: MessageMetrics | null;
  created_at: string;
}

export interface MessageCreate {
  role: "user" | "assistant" | "error";
  text: string;
  sources?: any[];
  retrieval_ms?: number;
  generation_ms?: number;
  latency_ms?: number;
  model?: string;
  mode?: string;
}

export interface ConversationListItem {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
}

/* ----------------------------------- /conversations --------------------------- */

export function getConversations(): Promise<ConversationListItem[]> {
  return request<ConversationListItem[]>("/conversations", {
    method: "GET",
  });
}

export function createConversation(
  title?: string,
): Promise<Conversation> {
  return request<Conversation>("/conversations", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ title }),
  });
}

export function getConversationMessages(
  conversationId: number,
): Promise<Message[]> {
  return request<Message[]>(`/conversations/${conversationId}/messages`, {
    method: "GET",
  });
}

export function addConversationMessage(
  conversationId: number,
  body: MessageCreate,
): Promise<Message> {
  return request<Message>(`/conversations/${conversationId}/messages`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
}

export function updateConversationTitle(
  conversationId: number,
  title: string,
): Promise<{ status: string; title: string }> {
  return request<{ status: string; title: string }>(
    `/conversations/${conversationId}/title`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title }),
    },
  );
}

export function deleteConversation(conversationId: number): Promise<void> {
  return request<void>(`/conversations/${conversationId}`, {
    method: "DELETE",
  });
}

/** Persiste les métriques d'un message (RAGAS et/ou question-metrics) —
 *  fusion clé par clé côté backend (l'une n'écrase pas l'autre). */
export function saveMessageMetrics(
  conversationId: number,
  messageId: number,
  payload: {
    ragas?: EvaluateAnswerResponse;
    q_metrics?: QuestionMetricsResponse;
    retrieval_judged?: EvaluateRetrievalResponse;
  },
): Promise<void> {
  return request<void>(
    `/conversations/${conversationId}/messages/${messageId}/metrics`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}