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

export type SearchMode = "dense" | "sparse" | "hybrid";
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
}

export interface AskOptions {
  mode?: SearchMode;
  top_k?: number;
  model?: string;
}

export function ask(question: string, options: AskOptions = {}): Promise<AskResponse> {
  const { mode = "hybrid", top_k = 3, model = "qwen3:8b" } = options;
  return request<AskResponse>("/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, mode, top_k, model }),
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
 * juge local qwen3:8b : coût mesuré ~100-380 s (requête longue).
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