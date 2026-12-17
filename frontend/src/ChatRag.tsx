import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  ask,
  evaluateAnswer,
  getModels,
  questionMetrics,
  type AskSource,
  type EvaluateAnswerResponse,
  type QuestionMetricsResponse,
  type SearchMode,
} from "./api/client";

/**
 * Chat RAG : discussion humain ↔ agent sur le corpus BCT.
 * Chaque question part seule vers /ask (stateless — pas de mémoire
 * multi-tours ; l'audit vit côté serveur, logs/rag_queries.jsonl).
 * Par réponse : badge modèle local, answer, sources citées
 * (circ./art./page/chunk), latences retrieval/génération/total, et les
 * MÉTRIQUES PAR RÉPONSE :
 * - Recall@5 / NDCG@5 réels si la question appartient au jeu gelé (ou au
 *   set B) — /question-metrics (k=5 figé, correspondance conservatrice) ;
 * - couverture des citations ([S<n>] des sources citées dans la réponse) ;
 * - RAGAS à la demande : faithfulness / answer relevancy via le juge local
 *   qwen3:8b — /evaluate-answer (~2-3 min, NaN gérés honnêtement).
 */

interface AnswerMeta {
  question: string;
  model: string;
  refused: boolean;
  retrieval_ms: number;
  generation_ms: number;
  latency_ms: number;
  sources: AskSource[];
  cited_count: number;
  q_metrics: QuestionMetricsResponse | null;
  q_metrics_loading: boolean;
  q_metrics_error: string;
  ragas: EvaluateAnswerResponse | null;
  ragas_loading: boolean;
}

interface ChatMessage {
  id: number;
  role: "user" | "assistant" | "error";
  text: string;
  meta?: AnswerMeta;
}

const MODES: { id: SearchMode; label: string }[] = [
  { id: "hybrid", label: "Hybride (RRF)" },
  { id: "dense", label: "Dense" },
  { id: "sparse", label: "Sparse" },
];

/** Questions suggérées — textes EXACTS du jeu gelé (démontre les
 *  métriques de retrieval réelles) + un contrôle de refus hors corpus. */
const SUGGESTIONS: string[] = [
  "À quelle heure le TUNIBOR est-il publié chaque jour ouvré ?",
  "À quelles conditions un service permettant de payer ou de recevoir de l'argent depuis un téléphone mobile peut-il être fourni aux clients ?",
  "Quelles sont les conditions des emprunts extérieurs en devises d'une durée excédant douze mois selon la circulaire n°2020-13 ?",
  "Quel est le salaire du gouverneur de la BCT ?",
];

let nextId = 1;

function fmt(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : value.toFixed(3).replace(".", ",");
}

/** Nombre de sources récupérées effectivement citées ([S<n>]) dans la réponse. */
function countCited(answer: string, sources: AskSource[]): number {
  const cited = new Set<number>();
  const re = /\[S(\d+)\]/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(answer)) !== null) cited.add(Number(match[1]));
  return sources.filter((s) => cited.has(s.rank)).length;
}

function ChatRag() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [mode, setMode] = useState<SearchMode>("hybrid");
  const [model, setModel] = useState("");
  const [models, setModels] = useState<string[]>([]);
  const [defaultModel, setDefaultModel] = useState<string | null>(null);
  const [modelsError, setModelsError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [ragasBusy, setRagasBusy] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    void (async () => {
      try {
        const m = await getModels();
        setModels(m.models);
        setDefaultModel(m.default);
        setModel(m.default ?? m.models[0] ?? "");
      } catch (e) {
        setModelsError(e instanceof ApiError ? e.detail : String(e));
      }
    })();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  function patchMeta(id: number, patch: Partial<AnswerMeta>) {
    setMessages((prev) =>
      prev.map((m) => (m.id === id && m.meta ? { ...m, meta: { ...m.meta, ...patch } } : m)),
    );
  }

  /** Métriques de retrieval réelles si la question correspond au jeu (instantané). */
  function loadQuestionMetrics(msgId: number, question: string, searchMode: SearchMode) {
    patchMeta(msgId, { q_metrics_loading: true });
    void (async () => {
      try {
        const qm = await questionMetrics(question, searchMode);
        patchMeta(msgId, { q_metrics: qm, q_metrics_loading: false });
      } catch (e) {
        patchMeta(msgId, {
          q_metrics_loading: false,
          q_metrics_error: e instanceof ApiError ? e.detail : String(e),
        });
      }
    })();
  }

  /** RAGAS à la demande sur UNE réponse — sérialisé (juge local unique). */
  async function evaluateRagas(msg: ChatMessage) {
    if (!msg.meta || ragasBusy) return;
    setRagasBusy(true);
    patchMeta(msg.id, { ragas_loading: true, ragas: null });
    try {
      const res = await evaluateAnswer(
        msg.meta.question,
        msg.text,
        msg.meta.sources.map((s) => s.chunk_id),
      );
      patchMeta(msg.id, { ragas: res, ragas_loading: false });
    } catch (e) {
      patchMeta(msg.id, {
        ragas_loading: false,
        ragas: {
          faithfulness: null,
          answer_relevancy: null,
          n_contexts: 0,
          duration_s: 0,
          error: e instanceof ApiError ? e.detail : String(e),
        },
      });
    } finally {
      setRagasBusy(false);
    }
  }

  async function send(event: React.FormEvent) {
    event.preventDefault();
    const question = input.trim();
    if (!question || busy) return;
    setBusy(true);
    setInput("");
    setMessages((prev) => [...prev, { id: nextId++, role: "user", text: question }]);
    try {
      const answer = await ask(question, { mode, top_k: 3, model: model || undefined });
      const assistantId = nextId++;
      setMessages((prev) => [
        ...prev,
        {
          id: assistantId,
          role: "assistant",
          text: answer.answer,
          meta: {
            question,
            model: answer.model,
            refused: answer.refused,
            retrieval_ms: answer.retrieval_ms,
            generation_ms: answer.generation_ms,
            latency_ms: answer.latency_ms,
            sources: answer.sources,
            cited_count: countCited(answer.answer, answer.sources),
            q_metrics: null,
            q_metrics_loading: false,
            q_metrics_error: "",
            ragas: null,
            ragas_loading: false,
          },
        },
      ]);
      loadQuestionMetrics(assistantId, question, mode);
    } catch (e) {
      setMessages((prev) => [
        ...prev,
        {
          id: nextId++,
          role: "error",
          text: e instanceof ApiError ? e.detail : String(e),
        },
      ]);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="chat">
      <div className="chat-controls">
        <select value={mode} onChange={(e) => setMode(e.target.value as SearchMode)} aria-label="Mode de retrieval">
          {MODES.map((m) => (
            <option key={m.id} value={m.id}>
              {m.label}
            </option>
          ))}
        </select>
        <select value={model} onChange={(e) => setModel(e.target.value)} aria-label="Modèle local">
          {models.map((m) => (
            <option key={m} value={m}>
              {m}
            </option>
          ))}
        </select>
        {modelsError && <span className="col-error">⚠️ Modèles : {modelsError}</span>}
        {defaultModel && <small className="hint">défaut : {defaultModel}</small>}
      </div>

      <div className="chat-log">
        {messages.length === 0 && (
          <>
            <p className="hint">
              Posez une question sur la réglementation BCT — la réponse cite ses sources
              (circulaire, article, page, chunk), affiche ses latences et, si la question
              appartient au jeu gelé, ses <strong>métriques de retrieval réelles</strong>{" "}
              (Recall@5 / NDCG@5, k=5). Le bouton « Évaluer la réponse » lance le juge
              RAGAS local sur cette réponse (~2-3 min). Modèle sélectionnable parmi les
              modèles <strong>locaux</strong> (Ollama).
            </p>
            <div className="chat-suggestions" aria-label="Questions suggérées">
              {SUGGESTIONS.map((q) => (
                <button
                  key={q}
                  type="button"
                  className="suggest-chip"
                  disabled={busy}
                  onClick={() => setInput(q)}
                >
                  {q}
                </button>
              ))}
            </div>
          </>
        )}
        {messages.map((m) => (
          <ChatBubble
            key={m.id}
            message={m}
            ragasBusy={ragasBusy}
            onEvaluate={(msg) => void evaluateRagas(msg)}
          />
        ))}
        {busy && (
          <p className="hint">Génération en cours (le modèle local peut prendre 10 à 40 s)…</p>
        )}
        <div ref={bottomRef} />
      </div>

      <form className="chat-form" onSubmit={send}>
        <input
          className="query-input"
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ex. : quelles sont les obligations de contrôle interne contre le blanchiment ?"
          aria-label="Question"
          disabled={busy}
        />
        <button className="search-btn" type="submit" disabled={busy || !input.trim()}>
          {busy ? "…" : "Demander"}
        </button>
      </form>
    </section>
  );
}

function ChatBubble({
  message,
  ragasBusy,
  onEvaluate,
}: {
  message: ChatMessage;
  ragasBusy: boolean;
  onEvaluate: (msg: ChatMessage) => void;
}) {
  if (message.role === "user") {
    return (
      <div className="msg msg-user">
        <div className="msg-body">{message.text}</div>
      </div>
    );
  }
  if (message.role === "error") {
    return (
      <div className="msg msg-error">
        <div className="msg-body">⚠️ {message.text}</div>
      </div>
    );
  }
  const meta = message.meta;
  return (
    <div className={`msg msg-assistant ${meta?.refused ? "msg-refused" : ""}`}>
      {meta && (
        <div className="msg-badge">
          🤖 {meta.model} (local, Ollama) · 📚 corpus BCT · ⚠️ outil pédagogique — pas un
          avis juridique
        </div>
      )}
      <div className="msg-body">{message.text}</div>
      {meta && (
        <>
          <div className="msg-latency">
            ⏱ retrieval {(meta.retrieval_ms / 1000).toFixed(1)} s · génération{" "}
            {(meta.generation_ms / 1000).toFixed(1)} s · total{" "}
            {(meta.latency_ms / 1000).toFixed(1)} s
          </div>
          {meta.sources.length > 0 && (
            <div className="msg-sources">
              <strong>Sources citées :</strong>
              <ul>
                {meta.sources.map((s) => (
                  <li key={`${s.rank}-${s.chunk_id}`}>
                    [S{s.rank}]{" "}
                    {s.circulaire_num ? `circulaire n°${s.circulaire_num}` : s.doc_id}
                    {s.article_num ? `, article ${s.article_num}` : ""}, page {s.page} ·{" "}
                    <code>{s.chunk_id}</code> · score {s.score.toFixed(4)}
                  </li>
                ))}
              </ul>
            </div>
          )}
          <div className="ans-metrics">
            {meta.q_metrics_loading && (
              <span className="hint">📊 métriques de retrieval (k=5)…</span>
            )}
            {meta.q_metrics?.matched && (
              <span className="ans-chip ans-chip-metric">
                📊 {meta.q_metrics.question_id} ·{" "}
                {meta.q_metrics.source_set === "frozen" ? "jeu gelé" : "validation B"} ·
                Recall@5 {fmt(meta.q_metrics.recall_at_5)} · NDCG@5{" "}
                {fmt(meta.q_metrics.ndcg_at_5)} · k={meta.q_metrics.k} · {meta.q_metrics.mode}
              </span>
            )}
            {meta.q_metrics && !meta.q_metrics.matched && !meta.q_metrics_loading && (
              <span className="ans-chip">
                📊 question hors jeu gelé — pas de vérité terrain (R@5 / NDCG non calculables)
              </span>
            )}
            {meta.q_metrics_error && (
              <span className="col-error">⚠️ {meta.q_metrics_error}</span>
            )}
            {!meta.refused && meta.sources.length > 0 && (
              <span className="ans-chip">
                🔗 {meta.cited_count}/{meta.sources.length} source
                {meta.sources.length > 1 ? "s" : ""} citée{meta.sources.length > 1 ? "s" : ""}
              </span>
            )}
            {meta.ragas_loading && (
              <span className="hint">
                🧮 Évaluation RAGAS en cours (juge local qwen3:8b, ~2-3 min)…
              </span>
            )}
            {meta.ragas && !meta.ragas_loading && (
              <span
                className={meta.ragas.error ? "ans-chip ans-chip-warn" : "ans-chip ans-chip-metric"}
              >
                🧮{" "}
                {meta.ragas.error
                  ? `RAGAS : ${meta.ragas.error}${
                      meta.ragas.answer_relevancy !== null
                        ? ` · Relevancy ${fmt(meta.ragas.answer_relevancy)}`
                        : ""
                    }`
                  : `Faithfulness ${fmt(meta.ragas.faithfulness)} · Relevancy ${fmt(
                      meta.ragas.answer_relevancy,
                    )} — ${Math.round(meta.ragas.duration_s)} s, ${meta.ragas.n_contexts} contexte${
                      meta.ragas.n_contexts > 1 ? "s" : ""
                    }`}
              </span>
            )}
            {!meta.refused && !meta.ragas && !meta.ragas_loading && (
              <button
                type="button"
                className="eval-btn"
                disabled={ragasBusy}
                onClick={() => onEvaluate(message)}
                title="Évalue cette réponse avec le juge RAGAS local (qwen3:8b) — ~2-3 min"
              >
                🧮 Évaluer la réponse (RAGAS ~2-3 min)
              </button>
            )}
          </div>
        </>
      )}
    </div>
  );
}

export default ChatRag;
