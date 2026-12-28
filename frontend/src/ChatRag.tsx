import { useEffect, useRef, useState } from "react";
import {
  ApiError,
  ask,
  createConversation,
  deleteConversation,
  evaluateAnswer,
  evaluateRetrieval,
  getConversationMessages,
  getConversations,
  getModels,
  questionMetrics,
  saveMessageMetrics,
  updateConversationTitle,
  type AskSource,
  type ConversationListItem,
  type EvaluateAnswerResponse,
  type EvaluateRetrievalResponse,
  type QuestionMetricsResponse,
  type RetrievalVerdict,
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
 *   qwen3.5:9b — /evaluate-answer (~2-5 min, NaN gérés honnêtement).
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
  /** Métriques de retrieval jugées LLM + embeddings (/evaluate-retrieval). */
  retrieval_judged: EvaluateRetrievalResponse | null;
  retrieval_judged_loading: boolean;
  retrieval_judged_error: string;
}

interface ChatMessage {
  id: number;
  /** Id DB réel (si connu) — cible de la persistance des métriques. */
  dbId?: number;
  role: "user" | "assistant" | "error";
  text: string;
  meta?: AnswerMeta;
}

const MODES: { id: SearchMode; label: string }[] = [
  { id: "hybrid", label: "Hybride (RRF)" },
  { id: "hybrid_rerank", label: "Hybride + Rerank" },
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

/** Horodatage ISO (UTC) → affichage en heure LOCALE : le slice brut affichait
 *  l'UTC tel quel, soit 1 h « en retard » sur l'horloge système (Tunisie UTC+1). */
function formatWhen(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso.slice(0, 16).replace("T", " ");
  return d.toLocaleString("fr-FR", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  });
}

/** Ranks des sources effectivement citées dans le texte de la réponse :
 *  marqueur [S<n>] OU mention explicite du chunk_id. Le modèle cite parfois
 *  « (chunk bct_…) » au lieu du marqueur [S<n>] (constat terrain Q024 :
 *  chip 0/5 à tort) — c'est une citation pour l'utilisateur, on la compte. */
function citedRanksOf(answer: string, sources: AskSource[]): Set<number> {
  const cited = new Set<number>();
  const re = /\[S(\d+)\]/g;
  let match: RegExpExecArray | null;
  while ((match = re.exec(answer)) !== null) cited.add(Number(match[1]));
  for (const s of sources) {
    if (s.chunk_id && answer.includes(s.chunk_id)) cited.add(s.rank);
  }
  return cited;
}

/** Nombre de sources récupérées effectivement citées dans la réponse. */
function countCited(answer: string, sources: AskSource[]): number {
  const cited = citedRanksOf(answer, sources);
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

  // Historique des conversations
  const [conversations, setConversations] = useState<ConversationListItem[]>([]);
  const [activeConversationId, setActiveConversationId] = useState<number | null>(null);

  useEffect(() => {
    void (async () => {
      try {
        const m = await getModels();
        setModels(m.models);
        setDefaultModel(m.default);
        setModel(m.default ?? m.models[0] ?? "");
        // Charger la liste des conversations existantes
        const convs = await getConversations();
        setConversations(convs);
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
      prev.map((m) => (m.id === id && m.meta ? { ...m, meta: { ...m.meta, ...patch } } : m))
    );
  }

  /** Métriques de retrieval réelles si la question correspond au jeu (instantané).
   *  Si convId + dbId connus : persistées en base (rechargement sans relance). */
  function loadQuestionMetrics(
    msgId: number,
    question: string,
    searchMode: SearchMode,
    convId: number | null,
    dbId: number | null,
  ) {
    patchMeta(msgId, { q_metrics_loading: true });
    void (async () => {
      try {
        const qm = await questionMetrics(question, searchMode);
        patchMeta(msgId, { q_metrics: qm, q_metrics_loading: false });
        if (convId !== null && dbId !== null) {
          try {
            await saveMessageMetrics(convId, dbId, { q_metrics: qm });
          } catch (err) {
            console.error("Persistance q_metrics échouée:", err);
          }
        }
      } catch (e) {
        patchMeta(msgId, {
          q_metrics_loading: false,
          q_metrics_error: e instanceof ApiError ? e.detail : String(e),
        });
      }
    })();
  }

  /** Recharge la liste des conversations (ex. après création implicite
   *  côté backend via /ask sans id frontend). */
  async function refreshConversations() {
    try {
      setConversations(await getConversations());
    } catch (e) {
      console.error("Erreur rechargement conversations:", e);
    }
  }

  /** Supprime une conversation (avec confirmation). Mise à jour immédiate
   *  de la sidebar + du chat si c'était la conversation active — aucun
   *  rechargement de page nécessaire. */
  async function handleDeleteConversation(id: number) {
    if (!window.confirm("Supprimer cette conversation ?")) return;
    try {
      await deleteConversation(id);
      setConversations((prev) => prev.filter((c) => c.id !== id));
      if (activeConversationId === id) {
        setActiveConversationId(null);
        setMessages([]);
        setInput("");
      }
    } catch (e) {
      console.error("Erreur suppression conversation:", e);
      window.alert(
        `Impossible de supprimer la conversation : ${e instanceof ApiError ? e.detail : String(e)}`,
      );
    }
  }

  /** Renomme une conversation (prompt simple). */
  async function handleRenameConversation(id: number, currentTitle: string) {
    const newTitle = window.prompt("Nouveau titre :", currentTitle);
    if (!newTitle || newTitle.trim() === "" || newTitle === currentTitle) return;
    try {
      await updateConversationTitle(id, newTitle.trim());
      setConversations((prev) =>
        prev.map((c) => (c.id === id ? { ...c, title: newTitle.trim() } : c)),
      );
    } catch (e) {
      console.error("Erreur renommage conversation:", e);
    }
  }

  /** RAGAS à la demande sur UNE réponse — sérialisé (juge local unique). */
  async function evaluateRagas(msg: ChatMessage) {
    // Garde : question absente (assistant orphelin non apparié) → pas
    // d'appel (le backend rejette une question vide : 422 certain).
    if (!msg.meta || ragasBusy || !msg.meta.question) return;
    setRagasBusy(true);
    patchMeta(msg.id, { ragas_loading: true, ragas: null });
    try {
      const res = await evaluateAnswer(
        msg.meta.question,
        msg.text,
        msg.meta.sources.map((s) => s.chunk_id),
      );
      patchMeta(msg.id, { ragas: res, ragas_loading: false });
      // Persistées en base : le rechargement de la page ne relance plus
      // l'évaluation (juge 2-6 min sur réponses complexes).
      if (msg.dbId !== undefined && activeConversationId !== null) {
        try {
          await saveMessageMetrics(activeConversationId, msg.dbId, { ragas: res });
        } catch (err) {
          console.error("Persistance RAGAS échouée:", err);
        }
      }
    } catch (e) {
      const errRagas = {
        faithfulness: null,
        answer_relevancy: null,
        n_contexts: 0,
        duration_s: 0,
        error: e instanceof ApiError ? e.detail : String(e),
      };
      patchMeta(msg.id, { ragas_loading: false, ragas: errRagas });
      if (msg.dbId !== undefined && activeConversationId !== null) {
        try {
          await saveMessageMetrics(activeConversationId, msg.dbId, { ragas: errRagas });
        } catch (err) {
          console.error("Persistance RAGAS (erreur) échouée:", err);
        }
      }
    } finally {
      setRagasBusy(false);
    }
  }

  /** Métriques de retrieval à la demande — juge LLM (qwen3.5:9b, même juge
   *  que RAGAS) + embeddings bge-m3 : verdicts par chunk 0/1/2 + métriques
   *  normalisées [0,1]. Sérialisé avec RAGAS (ragasBusy — juge GPU unique).
   *  Persisté en base (metrics.retrieval_judged) — restauré au rechargement,
   *  sans relance. */
  async function evaluateRetrievalFor(msg: ChatMessage) {
    // Garde : question absente (assistant orphelin non apparié) → pas d'appel.
    if (!msg.meta || ragasBusy || !msg.meta.question) return;
    setRagasBusy(true);
    patchMeta(msg.id, { retrieval_judged_loading: true, retrieval_judged: null });
    try {
      const res = await evaluateRetrieval(
        msg.meta.question,
        msg.meta.sources.map((s) => s.chunk_id),
      );
      patchMeta(msg.id, { retrieval_judged: res, retrieval_judged_loading: false });
      if (msg.dbId !== undefined && activeConversationId !== null) {
        try {
          await saveMessageMetrics(activeConversationId, msg.dbId, {
            retrieval_judged: res,
          });
        } catch (err) {
          console.error("Persistance retrieval_judged échouée:", err);
        }
      }
    } catch (e) {
      patchMeta(msg.id, {
        retrieval_judged_loading: false,
        retrieval_judged_error: e instanceof ApiError ? e.detail : String(e),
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

    // Créer une nouvelle conversation si nécessaire. Unicité garantie par
    // l'id (AUTOINCREMENT), JAMAIS par le titre : la même question posée
    // deux fois fait deux conversations distinctes (titre + date dans la
    // sidebar) — aucune n'écrase l'autre.
    let currentConvId = activeConversationId;
    const createdNow = currentConvId === null;
    if (!currentConvId) {
      try {
        const created = await createConversation(question.slice(0, 50));
        currentConvId = created.id;
        setActiveConversationId(created.id);
        setConversations((prev) => [created, ...prev.filter((c) => c.id !== created.id)]);
      } catch (e) {
        console.error("Erreur création conversation:", e);
      }
    }

    setMessages((prev) => [...prev, { id: nextId++, role: "user", text: question }]);

    try {
      // top_k=5 : aligné sur le protocole gelé (Recall@5 / NDCG@5, k=5 figé)
      // et suffisant pour les questions cross-document (plus de 3 sources
      // citables — le chip de couverture affiche alors X/5).
      const answer = await ask(question, {
        mode,
        top_k: 5,
        model: model || undefined,
        conversation_id: currentConvId ?? undefined,
      });
      // Persistance assurée par le backend : /ask enregistre user + assistant
      // dans la conversation (id transmis, ou création implicite + id retourné)
      // — plus de double écriture frontend (doublons même titre = confusion
      // « conversation écrasée »).
      if (currentConvId === null && answer.conversation_id !== null) {
        setActiveConversationId(answer.conversation_id);
        void refreshConversations();
      }
      // Id DB réel retourné par /ask — cible de la persistance des métriques
      // (question-metrics puis RAGAS) ; nextId++ en repli si absent.
      const assistantId = answer.message_id ?? nextId++;
      setMessages((prev) => [
        ...prev,
        {
          id: assistantId,
          dbId: answer.message_id ?? undefined,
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
            retrieval_judged: null,
            retrieval_judged_loading: false,
            retrieval_judged_error: "",
          },
        },
      ]);
      loadQuestionMetrics(
        assistantId,
        question,
        mode,
        answer.conversation_id,
        answer.message_id,
      );
    } catch (e) {
      // Échec /ask : si la conversation venait d'être créée pour cette
      // question, la supprimer (sinon une conversation vide resterait).
      if (createdNow && currentConvId !== null) {
        try {
          await deleteConversation(currentConvId);
        } catch (delErr) {
          console.error("Erreur nettoyage conversation vide:", delErr);
        }
        setConversations((prev) => prev.filter((c) => c.id !== currentConvId));
        setActiveConversationId(null);
      }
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
      <aside className="chat-sidebar">
        <div className="sidebar-header">
          <button
            className="btn-new-chat"
            onClick={() => {
              setActiveConversationId(null);
              setMessages([]);
              setInput("");
            }}
          >
            ✏️ Nouvelle conversation
          </button>
        </div>
        <ul className="conv-list">
          {conversations.map((c) => (
            <li
              key={c.id}
              className={`conv-item ${activeConversationId === c.id ? "active" : ""}`}
              onClick={() => {
                setActiveConversationId(c.id);
                setMessages([]);
                setInput("");
                // Recharger les messages de cette conversation
                void (async () => {
                  try {
                    const msgs = await getConversationMessages(c.id);
                    // Associer chaque assistant au message user PRÉCÉDENT : la
                    // question n'est pas stockée dans la ligne assistant — sinon
                    // meta.question = "" → 422 du bouton « Évaluer la réponse »
                    // sur les conversations rechargées de l'historique.
                    let lastUserText = "";
                    setMessages(
                      msgs.map((m) => {
                        if (m.role === "user") lastUserText = m.text;
                        return {
                          id: m.id,
                          dbId: m.id,
                          role: m.role as "user" | "assistant" | "error",
                          text: m.text,
                          meta:
                            m.role === "assistant"
                              ? {
                                  question: lastUserText,
                                  model: m.model || "",
                                  refused: false,
                                  retrieval_ms: m.retrieval_ms || 0,
                                  generation_ms: m.generation_ms || 0,
                                  latency_ms: m.latency_ms || 0,
                                  sources: m.sources || [],
                                  // Recalculé depuis le texte stocké (sinon 0 statique)
                                  cited_count: countCited(m.text, m.sources || []),
                                  // Métriques persistées en base (colonne
                                  // `metrics`) — restaurées telles quelles :
                                  // aucune relance RAGAS / question-metrics.
                                  q_metrics: m.metrics?.q_metrics ?? null,
                                  q_metrics_loading: false,
                                  q_metrics_error: "",
                                  // Contrainte : les évaluations échouées
                                  // persistées (faithfulness / precision
                                  // nulles — données legacy) ne sont PAS
                                  // restaurées — chip masqué, bouton
                                  // réactivé (défense en profondeur).
                                  ragas:
                                    m.metrics?.ragas &&
                                    m.metrics.ragas.faithfulness !== null
                                      ? m.metrics.ragas
                                      : null,
                                  ragas_loading: false,
                                  retrieval_judged:
                                    m.metrics?.retrieval_judged &&
                                    m.metrics.retrieval_judged.precision_at_k !==
                                      null
                                      ? m.metrics.retrieval_judged
                                      : null,
                                  retrieval_judged_loading: false,
                                  retrieval_judged_error: "",
                                }
                              : undefined,
                        };
                      })
                    );
                  } catch (e) {
                    console.error("Erreur chargement conversation:", e);
                  }
                })();
              }}
            >
              <div className="conv-title">{c.title}</div>
              <div className="conv-date">{formatWhen(c.updated_at)}</div>
              <div className="conv-actions">
                <button
                  type="button"
                  className="conv-action-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleRenameConversation(c.id, c.title);
                  }}
                  title="Renommer"
                >
                  ✏️
                </button>
                <button
                  type="button"
                  className="conv-action-btn"
                  onClick={(e) => {
                    e.stopPropagation();
                    void handleDeleteConversation(c.id);
                  }}
                  title="Supprimer"
                >
                  🗑️
                </button>
              </div>
            </li>
          ))}
        </ul>
      </aside>

      <main className="chat-main">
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
              onEvaluateRetrieval={(msg) => void evaluateRetrievalFor(msg)}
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
      </main>
    </section>
  );
}

function ChatBubble({
  message,
  ragasBusy,
  onEvaluate,
  onEvaluateRetrieval,
}: {
  message: ChatMessage;
  ragasBusy: boolean;
  onEvaluate: (msg: ChatMessage) => void;
  onEvaluateRetrieval: (msg: ChatMessage) => void;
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
  const cited = citedRanksOf(message.text, meta?.sources ?? []);
  // Verdicts par source des métriques « retrieval jugé » (si évalué)
  const judgedByRank = new Map<number, RetrievalVerdict>(
    (meta?.retrieval_judged?.verdicts ?? []).map((v) => [v.rank, v] as const),
  );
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
              <strong>Sources récupérées (contexte de la réponse) :</strong>
              <ul>
                {meta.sources.map((s) => {
                  const v = judgedByRank.get(s.rank);
                  return (
                    <li key={`${s.rank}-${s.chunk_id}`}>
                      [S{s.rank}]{" "}
                      {s.circulaire_num ? `circulaire n°${s.circulaire_num}` : s.doc_id}
                      {s.article_num ? `, article ${s.article_num}` : ""}, page {s.page} ·{" "}
                      <code>{s.chunk_id}</code> · score {s.score.toFixed(4)}
                      {cited.has(s.rank) ? " · ✅ citée dans la réponse" : ""}
                      {v
                        ? ` · ⚖️ ${v.relevance}/2 · sim ${
                            v.similarity !== null ? v.similarity.toFixed(2) : "—"
                          }`
                        : ""}
                    </li>
                  );
                })}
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
                {fmt(meta.q_metrics.ndcg_at_5)} · Precision@5{" "}
                {fmt(meta.q_metrics.precision_at_5)} · MRR@5{" "}
                {fmt(meta.q_metrics.mrr_at_5)} · Hit Rate@5{" "}
                {fmt(meta.q_metrics.hit_rate_at_5)} · k={meta.q_metrics.k} · {meta.q_metrics.mode}
              </span>
            )}
            {meta.q_metrics && !meta.q_metrics.matched && !meta.q_metrics_loading && (
              <span className="ans-chip">
                📊 question hors jeu gelé — pas de vérité terrain (R@5 / NDCG / Precision@5 / MRR@5 / Hit Rate@5 non calculables)
              </span>
            )}
            {meta.q_metrics_error && (
              <span className="col-error">⚠️ {meta.q_metrics_error}</span>
            )}
            {!meta.refused && meta.sources.length > 0 && (
              <span
                className="ans-chip"
                title="Sources citées dans le texte de la réponse — marqueur [S<n>] OU identifiant de chunk (et non le nombre de contextes récupérés)"
              >
                🔗 {meta.cited_count}/{meta.sources.length} source
                {meta.sources.length > 1 ? "s" : ""} citée{meta.sources.length > 1 ? "s" : ""} dans la réponse
              </span>
            )}
            {meta.ragas_loading && (
              <span className="hint">
                🧮 Évaluation RAGAS en cours (juge local qwen3.5:9b, ~2-5 min)…
              </span>
            )}
            {meta.ragas && !meta.ragas_loading && (
              <span
                className={
                  meta.ragas.error && meta.ragas.faithfulness === null
                    ? "ans-chip ans-chip-warn"
                    : "ans-chip ans-chip-metric"
                }
              >
                {/* Échec = faithfulness NULLE (erreur réelle). Un score
                    présent avec note (« faithfulness NaN — retry » =
                    récupéré au retry) affiche le score + la note en ⚠️ —
                    sinon un succès avec note honnête était rendu « échoué ». */}
                {meta.ragas.error && meta.ragas.faithfulness === null ? (
                  <>
                    🧮 Évaluation RAGAS échouée : {meta.ragas.error}
                  </>
                ) : (
                  <>
                    🧮 Faithfulness {fmt(meta.ragas.faithfulness)} · Answer-relevancy{" "}
                    {fmt(meta.ragas.answer_relevancy)} · {meta.ragas.n_contexts} contexte
                    {meta.ragas.n_contexts > 1 ? "s" : ""} ·{" "}
                    {Math.round(meta.ragas.duration_s)} s
                    {meta.ragas.error ? ` · ⚠️ ${meta.ragas.error}` : ""}
                  </>
                )}
              </span>
            )}
            {meta.retrieval_judged_loading && (
              <span className="hint">
                📊 Jugement du retrieval en cours (juge LLM qwen + embeddings bge-m3,
                ~1-2 min)…
              </span>
            )}
            {meta.retrieval_judged && !meta.retrieval_judged_loading && (
              <span
                className={
                  meta.retrieval_judged.error &&
                  meta.retrieval_judged.precision_at_k === null
                    ? "ans-chip ans-chip-warn"
                    : "ans-chip ans-chip-metric"
                }
                title="Métriques de retrieval jugées par le LLM (qwen3.5:9b) + embeddings (bge-m3) — normalisées [0,1]. Recall@k non calculé (exige la vérité terrain complète — omission consignée, jamais imputée). Persisté : restauré au rechargement."
              >
                {meta.retrieval_judged.error &&
                meta.retrieval_judged.precision_at_k === null ? (
                  <>📊 Jugement retrieval échoué : {meta.retrieval_judged.error}</>
                ) : (
                  <>
                    📊 Retrieval jugé ({meta.retrieval_judged.judge_model} +{" "}
                    {meta.retrieval_judged.embeddings_model}) · Precision@
                    {meta.retrieval_judged.n_chunks}{" "}
                    {fmt(meta.retrieval_judged.precision_at_k)} · MRR{" "}
                    {fmt(meta.retrieval_judged.mrr_at_k)} · Hit{" "}
                    {fmt(meta.retrieval_judged.hit_rate_at_k)} · NDCG{" "}
                    {fmt(meta.retrieval_judged.ndcg_at_k)} · sim. moy{" "}
                    {fmt(meta.retrieval_judged.similarity_mean)} ·{" "}
                    {Math.round(meta.retrieval_judged.duration_s)} s · recall N/C (GT
                    requise)
                    {meta.retrieval_judged.error ? ` · ${meta.retrieval_judged.error}` : ""}
                  </>
                )}
              </span>
            )}
            {meta.retrieval_judged_error && (
              <span className="col-error">⚠️ {meta.retrieval_judged_error}</span>
            )}
            {!meta.refused && !meta.ragas && !meta.ragas_loading && (
              <button
                type="button"
                className="eval-btn"
                disabled={ragasBusy}
                onClick={() => onEvaluate(message)}
                title="Évalue cette réponse avec le juge RAGAS local (qwen3.5:9b) — ~2-5 min"
              >
                🧮 Évaluer la réponse (RAGAS ~2-5 min)
              </button>
            )}
            {!meta.refused &&
              meta.sources.length > 0 &&
              !meta.retrieval_judged &&
              !meta.retrieval_judged_loading && (
                <button
                  type="button"
                  className="eval-btn"
                  disabled={ragasBusy}
                  onClick={() => onEvaluateRetrieval(message)}
                  title="Juge la pertinence de chaque source (juge LLM qwen3.5:9b) + similarité embeddings (bge-m3) — métriques normalisées [0,1], ~1-2 min. Recall non calculé (vérité terrain complète requise). Persisté : pas de relance au rechargement."
                >
                  📊 Juger le retrieval (LLM + embeddings ~1-2 min)
                </button>
              )}
          </div>
        </>
      )}
    </div>
  );
}

export default ChatRag;