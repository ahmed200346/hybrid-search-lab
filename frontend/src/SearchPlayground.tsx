import { useState } from "react";
import {
  ApiError,
  search,
  type SearchHit,
  type SearchMode,
  type SearchResponse,
} from "./api/client";

/**
 * Search Playground : même requête envoyée aux 3 modes en
 * parallèle (Promise.allSettled — un mode en échec ne casse pas les autres),
 * rendu côte à côte : rang, chunk, doc/page/article, score, rangs par source
 * (hybrid), extrait du texte. Aucune persistance des requêtes.
 */

const MODES: { id: SearchMode; title: string; subtitle: string }[] = [
  { id: "dense", title: "Dense", subtitle: "bge-m3 → Qdrant (similarité cosinus)" },
  { id: "sparse", title: "Sparse", subtitle: "BM25 lexical (rank_bm25)" },
  { id: "hybrid", title: "Hybride", subtitle: "fusion RRF dense + sparse" },
  {
    id: "hybrid_rerank",
    title: "Hybride + Rerank",
    subtitle: "RRF + cross-encoder bge-reranker-v2-m3",
  },
];

interface ColumnState {
  loading: boolean;
  error: string | null;
  data: SearchResponse | null;
}

const initialColumn = (): ColumnState => ({ loading: false, error: null, data: null });

function SearchPlayground() {
  const [query, setQuery] = useState("");
  const [topK, setTopK] = useState(5);
  const [columns, setColumns] = useState<Record<SearchMode, ColumnState>>({
    dense: initialColumn(),
    sparse: initialColumn(),
    hybrid: initialColumn(),
    hybrid_rerank: initialColumn(),
  });
  const [searched, setSearched] = useState(false);

  async function run(event: React.FormEvent) {
    event.preventDefault();
    const q = query.trim();
    if (!q) return;
    setSearched(true);
    setColumns({
      dense: { loading: true, error: null, data: null },
      sparse: { loading: true, error: null, data: null },
      hybrid: { loading: true, error: null, data: null },
      hybrid_rerank: { loading: true, error: null, data: null },
    });
    const settled = await Promise.allSettled(
      MODES.map((m) => search(q, m.id, topK)),
    );
    setColumns(() => {
      const next = {
        dense: initialColumn(),
        sparse: initialColumn(),
        hybrid: initialColumn(),
        hybrid_rerank: initialColumn(),
      } as Record<SearchMode, ColumnState>;
      settled.forEach((result, i) => {
        const mode = MODES[i].id;
        if (result.status === "fulfilled") {
          next[mode] = { loading: false, error: null, data: result.value };
        } else {
          const reason = result.reason;
          next[mode] = {
            loading: false,
            error: reason instanceof ApiError ? reason.detail : String(reason),
            data: null,
          };
        }
      });
      return next;
    });
  }

  return (
    <section className="playground">
      <form className="playground-form" onSubmit={run}>
        <input
          className="query-input"
          type="text"
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ex. : règles de contrôle interne contre le blanchiment d'argent…"
          aria-label="Requête"
        />
        <select
          className="topk-select"
          value={topK}
          onChange={(e) => setTopK(Number(e.target.value))}
          aria-label="Nombre de résultats"
        >
          {[3, 5, 10].map((k) => (
            <option key={k} value={k}>
              top-{k}
            </option>
          ))}
        </select>
        <button className="search-btn" type="submit" disabled={!query.trim()}>
          Rechercher (4 modes)
        </button>
      </form>

      {!searched && (
        <p className="hint">
          La même requête est envoyée aux quatre modes en parallèle — compare les
          classements Dense (sémantique), Sparse (lexical), Hybride (RRF) et
          Hybride + Rerank (cross-encoder bge-reranker-v2-m3 en deuxième stade).
        </p>
      )}

      <div className="columns">
        {MODES.map((m) => (
          <Column key={m.id} mode={m} state={columns[m.id]} />
        ))}
      </div>
    </section>
  );
}

function Column({
  mode,
  state,
}: {
  mode: { id: SearchMode; title: string; subtitle: string };
  state: ColumnState;
}) {
  return (
    <div className="column">
      <header className="column-header">
        <h3>{mode.title}</h3>
        <small>{mode.subtitle}</small>
      </header>
      {state.loading && <p className="hint">Recherche en cours…</p>}
      {state.error && <p className="col-error">⚠️ {state.error}</p>}
      {!state.loading && !state.error && state.data && (
        <ol className="hits" start={1}>
          {state.data.results.map((hit) => (
            <HitCard
              key={`${hit.chunk_id}-${hit.rank}`}
              hit={hit}
              hybrid={mode.id === "hybrid" || mode.id === "hybrid_rerank"}
              reranked={mode.id === "hybrid_rerank"}
            />
          ))}
          {state.data.results.length === 0 && (
            <li className="hint">Aucun résultat (requête sans terme matché ?)</li>
          )}
        </ol>
      )}
    </div>
  );
}

function HitCard({
  hit,
  hybrid,
  reranked,
}: {
  hit: SearchHit;
  hybrid: boolean;
  reranked: boolean;
}) {
  const source = hit.circulaire_num ? `circ. n°${hit.circulaire_num}` : hit.doc_id;
  const article = hit.article_num ? ` · art. ${hit.article_num}` : "";
  return (
    <li className="hit">
      <div className="hit-head">
        <span className="hit-rank">#{hit.rank}</span>
        <span className="hit-score" title="score du mode">
          {hit.score.toFixed(4)}
        </span>
        {hybrid && hit.ranks && (
          <span className="hit-ranks" title="rang dans chaque classement source">
            {Object.entries(hit.ranks)
              .map(([m, r]) => `${m} ${r}`)
              .join(" · ")}
          </span>
        )}
        {reranked && hit.rerank_score != null && (
          <span className="hit-rerank" title="score cross-encoder du reranker">
            rerank {hit.rerank_score.toFixed(3)}
          </span>
        )}
      </div>
      <div className="hit-meta">
        {source}
        {article} · p.{hit.page} · <code>{hit.chunk_id}</code>
      </div>
      <details>
        <summary>extrait</summary>
        <p className="hit-text">{hit.text}</p>
      </details>
    </li>
  );
}

export default SearchPlayground;