import { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  ApiError,
  evaluate,
  type DatasetName,
  type EvaluateResponse,
} from "./api/client";

/**
 * Benchmark Dashboard : Recall@5 / NDCG@5 par mode et catégorie
 * (Recharts), alimentés par un run RÉEL de /evaluate (jeu gelé `eval/v1.2`
 * ou jeu de validation indépendant) — pas de données figées dans le bundle.
 * Les IC 95 % et le Wilcoxon vivent dans eval/statistical_tests.json
 * (artefacts), pointés en note — /evaluate ne les renvoie pas.
 */

const MODES = ["dense", "sparse", "hybrid", "hybrid_rerank"] as const;
const CATEGORIES = [
  { key: "semantic", label: "Sémantique", color: "#4c8eda" },
  { key: "keyword", label: "Mots-clés", color: "#d29922" },
  { key: "ALL", label: "Global", color: "#8957e5" },
] as const;

interface ModeRow {
  mode: string;
  semantic: number;
  keyword: number;
  all: number;
}

function rowsFromSummary(
  summary: Record<string, { "recall@5": number; "ndcg@5": number }>,
  metric: "recall@5" | "ndcg@5",
): ModeRow[] {
  return MODES.map((mode) => ({
    mode,
    semantic: summary[`${mode}|semantic`]?.[metric] ?? 0,
    keyword: summary[`${mode}|keyword`]?.[metric] ?? 0,
    all: summary[`${mode}|ALL`]?.[metric] ?? 0,
  }));
}

function BenchmarkDashboard({ theme }: { theme: "dark" | "light" }) {
  const [dataset, setDataset] = useState<DatasetName>("frozen");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<EvaluateResponse | null>(null);
  const [ranDataset, setRanDataset] = useState<DatasetName | null>(null);

  async function run() {
    setRunning(true);
    setError(null);
    try {
      const res = await evaluate(dataset);
      setResult(res);
      setRanDataset(dataset);
    } catch (e) {
      setError(e instanceof ApiError ? e.detail : String(e));
    } finally {
      setRunning(false);
    }
  }

  return (
    <section className="bench">
      <div className="bench-controls">
        <select
          value={dataset}
          onChange={(e) => setDataset(e.target.value as DatasetName)}
          aria-label="Jeu de test"
          disabled={running}
        >
          <option value="frozen">Jeu gelé eval/v1.2 (36 questions)</option>
          <option value="validation_b">Validation indépendante (17 questions)</option>
        </select>
        <button className="search-btn" onClick={() => void run()} disabled={running}>
          {running ? "Évaluation en cours…" : "Lancer l'évaluation"}
        </button>
        {running && (
          <span className="hint">
            Run réel de /evaluate — ≈ 100 s (jeu gelé, 144 recherches, 4 modes
            dont hybrid_rerank) ou ≈ 45 s (validation, 68 recherches)…
          </span>
        )}
        {error && <span className="col-error">⚠️ {error}</span>}
        {result && !running && (
          <span className="hint">
            Dernier run : {ranDataset === "frozen" ? "jeu gelé" : "validation"} ·{" "}
            {result.n_questions} questions · k={result.k} · {result.duration_s.toFixed(0)} s
          </span>
        )}
      </div>

      {!result && !running && !error && (
        <p className="hint">
          Lancez une évaluation pour voir Recall@5 / NDCG@5 par mode et catégorie —
          chiffres réels du jeu de test (métriques figées par le protocole d'évaluation).
        </p>
      )}

      {result && (
        <>
          <div className="bench-charts">
            <MetricChart
              title="Recall@5 par mode et catégorie"
              rows={rowsFromSummary(result.summary, "recall@5")}
              theme={theme}
            />
            <MetricChart
              title="NDCG@5 par mode et catégorie"
              rows={rowsFromSummary(result.summary, "ndcg@5")}
              theme={theme}
            />
          </div>

          <table className="bench-table">
            <thead>
              <tr>
                <th>Mode</th>
                <th>Catégorie</th>
                <th>n</th>
                <th>Recall@5</th>
                <th>NDCG@5</th>
              </tr>
            </thead>
            <tbody>
              {MODES.flatMap((mode) =>
                CATEGORIES.map((c) => {
                  const cell = result.summary[`${mode}|${c.key}`];
                  return cell ? (
                    <tr key={`${mode}-${c.key}`}>
                      <td>{mode}</td>
                      <td>{c.label}</td>
                      <td>{cell.n}</td>
                      <td>{cell["recall@5"].toFixed(4)}</td>
                      <td>{cell["ndcg@5"].toFixed(4)}</td>
                    </tr>
                  ) : null;
                }),
              )}
            </tbody>
          </table>

          <p className="hint bench-note">
            IC 95 % (bootstrap) et test de Wilcoxon hybrid vs best single : artifacts
            <code> eval/statistical_tests.json</code> + <code>eval/summary_table.md</code>{" "}
            . Lecture honnête : l'hybride est le meilleur estimateur global sur
            les deux jeux, mais son avantage n'est pas significatif sur le jeu gelé
            (n=36) — voir <code>eval/README.md</code>.
          </p>
        </>
      )}
    </section>
  );
}

function MetricChart({
  title,
  rows,
  theme,
}: {
  title: string;
  rows: ModeRow[];
  theme: "dark" | "light";
}) {
  return (
    <div className="bench-chart">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={280}>
        <BarChart data={rows} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
          <CartesianGrid strokeDasharray="3 3" stroke={theme === "dark" ? "#30363d" : "#d0d7de"} />
          <XAxis dataKey="mode" stroke={theme === "dark" ? "#8b949e" : "#59636e"} />
          <YAxis domain={[0, 1]} stroke={theme === "dark" ? "#8b949e" : "#59636e"} />
          <Tooltip
            contentStyle={{
              background: "#1b1f27",
              border: "1px solid #2c3340",
              borderRadius: 8,
              color: "#e8e8e8",
            }}
          />
          <Legend />
          {CATEGORIES.map((c) => (
            <Bar
              key={c.key}
              dataKey={c.key === "ALL" ? "all" : c.key}
              name={c.label}
              fill={c.color}
              radius={[4, 4, 0, 0]}
            />
          ))}
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

export default BenchmarkDashboard;