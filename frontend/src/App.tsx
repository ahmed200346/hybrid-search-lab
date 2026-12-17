import { lazy, Suspense, useEffect, useState } from "react";
import "./App.css";
import ChatRag from "./ChatRag";
import SearchPlayground from "./SearchPlayground";

// Recharts (~500 kB) isolé du bundle initial : le dashboard ne se charge
// qu'à l'ouverture de l'onglet (code-splitting via import dynamique).
const BenchmarkDashboard = lazy(() => import("./BenchmarkDashboard"));
import {
  ApiError,
  getHealth,
  getModels,
  type HealthResponse,
  type ModelsResponse,
} from "./api/client";

type Tab = "playground" | "chat" | "benchmark";

const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: "playground", label: "Search Playground", icon: "🔍" },
  { id: "chat", label: "Chat RAG", icon: "💬" },
  { id: "benchmark", label: "Benchmark Dashboard", icon: "📊" },
];

type Theme = "dark" | "light";

function getInitialTheme(): Theme {
  const stored = localStorage.getItem("hsl-theme");
  if (stored === "dark" || stored === "light") return stored;
  return window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
}

// Thème appliqué avant le premier rendu (pas de flash au chargement)
document.documentElement.setAttribute("data-theme", getInitialTheme());

function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [models, setModels] = useState<ModelsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("playground");
  const [theme, setTheme] = useState<Theme>(getInitialTheme);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    localStorage.setItem("hsl-theme", theme);
  }, [theme]);

  useEffect(() => {
    void (async () => {
      try {
        const [h, m] = await Promise.all([getHealth(), getModels()]);
        setHealth(h);
        setModels(m);
      } catch (e) {
        setError(e instanceof ApiError ? e.detail : String(e));
      }
    })();
  }, []);

  const ok = health?.status === "ok";

  return (
    <div className="shell">
      <header className="header">
        <div>
          <h1>🔍 HybridSearch Lab</h1>
          <p className="subtitle">
            Recherche hybride dense + sparse + RAG sur les PDF réglementaires de la BCT —
            lab pédagogique 100 % local (Ollama · Qdrant)
          </p>
        </div>
        <div className="header-right">
          <div className="status">
            <span className={`dot ${error ? "dot-error" : ok ? "dot-ok" : "dot-wait"}`} />
            {error
              ? `API injoignable — ${error}`
              : health
                ? `API OK · Qdrant ${health.qdrant_points ?? "?"} points · modèles : ${models?.models.join(", ") ?? "?"}`
                : "Connexion à l'API…"}
          </div>
          <button
            type="button"
            className="theme-toggle"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={theme === "dark" ? "Activer le thème clair" : "Activer le thème sombre"}
            title={theme === "dark" ? "Thème clair" : "Thème sombre"}
          >
            {theme === "dark" ? "☀️" : "🌙"}
          </button>
        </div>
      </header>

      <nav className="nav">
        {TABS.map((t) => (
          <button
            key={t.id}
            className={tab === t.id ? "nav-btn active" : "nav-btn"}
            onClick={() => setTab(t.id)}
          >
            {t.icon} {t.label}
          </button>
        ))}
      </nav>

      <main className="main">
        {tab === "playground" && <SearchPlayground />}
        {tab === "chat" && <ChatRag />}
        {tab === "benchmark" && (
          <Suspense fallback={<p className="hint">Chargement du dashboard…</p>}>
            <BenchmarkDashboard theme={theme} />
          </Suspense>
        )}
      </main>

      <footer className="footer">
        ⚠️ Outil pédagogique — pas un avis juridique · Sources : circulaires publiques BCT ·
        Modèle local (Ollama) · <code>{`API ${import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000"}`}</code>
      </footer>
    </div>
  );
}

export default App;