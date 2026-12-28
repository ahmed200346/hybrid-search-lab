"""Génération RAG locale — HybridSearch Lab.

Appel du modèle local `qwen3.5:9b` (fallback `qwen-16k`, contexte 16k) via
Ollama, avec le **prompt système RAG strict imposé par le protocole d'éthique des données** :
réponses uniquement d'après le contexte, phrase de refus explicite,
citations systématiques (circulaire/article + n° de chunk), aucune
interprétation juridique, français.

Garde-fongs — **politique générique « local uniquement »** :
- tout modèle pré-entraîné présent dans l'Ollama **local** est
  sélectionnable (portabilité : llama3, mistral, etc. — pas de dépendance
  à un modèle spécifique) ; la liste dynamique vient de `/api/tags`
  (`list_local_models`), exposée par `GET /models` pour le frontend ;
- les modèles **`:cloud` sont refusés durement** (double sécurité :
  filtrage à l'énumération + rejet nominal dans `validate_model`) ;
- les modèles **non générateurs** (embeddings / reranking — familles
  `bge`, `*rerank*`, `*embed*`) sont **exclus de la liste de génération**
  (`GET /models`) : Ollama les refuse en génération (502) — un `/ask`
  direct avec de tels modèles renvoie un 400 explicite ;
- défaut et fallback recommandés : `qwen3.5:9b` puis `qwen-16k` ;
  la génération n'impose **aucun `num_ctx`** : le contexte par défaut
  d'Ollama s'applique (zone mesurée 4062-4065 tokens sur cette machine) ;
- aucun ré-entraînement, aucun appel réseau externe : Ollama localhost
  uniquement ;
- ce module ne journalise rien (le log d'audit `logs/rag_queries.jsonl`
  est côté endpoint `/ask`, avec rétention 30 jours).

Le contexte est construit depuis les hits de retrieval :
chaque passage est préfixé par une étiquette [S<n>] portant chunk_id,
circulaire/décision, page et article — c'est cette étiquette que le
modèle doit citer.

Usage:
    result = generate_answer(client, "qwen3.5:9b", question, hits)
"""

from __future__ import annotations

import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT / "backend" / "retrieval") not in sys.path:
    sys.path.insert(0, str(_ROOT / "backend" / "retrieval"))

DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen3.5:9b"
FALLBACK_MODEL = "qwen-16k"  # second modèle local (recommandé — contexte 16k)
# Deux conventions réellement observées sur cette machine : « nom:cloud »
# et « nom-XXb-cloud » (ex. gpt-oss:120b-cloud) — les deux sont refusées.
CLOUD_SUFFIXES = (":cloud", "-cloud")
# Modèles NON générateurs réellement observés sur cette machine (embeddings /
# reranking) : présents dans /api/tags mais refusés par Ollama en génération.
# Heuristique par sous-chaîne de nom, même philosophie que CLOUD_SUFFIXES
# (conventions observées, pas de whitelist figée) — Tâche 9.1.
NON_GENERATION_PATTERNS = ("bge", "rerank", "embed")

# Prompt système OBLIGATOIRE — ne pas paraphraser.
SYSTEM_PROMPT = """Tu es un assistant de recherche sur la réglementation bancaire tunisienne (BCT).
RÈGLES STRICTES :
1. Réponds UNIQUEMENT d'après les passages fournis en contexte.
2. Si l'information n'est pas dans le contexte -> réponds : "Je ne trouve pas cette information dans le corpus BCT fourni."
3. CITE systématiquement tes sources : "Selon la circulaire n°2023-07, article 4..." + n° de chunk.
4. Ne fais PAS d'interprétation juridique, ne donne PAS de conseil.
5. Langue : français."""

REFUSAL_PHRASE = "Je ne trouve pas cette information dans le corpus BCT fourni."


@dataclass(frozen=True)
class ContextPassage:
    """Un passage du contexte, étiqueté pour la citation [S<n>]."""

    label: str  # ex. "S1"
    chunk_id: str
    doc_id: str
    circulaire_num: str | None
    page: int
    article_num: str | None
    text: str


@dataclass(frozen=True)
class LLMResult:
    answer: str
    model: str
    refused: bool  # True si la phrase de refus stricte a été renvoyée


def is_cloud(model: str) -> bool:
    """Un modèle est « cloud » si son nom le déclare (suffixe `:cloud` ou `-cloud`)."""
    name = model.strip().lower()
    return any(name.endswith(suffix) for suffix in CLOUD_SUFFIXES)


def is_non_generation(model: str) -> bool:
    """Un modèle est non générateur (embedding / reranking) si son nom porte
    une convention de sa famille (`bge`, `rerank`, `embed`)."""
    name = model.strip().lower()
    return any(p in name for p in NON_GENERATION_PATTERNS)


def generation_models(names: Iterable[str]) -> list[str]:
    """Filtre PUR : sous-ensemble « génération » (:cloud + non-générateurs exclus)."""
    return [n for n in names if n and not is_cloud(n) and not is_non_generation(n)]


def list_all_local_models(
    client: httpx.Client, ollama_url: str = DEFAULT_OLLAMA_URL
) -> list[str]:
    """TOUS les modèles de l'Ollama LOCAL (brut, sans filtrage) — /api/tags."""
    resp = client.get(f"{ollama_url}/api/tags")
    resp.raise_for_status()
    return [str(m.get("name", "")) for m in resp.json().get("models", [])]


def list_local_models(
    client: httpx.Client, ollama_url: str = DEFAULT_OLLAMA_URL
) -> list[str]:
    """Modèles de GÉNÉRATION de l'Ollama LOCAL : `:cloud` et non-générateurs filtrés.

    Source de vérité dynamique (`/api/tags`) : le lab fonctionne avec
    n'importe quel modèle pré-entraîné installé localement — aucun nom
    codé en dur. Les modèles d'embedding / reranking (ex. bge-m3,
    bge-reranker-v2-m3) sont exclus : Ollama les refuse en génération
    (502) — le dropdown Chat ne les propose plus (Tâche 9.1).
    """
    return generation_models(list_all_local_models(client, ollama_url))


def validate_model(
    model: str,
    available: list[str] | None = None,
    raw: list[str] | None = None,
) -> str:
    """Valide un modèle contre la politique locale.

    - suffixe `:cloud` : refusé systématiquement (double sécurité) ;
    - `raw` fourni (TOUS les modèles /api/tags) : un modèle présent mais
      non générateur (embedding/reranking) reçoit une erreur explicite ;
    - `available` fourni (modèles de génération) : le modèle doit y figurer ;
    - sinon : seul le critère cloud s'applique (usage CLI/test).
    """
    if is_cloud(model):
        raise ValueError(
            f"modèle {model!r} refusé : convention cloud ({'/'.join(CLOUD_SUFFIXES)}) "
            "interite (Ollama local uniquement)"
        )
    if raw is not None and model in raw and is_non_generation(model):
        raise ValueError(
            f"modèle {model!r} refusé : modèle d'embedding/reranking — "
            "la génération exige un modèle de génération (voir GET /models)"
        )
    if available is not None and model not in available:
        raise ValueError(
            f"modèle {model!r} absent de l'Ollama local — modèles disponibles : "
            f"{available} (installez-le via `ollama pull` pour l'utiliser)"
        )
    return model


def passage_from_hit(hit: Any) -> ContextPassage:
    """Adapte un HitResult (/search) ou tout objet .chunk_id/.doc_id/.text."""
    return ContextPassage(
        label="",  # posé par build_context (ordre du classement)
        chunk_id=str(hit.chunk_id),
        doc_id=str(hit.doc_id),
        circulaire_num=getattr(hit, "circulaire_num", None),
        page=int(getattr(hit, "page", 0) or 0),
        article_num=getattr(hit, "article_num", None),
        text=str(hit.text),
    )


def build_context(passages: list[ContextPassage]) -> str:
    """Contexte numéroté [S1], [S2], ... avec les métadonnées citables."""
    blocks: list[str] = []
    for i, p in enumerate(passages, start=1):
        source = f"circulaire n°{p.circulaire_num}" if p.circulaire_num else p.doc_id
        article = f", article {p.article_num}" if p.article_num else ""
        blocks.append(
            f"[S{i}] ({source}{article}, page {p.page}, chunk {p.chunk_id})\n{p.text}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question: str, context: str) -> str:
    return (
        f"CONTEXTE (extraits du corpus BCT) :\n\n{context}\n\n"
        f"QUESTION : {question}\n\n"
        "Rappel : cite tes sources avec les étiquettes [S<n>] et les numéros "
        "de circulaire/article indiqués. Si le contexte ne suffit pas, "
        f'réponds exactement : "{REFUSAL_PHRASE}"'
    )


def check_model_available(client: httpx.Client, ollama_url: str, model: str) -> None:
    """Modèle présent localement dans Ollama (sinon erreur explicite)."""
    resp = client.get(f"{ollama_url}/api/tags")
    resp.raise_for_status()
    names = [m.get("name", "") for m in resp.json().get("models", [])]
    if not any(n == model or n.startswith(f"{model}:") for n in names):
        raise RuntimeError(
            f"modèle {model} absent d'Ollama local — lance `ollama pull {model}`"
        )


def generate_answer(
    client: httpx.Client,
    question: str,
    passages: list[ContextPassage],
    model: str = DEFAULT_MODEL,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.1,
    max_tokens: int = 700,
    timeout: float = 300.0,
) -> LLMResult:
    """Génère la réponse RAG (Ollama /api/chat, modèle local — :cloud refusé)."""
    validate_model(model)
    if not question or not question.strip():
        raise ValueError("question vide")
    if not passages:
        # Pas de contexte : pas d'appel modèle, refus strict immédiat.
        return LLMResult(answer=REFUSAL_PHRASE, model=model, refused=True)

    context = build_context(passages)
    body: dict[str, Any] = {
        "model": model,
        "stream": False,
        "think": False,  # qwen3.x : pas de bloc de raisonnement dans la réponse
        # Pas de num_ctx explicite : contexte par défaut d'Ollama (~4096 ;
        # zone mesurée 4062-4065 sur cette machine) — choix assumé (9.1).
        "options": {"temperature": temperature, "num_predict": max_tokens},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, context)},
        ],
    }
    resp = client.post(f"{ollama_url}/api/chat", json=body, timeout=timeout)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"génération Ollama refusée (HTTP {resp.status_code}) : {resp.text[:200]}"
        )
    payload = resp.json()
    answer = str(payload.get("message", {}).get("content", "")).strip()
    if not answer:
        raise RuntimeError("réponse Ollama vide")
    return LLMResult(answer=answer, model=model, refused=REFUSAL_PHRASE in answer)
