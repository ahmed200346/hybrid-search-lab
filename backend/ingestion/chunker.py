"""Chunker — HybridSearch Lab.

Découpe le texte des pages déjà extraites (`data/processed/pages.jsonl`,
sortie de pdf_parser) en chunks configurables, avec injection
des métadonnées du document. Le schéma Pydantic formel du chunk est
défini dans `chunk_schema.py` : les dicts écrits ici préfigurent ses champs
(alignés sur le payload Qdrant).

Choix de conception (v1, déterministe et hors-ligne) :
- « token » = mot (proxy déterministe) :
  aucun tokenizer externe, aucun appel réseau (Ollama/bge-m3 intervient
  plus tard, à l'embedding — pas au chunkage).
- Fenêtres de mots par page : un chunk ne traverse **jamais** une frontière
  de page (citation page exacte), avec overlap configurable en tokens.
- Queue de page trop courte (< min_chunk_tokens) absorbée par le chunk
  précédent plutôt que de produire un chunk résiduel.
- Pages vides ignorées (ex. bct_2019_09 p6, folio seul dans le PDF source).

Éthique des données (applicable à tout corpus futur) :
chaque page est scannée PII/secrets AVANT chunking (email, téléphone
international, IBAN/RIB, carte bancaire, identifiant type passeport).
Politiques : warn (défaut, corpus BCT audité : findings comptés, aucun
extrait journalisé), block (toute détection = refus, aucune sortie —
à utiliser pour toute donnée non auditée / dépôt utilisateur), redact
(remplacement par [REDACTED] avant chunking). Les logs ne contiennent
jamais le texte des chunks ni les valeurs détectées.

Usage:
    python backend/ingestion/chunker.py [--chunk-tokens 500]
        [--overlap-tokens 75] [--min-tokens 50]
        [--pii-policy warn|block|redact]
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PAGES = ROOT / "data" / "processed" / "pages.jsonl"
DEFAULT_OUT = ROOT / "data" / "processed" / "chunks.jsonl"

TOKEN_RE = re.compile(r"\S+")
ARTICLE_RES = (
    re.compile(r"\bArticle\s+(\d+(?:\s*(?:bis|ter))?)", re.IGNORECASE),
    re.compile(r"\bArt\.\s*(\d+(?:\s*(?:bis|ter))?)", re.IGNORECASE),
)

# --- Scan PII : catégories à risque, valeurs jamais journalisées.
PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"),
    "phone_intl": re.compile(r"(?<!\d)\+\d{1,3}(?:[\s.\-()]?\d){8,13}(?!\d)"),
    "iban_rib": re.compile(
        r"\bTN\d{2}(?:\s?\d{4}){5}\b|\b(?:FR|BE|TN)\d{2}(?:\s?[A-Z0-9]{4}){3,7}\b"
    ),
    "bank_card": re.compile(r"(?<!\d)(?:\d[ \-]?){13,19}(?!\d)"),
    "passport_id": re.compile(r"\b[A-Z]{1,3}\d{7,9}\b"),
}


@dataclass(frozen=True)
class ChunkConfig:
    """Paramètres de découpage (configurables en CLI)."""

    chunk_tokens: int = 500
    overlap_tokens: int = 75
    min_chunk_tokens: int = 50
    pii_policy: str = "warn"  # warn | block | redact
    # "word" = fenêtres de mots (baseline par défaut) ;
    # "sentence" = candidate — fin de chunk recalée sur la fin de phrase
    # la plus proche (±150 caractères) pour ne pas couper en plein milieu.
    boundary_mode: str = "word"
    sentence_snap_window: int = 150

    def __post_init__(self) -> None:
        if self.chunk_tokens <= 0:
            raise ValueError("chunk_tokens doit être > 0")
        if not 0 <= self.overlap_tokens < self.chunk_tokens:
            raise ValueError("overlap_tokens doit vérifier 0 <= overlap < chunk_tokens")
        if self.min_chunk_tokens < 0:
            raise ValueError("min_chunk_tokens doit être >= 0")
        if self.pii_policy not in ("warn", "block", "redact"):
            raise ValueError("pii_policy doit valoir warn, block ou redact")
        if self.boundary_mode not in ("word", "sentence"):
            raise ValueError("boundary_mode doit valoir word ou sentence")
        if self.sentence_snap_window < 0:
            raise ValueError("sentence_snap_window doit être >= 0")


class TokenSpan(NamedTuple):
    start: int
    end: int


@dataclass(frozen=True)
class ChunkRecord:
    """Forme intermédiaire d'un chunk (le schéma Pydantic du chunk le formalise)."""

    chunk_id: str
    doc_id: str
    page: int
    chunk_index: int  # séquentiel global au document
    text: str
    token_count: int  # proxy mots (voir docstring module)
    char_start: int  # offset du début dans le texte de la page
    char_end: int  # offset de fin (exclusif) dans le texte de la page
    article_num: str | None
    title: str
    type: str
    numero: str | None
    circulaire_num: str | None
    date_publication: str | None
    theme: str
    langue: str
    file: str


@dataclass
class ChunkStats:
    pages_in: int = 0
    pages_skipped_empty: int = 0
    chunks_out: int = 0
    pii_findings: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Éthique : scan PII avant chunking (aucune valeur détectée n'est journalisée)
# ---------------------------------------------------------------------------


def find_pii(text: str) -> dict[str, int]:
    """Compte les détections par catégorie. Ne retourne jamais les valeurs."""
    return {
        cat: len(rx.findall(text))
        for cat, rx in PII_PATTERNS.items()
        if rx.search(text)
    }


def redact_pii(text: str) -> str:
    for rx in PII_PATTERNS.values():
        text = rx.sub("[REDACTED]", text)
    return text


def _pii_summary(findings: list[dict[str, Any]]) -> str:
    return ", ".join(
        f"{f['doc_id']} p{f['page']} {f['category']}x{f['count']}" for f in findings
    )


# ---------------------------------------------------------------------------
# Découpage
# ---------------------------------------------------------------------------


def extract_article_num(text: str) -> str | None:
    """Premier numéro d'article mentionné (Article 4, Art. 4 bis...) ou None."""
    best: tuple[int, str] | None = None
    for rx in ARTICLE_RES:
        m = rx.search(text)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), re.sub(r"\s+", " ", m.group(1)).strip())
    return best[1] if best else None


SENTENCE_END_RE = re.compile(r"[.!?…](?=\s)")


def _sentence_ends(text: str) -> list[int]:
    """Positions après ponctuation de fin de phrase (suivie d'un espace)."""
    return [m.end() for m in SENTENCE_END_RE.finditer(text)]


def split_page_text(text: str, config: ChunkConfig) -> list[tuple[str, int, int, int]]:
    """Découpage d'une page -> (texte, char_start, char_end, tokens).

    - `boundary_mode="word"` (baseline gelée) : fenêtres de mots strictes ;
    - `boundary_mode="sentence"` (candidat 6.6) : fin de chunk recalée sur la
      fin de phrase la plus proche (±`sentence_snap_window` caractères) — le
      compte de tokens est alors réévalué sur le texte recadré.
    """
    if config.boundary_mode == "sentence":
        return _split_page_text_sentence(text, config)
    spans = [TokenSpan(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    if not spans:
        return []
    n = len(spans)
    chunks: list[tuple[str, int, int, int]] = []
    start = 0
    while start < n:
        end = min(start + config.chunk_tokens, n)
        # Queue résiduelle trop courte : l'absorber dans ce chunk.
        if 0 < n - end < config.min_chunk_tokens:
            end = n
        char_start, char_end = spans[start].start, spans[end - 1].end
        chunks.append((text[char_start:char_end], char_start, char_end, end - start))
        if end >= n:
            break
        nxt = end - config.overlap_tokens
        start = nxt if nxt > start else start + 1  # progression garantie
    return chunks


def _split_page_text_sentence(
    text: str, config: ChunkConfig
) -> list[tuple[str, int, int, int]]:
    spans = [TokenSpan(m.start(), m.end()) for m in TOKEN_RE.finditer(text)]
    if not spans:
        return []
    n = len(spans)
    ends = _sentence_ends(text)
    chunks: list[tuple[str, int, int, int]] = []
    start = 0
    while start < n:
        end = min(start + config.chunk_tokens, n)
        if 0 < n - end < config.min_chunk_tokens:
            end = n
        char_start, char_end = spans[start].start, spans[end - 1].end
        if end < n and ends:
            # Recalage sur la fin de phrase la plus proche de la coupe nominale.
            best: int | None = None
            best_dist = config.sentence_snap_window + 1
            for bound in ends:
                dist = abs(bound - char_end)
                if dist <= config.sentence_snap_window and dist < best_dist:
                    best_dist = dist
                    best = bound
            if best is not None:
                char_end = best
        chunk_text = text[char_start:char_end]
        chunks.append((chunk_text, char_start, char_end, len(chunk_text.split())))
        if end >= n:
            break
        nxt = end - config.overlap_tokens
        start = nxt if nxt > start else start + 1  # progression garantie
    return chunks


def chunk_page(
    page: dict[str, Any], config: ChunkConfig, start_chunk_index: int
) -> list[ChunkRecord]:
    """Les chunks d'une page (texte déjà scanné/rédigé selon la politique)."""
    text = page.get("text") or ""
    doc_id = page.get("doc_id")
    if not doc_id:
        raise ValueError(f"page sans doc_id : {str(page)[:120]}")
    page_no = int(page.get("page") or 0)
    records: list[ChunkRecord] = []
    for i, (chunk_text, char_start, char_end, token_count) in enumerate(
        split_page_text(text, config)
    ):
        records.append(
            ChunkRecord(
                chunk_id=f"{doc_id}_p{page_no:03d}_c{i:03d}",
                doc_id=doc_id,
                page=page_no,
                chunk_index=start_chunk_index + i,
                text=chunk_text,
                token_count=token_count,
                char_start=char_start,
                char_end=char_end,
                article_num=extract_article_num(chunk_text),
                title=page.get("title") or "",
                type=page.get("type") or "inconnu",
                numero=page.get("numero"),
                circulaire_num=page.get("circulaire_num") or page.get("numero"),
                date_publication=page.get("date_publication"),
                theme=page.get("theme") or "autre",
                langue=page.get("langue") or "fr",
                file=page.get("file") or "",
            )
        )
    return records


def load_pages(pages_path: Path) -> list[dict[str, Any]]:
    pages: list[dict[str, Any]] = []
    for line in pages_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pages.append(json.loads(line))
    return pages


def chunk_corpus(
    pages: list[dict[str, Any]], config: ChunkConfig
) -> tuple[list[dict[str, Any]], ChunkStats]:
    """Scan éthique puis chunkage de toutes les pages.

    Politique block : lève ValueError (comptes uniquement, aucune valeur)
    avant tout chunking si une détection PII existe — aucune sortie produite.
    """
    stats = ChunkStats(pages_in=len(pages))

    # 1) Scan PII sur toutes les pages (avant tout découpage).
    prepared: list[dict[str, Any]] = []
    for page in pages:
        text = page.get("text") or ""
        if not text.strip():
            stats.pages_skipped_empty += 1
            continue
        for category, count in find_pii(text).items():
            stats.pii_findings.append(
                {
                    "doc_id": page.get("doc_id"),
                    "page": page.get("page"),
                    "category": category,
                    "count": count,
                }
            )
        if config.pii_policy == "redact":
            page = {**page, "text": redact_pii(text)}
        prepared.append(page)

    if config.pii_policy == "block" and stats.pii_findings:
        raise ValueError(
            "PII détectée, chunking refusé (politique block) : "
            + _pii_summary(stats.pii_findings)
        )

    # 2) Chunkage page par page (jamais à cheval sur deux pages).
    records: list[dict[str, Any]] = []
    next_index: dict[str, int] = {}
    for page in prepared:
        doc_id = page.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"page sans doc_id valide : {str(page)[:120]}")
        start_idx = next_index.get(doc_id, 0)
        made = chunk_page(page, config, start_idx)
        next_index[doc_id] = start_idx + len(made)
        records.extend(asdict(r) for r in made)

    stats.chunks_out = len(records)
    return records, stats


def write_chunks(records: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )


def select_samples(
    records: list[dict[str, Any]], count: int, seed: int = 42
) -> list[dict[str, Any]]:
    """Échantillons déterministes pour vérification manuelle.

    Même seed => même sélection : la vérification est reproductible.
    """
    if count <= 0 or not records:
        return []
    return random.Random(seed).sample(records, k=min(count, len(records)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Découpage du corpus en chunks")
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--chunk-tokens", type=int, default=500)
    parser.add_argument("--overlap-tokens", type=int, default=75)
    parser.add_argument("--min-tokens", type=int, default=50)
    parser.add_argument(
        "--pii-policy",
        choices=("warn", "block", "redact"),
        default="warn",
        help="warn=défaut corpus BCT audité ; block=recommandé pour toute donnée non auditée",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=0,
        help="afficher N chunks échantillons déterministes (vérification manuelle)",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    config = ChunkConfig(
        chunk_tokens=args.chunk_tokens,
        overlap_tokens=args.overlap_tokens,
        min_chunk_tokens=args.min_tokens,
        pii_policy=args.pii_policy,
    )
    try:
        records, stats = chunk_corpus(load_pages(args.pages), config)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}")
    write_chunks(records, args.out)

    per_doc = Counter(r["doc_id"] for r in records)
    print(f"Chunked {len(per_doc)} docs -> {len(records)} chunks | out={args.out}")
    print(
        f"config: chunk_tokens={config.chunk_tokens} overlap_tokens={config.overlap_tokens} "
        f"min_tokens={config.min_chunk_tokens} pii_policy={config.pii_policy}"
    )
    print(f"pages: {stats.pages_in} in, {stats.pages_skipped_empty} empty skipped")
    for finding in stats.pii_findings:
        print(
            f"PII-{config.pii_policy}: {finding['doc_id']} p{finding['page']} "
            f"{finding['category']}x{finding['count']} (valeur non journalisée)"
        )
    for doc_id in sorted(per_doc):
        print(f"- {doc_id:15s} {per_doc[doc_id]:3d} chunks")

    if args.samples > 0:
        print(
            f"\n--- Échantillons de vérification manuelle (n={args.samples}, seed={args.seed}) ---"
        )
        for r in select_samples(records, args.samples, args.seed):
            print(
                f"\n[{r['chunk_id']}] doc={r['doc_id']} page={r['page']} "
                f"article={r['article_num']} tokens={r['token_count']}"
            )
            print(r["text"])


if __name__ == "__main__":
    main()
