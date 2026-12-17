"""PDF parser — HybridSearch Lab.

Extrait le texte page par page (PyMuPDF) des PDF du corpus validé
(`data/raw/metadata.jsonl`, statuts ACCEPTED uniquement) et écrit un
intermédiaire pour le chunker :

    data/processed/pages.jsonl    (une ligne JSON par page)

Chaque ligne contient le texte nettoyé de la page + les métadonnées du
document (doc_id, titre, type, numéro, date, thème) reprises du manifeste
enrichi — aucune métadonnée n'est devinée depuis le PDF ici.

Nettoyage basique (conservateur, tracé dans backend/README.md) :
normalisation Unicode NFC, fins de ligne, césures de mots en fin de ligne
recollées, espaces multiples réduits, lignes vides multiples compactées,
folio de page isolé (numéro seul en première/dernière ligne) retiré.

Usage:
    python backend/ingestion/pdf_parser.py [--check]
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_METADATA = ROOT / "data" / "raw" / "metadata.jsonl"
DEFAULT_RAW_DIR = ROOT / "data" / "raw"
DEFAULT_OUT = ROOT / "data" / "processed" / "pages.jsonl"

ACCEPTED_STATUSES = {"ACCEPTED", "ACCEPTED_WITH_WARNINGS"}


@dataclass(frozen=True)
class PageRecord:
    """Une page extraite : texte nettoyé + métadonnées document."""

    doc_id: str
    page: int  # 1-indexé, aligné sur la pagination du PDF (citations)
    text: str
    chars: int
    title: str
    type: str
    numero: str | None
    circulaire_num: str | None  # alias de numero (payload Qdrant)
    date_publication: str | None
    theme: str
    langue: str
    file: str


def clean_text(text: str) -> str:
    """Nettoyage basique d'une page PyMuPDF. Ne supprime aucun contenu
    rédactionnel : seuls les artefacts de mise en page sont traités."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Césure de fin de ligne : « établis-\nsements » -> « établissements »
    # (lettres uniquement : les numéros type « 2018-\n61 » restent intacts).
    text = re.sub(r"([A-Za-zÀ-ÖØ-öø-ÿ])-\n([A-Za-zÀ-ÖØ-öø-ÿ])", r"\1\2", text)

    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]

    # Folio de page isolé (ligne ne contenant que le numéro de page),
    # uniquement en toute première / toute dernière ligne non vide.
    def _drop_folio(idx: int) -> None:
        if idx < len(lines) and lines[idx].isdigit() and len(lines[idx]) <= 3:
            lines[idx] = ""

    first = next((i for i, line in enumerate(lines) if line), None)
    if first is not None:
        _drop_folio(first)
    last = next((i for i in range(len(lines) - 1, -1, -1) if lines[i]), None)
    if last is not None:
        _drop_folio(last)

    # Compacter les lignes vides multiples (max 1 ligne vide = 1 saut de paragraphe).
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


def parse_pdf(pdf_path: Path) -> list[str]:
    """Retourne les textes nettoyés, une entrée par page (ordre du PDF)."""
    doc = fitz.open(pdf_path)
    try:
        return [clean_text(doc[i].get_text()) for i in range(doc.page_count)]
    finally:
        doc.close()


def load_accepted(metadata_path: Path) -> list[dict]:
    """Charge le manifeste enrichi et ne garde que les documents retenus
    au gate. L'ordre du fichier est conservé."""
    rows: list[dict] = []
    for line in metadata_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        statut = row.get("statut") or row.get("status")
        if statut in ACCEPTED_STATUSES:
            rows.append(row)
    return rows


def build_page_records(row: dict, raw_dir: Path) -> list[PageRecord]:
    pdf_path = raw_dir / row["file"]
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"PDF du corpus introuvable : {row.get('doc_id')} -> {pdf_path}"
        )
    numero = row.get("numero")
    return [
        PageRecord(
            doc_id=row["doc_id"],
            page=i + 1,
            text=text,
            chars=len(text),
            title=row.get("title") or row.get("titre") or "",
            type=row.get("type") or "inconnu",
            numero=numero,
            circulaire_num=numero,
            date_publication=row.get("date_publication"),
            theme=row.get("theme") or "autre",
            langue=row.get("langue") or "fr",
            file=row["file"],
        )
        for i, text in enumerate(parse_pdf(pdf_path))
    ]


def parse_corpus(
    metadata_path: Path = DEFAULT_METADATA,
    raw_dir: Path = DEFAULT_RAW_DIR,
    out_path: Path = DEFAULT_OUT,
) -> list[dict]:
    """Parse tous les documents acceptés du manifeste et écrit pages.jsonl.
    Retourne les enregistrements (dicts) dans l'ordre document/page."""
    records: list[dict] = []
    for row in load_accepted(metadata_path):
        records.extend(asdict(r) for r in build_page_records(row, raw_dir))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records),
        encoding="utf-8",
    )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extraction texte page par page du corpus BCT"
    )
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    records = parse_corpus(args.metadata, args.raw_dir, args.out)
    docs: dict[str, list[dict]] = {}
    for r in records:
        docs.setdefault(r["doc_id"], []).append(r)
    empty = [r for r in records if not r["text"]]
    print(f"Parsed {len(docs)} docs -> {len(records)} pages | out={args.out}")
    if empty:
        print(
            f"WARNING {len(empty)} page(s) vide(s) après nettoyage : "
            + ", ".join(f"{r['doc_id']} p{r['page']}" for r in empty)
        )
    for doc_id, pages in docs.items():
        print(
            f"- {doc_id:15s} {len(pages):2d} pages  {sum(p['chars'] for p in pages):6d} chars"
        )


if __name__ == "__main__":
    main()
