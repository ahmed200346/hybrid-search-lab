"""Tests unitaires du chunker — cas prescrits par ,
adaptés à l'API réelle de backend/ingestion/chunker.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import chunker  # noqa: E402
from chunker import (
    ChunkConfig,
    chunk_corpus,
    chunk_page,
    extract_article_num,
)  # noqa: E402


def test_chunk_size_respected():
    text = "mot " * 1000  # ~1000 tokens (proxy mots)
    config = ChunkConfig(chunk_tokens=500, overlap_tokens=50, min_chunk_tokens=50)
    chunks = chunker.split_page_text(text, config)
    assert len(chunks) >= 2
    # Fenêtre 500 + queue résiduelle < 50 absorbée => jamais > 549.
    assert all(token_count <= 549 for _, _, _, token_count in chunks)
    assert all(
        len(chunk_text.split()) == token_count
        for chunk_text, _, _, token_count in chunks
    )


def test_overlap_preserves_context():
    words = [f"w{i}" for i in range(200)]
    config = ChunkConfig(chunk_tokens=100, overlap_tokens=25, min_chunk_tokens=0)
    chunks = chunker.split_page_text(" ".join(words), config)
    first_words = chunks[0][0].split()
    second_words = chunks[1][0].split()
    assert first_words[-25:] == second_words[:25]


def test_metadata_injected():
    page = {
        "doc_id": "bct_2023_07",
        "page": 3,
        "text": "Article 4 : le seuil de liquidité est fixé à 100 pour cent.",
        "title": "Circulaire de lutte contre la fraude",
        "type": "circulaire",
        "numero": "2023-07",
        "circulaire_num": "2023-07",
        "date_publication": "2023-06-15",
        "theme": "conformite_labft",
        "langue": "fr",
        "file": "Cir_2023_07_fr.pdf",
    }
    records = chunk_page(page, ChunkConfig(), start_chunk_index=5)
    assert records
    assert all(r.doc_id == "bct_2023_07" for r in records)
    assert all(r.page == 3 for r in records)
    assert all(r.numero == "2023-07" and r.circulaire_num == "2023-07" for r in records)
    assert all(
        r.theme == "conformite_labft" and r.date_publication == "2023-06-15"
        for r in records
    )
    assert records[0].chunk_index == 5
    assert records[0].chunk_id == "bct_2023_07_p003_c000"
    assert records[0].article_num == "4"


def test_empty_page_skipped():
    pages = [
        {"doc_id": "doc_a", "page": 1, "text": "   "},
        {
            "doc_id": "doc_a",
            "page": 2,
            "text": "contenu suffisant pour produire un chunk de test",
        },
    ]
    records, stats = chunk_corpus(pages, ChunkConfig())
    assert stats.pages_in == 2
    assert stats.pages_skipped_empty == 1
    assert len(records) == 1
    assert records[0]["page"] == 2
    assert records[0]["chunk_index"] == 0


def test_pii_warn_block_redact():
    page = {
        "doc_id": "doc_pii",
        "page": 1,
        "text": "RIB fictif TN59 1000 0000 0000 0000 0000 et contact test@example.tn",
    }
    # warn : findings comptés (aucune valeur), chunks produits.
    records, stats = chunk_corpus([page], ChunkConfig(pii_policy="warn"))
    assert records
    categories = {f["category"] for f in stats.pii_findings}
    assert {"iban_rib", "email"} <= categories
    assert all(
        set(f) == {"doc_id", "page", "category", "count"} for f in stats.pii_findings
    )

    # block : refus, aucune sortie.
    with pytest.raises(ValueError, match="politique block"):
        chunk_corpus([page], ChunkConfig(pii_policy="block"))

    # redact : valeurs remplacées avant chunking.
    redacted, _ = chunk_corpus([page], ChunkConfig(pii_policy="redact"))
    assert "[REDACTED]" in redacted[0]["text"]
    assert "TN59" not in redacted[0]["text"]
    assert "test@example.tn" not in redacted[0]["text"]


def test_article_extraction():
    assert extract_article_num("Article 4 bis : dispositions.") == "4 bis"
    assert extract_article_num("Préambule. Art. 2 - objet.") == "2"
    assert extract_article_num("Aucun article mentionné ici.") is None


def test_config_validation():
    with pytest.raises(ValueError):
        ChunkConfig(chunk_tokens=0)
    with pytest.raises(ValueError):
        ChunkConfig(chunk_tokens=100, overlap_tokens=100)
    with pytest.raises(ValueError):
        ChunkConfig(pii_policy="ignore")


def test_samples_deterministic_unique():
    records = [{"chunk_id": f"c{i}"} for i in range(20)]
    first = chunker.select_samples(records, 3, seed=42)
    second = chunker.select_samples(records, 3, seed=42)
    assert first == second  # déterministe (échantillons reproductibles)
    assert len({r["chunk_id"] for r in first}) == 3
    assert chunker.select_samples(records, 0) == []
    assert len(chunker.select_samples(records, 99)) == 20
