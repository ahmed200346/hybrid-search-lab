"""Tests unitaires du schéma Pydantic du chunk — ."""

import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

from chunk_schema import Chunk  # noqa: E402


def make_data(**overrides):
    text = overrides.get(
        "text", "Article 4 : le seuil de liquidité est fixé à cent pour cent."
    )
    data = {
        "chunk_id": "bct_2023_07_p003_c000",
        "doc_id": "bct_2023_07",
        "page": 3,
        "chunk_index": 0,
        "text": text,
        "token_count": len(text.split()),
        "char_start": 0,
        "char_end": len(text),
        "article_num": "4",
        "title": "Circulaire de lutte contre la fraude",
        "type": "circulaire",
        "numero": "2023-07",
        "circulaire_num": "2023-07",
        "date_publication": "2023-06-15",
        "theme": "conformite_labft",
        "langue": "fr",
        "file": "Cir_2023_07_fr.pdf",
    }
    data.update(overrides)
    return data


def test_valid_chunk_alias_and_payload():
    chunk = Chunk.model_validate(make_data())
    assert chunk.id == chunk.chunk_id == "bct_2023_07_p003_c000"
    assert chunk.date_publication is not None and chunk.date_publication.year == 2023
    payload = chunk.qdrant_payload()
    assert payload["doc_id"] == "bct_2023_07"
    assert payload["page"] == 3
    assert payload["circulaire_num"] == "2023-07"
    assert payload["article_num"] == "4"
    assert payload["chunk_index"] == 0
    assert payload["date_publication"] == "2023-06-15"
    assert payload["text"] == chunk.text


def test_invalid_doc_id_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate(make_data(doc_id="BCT-2023-07"))


def test_empty_text_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate(make_data(text="   ", token_count=1))


def test_token_count_mismatch_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate(make_data(token_count=999))


def test_circulaire_num_mismatch_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate(make_data(circulaire_num="2023-08"))


def test_date_year_mismatch_rejected():
    with pytest.raises(ValidationError):
        Chunk.model_validate(make_data(date_publication="2022-06-15"))


def test_chunk_is_frozen():
    chunk = Chunk.model_validate(make_data())
    with pytest.raises(ValidationError):
        chunk.page = 4  # type: ignore[assignment]
