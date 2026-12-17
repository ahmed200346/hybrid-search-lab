"""Tests unitaires de l'indexation sparse — §8.

Cas de normalisation repris des exemples de référence, adaptés à l'API réelle
de backend/retrieval/sparse.py.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "retrieval"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import sparse  # noqa: E402
from chunk_schema import Chunk  # noqa: E402
from sparse import build_index, normalize_fr, tokenize_fr  # noqa: E402


def make_chunk(chunk_id: str, doc_id: str, text: str) -> Chunk:
    return Chunk.model_validate(
        {
            "chunk_id": chunk_id,
            "doc_id": doc_id,
            "page": 1,
            "chunk_index": 0,
            "text": text,
            "token_count": len(text.split()),
            "char_start": 0,
            "char_end": len(text),
            "article_num": None,
            "title": "Titre de test",
            "type": "circulaire",
            "numero": "2023-07",
            "circulaire_num": "2023-07",
            "date_publication": "2023-06-15",
            "theme": "test",
            "langue": "fr",
            "file": "test.pdf",
        }
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Circulaire N°2023-07", "circulaire n2023-07"),
        ("Article 4 bis", "article 4 bis"),
        ("Banque Centrale de Tunisie", "banque centrale de tunisie"),
        ("décret n° 2020-12", "decret n 2020-12"),
    ],
)
def test_bm25_normalize_examples(raw, expected):
    assert normalize_fr(raw) == expected


def test_tokenize_accents_apostrophe_and_numbers():
    assert tokenize_fr("L'établissement contrôlé, circulaire 2023-07") == [
        "l",
        "etablissement",
        "controle",
        "circulaire",
        "2023-07",
    ]


def sample_index() -> sparse.SparseIndex:
    chunks = [
        make_chunk(
            "bct_2018_09_p001_c000",
            "bct_2018_09",
            "règles de contrôle interne pour la gestion du risque de blanchiment",
        ),
        make_chunk(
            "bct_2021_05_p001_c000",
            "bct_2021_05",
            "cadre de gouvernance des banques et des établissements financiers",
        ),
        make_chunk(
            "bct_2020_11_p001_c000",
            "bct_2020_11",
            "conditions de fourniture des services de paiement mobile domestique",
        ),
    ]
    return build_index(chunks)


def test_search_exact_keyword_top1():
    index = sample_index()
    hits = index.search("blanchiment argent contrôle interne", top_k=3)
    assert hits
    assert hits[0].doc_id == "bct_2018_09"
    assert hits[0].chunk_id == "bct_2018_09_p001_c000"
    assert hits[0].score > 0


def test_search_empty_query_and_topk():
    index = sample_index()
    assert index.search("   ", top_k=5) == []
    assert index.search("gouvernance", top_k=0) == []
    assert len(index.search("banques établissements", top_k=99)) == 3


def test_persistence_roundtrip(tmp_path: Path):
    index = sample_index()
    path = tmp_path / "bm25_index.json"
    index.save(path)
    loaded = sparse.SparseIndex.load(path)
    assert [c.chunk_id for c in loaded.chunks] == [c.chunk_id for c in index.chunks]
    assert loaded.tokenized_docs == index.tokenized_docs
    assert loaded.vocab_size == index.vocab_size
    query = "paiement mobile domestique"
    before = [(h.chunk_id, round(h.score, 10)) for h in index.search(query, top_k=3)]
    after = [(h.chunk_id, round(h.score, 10)) for h in loaded.search(query, top_k=3)]
    assert before == after


def test_load_rejects_unknown_version(tmp_path: Path):
    path = tmp_path / "bad.json"
    path.write_text(
        '{"version": 999, "chunks": [], "tokenized_docs": []}', encoding="utf-8"
    )
    with pytest.raises(ValueError, match="version"):
        sparse.SparseIndex.load(path)
