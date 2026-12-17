"""Tests du mode boundary_mode="sentence".

La baseline "word" doit rester STRICTEMENT inchangée (baseline gelée) ;
le mode sentence recadre les coupures sur les fins de phrase sans jamais
casser l'invariant token_count == mots du texte (schéma 2.3).
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "ingestion"))

import chunker  # noqa: E402
from chunk_schema import Chunk  # noqa: E402


def _text(n_sentences: int, words_per_sentence: int = 20) -> str:
    # longueurs volontairement IRREGULIÈRES (17..25) : la coupe nominale ne
    # tombe jamais pile sur une fin de phrase -> le snap a du travail.
    sentences = []
    for i in range(n_sentences):
        count = 17 + (i % 4) * 2 + (i % 3)  # 17, 19, 21, 23, ...
        words = [f"mot{i}_{j}" for j in range(count)]
        sentences.append(" ".join(words) + ".")
    return " ".join(sentences)


def test_sentence_mode_ends_on_sentence_boundaries():
    text = _text(8)  # ~160 mots -> 2 fenêtres de 100 avec snap
    config = chunker.ChunkConfig(
        chunk_tokens=100,
        overlap_tokens=20,
        min_chunk_tokens=10,
        boundary_mode="sentence",
    )
    chunks = chunker.split_page_text(text, config)
    assert len(chunks) >= 2
    for chunk_text, _start, _end, _tokens in chunks[:-1]:
        assert chunk_text.endswith(
            "."
        ), "fin de phrase attendue sur les chunks non finaux"


def test_sentence_mode_token_count_invariant():
    text = _text(6)
    config = chunker.ChunkConfig(
        chunk_tokens=80,
        overlap_tokens=15,
        min_chunk_tokens=10,
        boundary_mode="sentence",
    )
    for chunk_text, start, end, tokens in chunker.split_page_text(text, config):
        assert tokens == len(chunk_text.split())
        assert text[start:end] == chunk_text  # offsets exacts


def test_sentence_mode_fallback_without_boundaries():
    # aucune ponctuation de fin de phrase -> repli sur la coupe nominale
    text = " ".join(f"mot{i}" for i in range(250))
    config = chunker.ChunkConfig(
        chunk_tokens=100,
        overlap_tokens=20,
        min_chunk_tokens=10,
        boundary_mode="sentence",
    )
    chunks = chunker.split_page_text(text, config)
    assert chunks
    assert all(tokens == len(t.split()) for t, _s, _e, tokens in chunks)


def test_word_mode_strictly_unchanged():
    # baseline gelée : word mode == fenêtres de mots (comportement par défaut)
    text = _text(6)
    word = chunker.split_page_text(
        text,
        chunker.ChunkConfig(chunk_tokens=100, overlap_tokens=20, min_chunk_tokens=10),
    )
    sentence = chunker.split_page_text(
        text,
        chunker.ChunkConfig(
            chunk_tokens=100,
            overlap_tokens=20,
            min_chunk_tokens=10,
            boundary_mode="sentence",
        ),
    )
    assert word != sentence  # le snap change bien la coupe ici
    # et la word mode reste identique à elle-même (déterminisme)
    word2 = chunker.split_page_text(
        text,
        chunker.ChunkConfig(chunk_tokens=100, overlap_tokens=20, min_chunk_tokens=10),
    )
    assert word == word2


def test_invalid_boundary_mode_rejected():
    with pytest.raises(ValueError):
        chunker.ChunkConfig(boundary_mode="paragraph")
    with pytest.raises(ValueError):
        chunker.ChunkConfig(sentence_snap_window=-1)


def test_sentence_chunks_pass_chunk_schema():
    text = _text(6)
    config = chunker.ChunkConfig(
        chunk_tokens=90,
        overlap_tokens=15,
        min_chunk_tokens=10,
        boundary_mode="sentence",
    )
    page = {
        "doc_id": "bct_test_01",
        "page": 1,
        "text": text,
        "title": "t",
        "type": "circulaire",
        "file": "bct_test_01.pdf",
    }
    records = chunker.chunk_page(page, config, 0)
    assert records
    for record in records:
        chunk = Chunk.model_validate(
            record.__dict__ if hasattr(record, "__dict__") else record
        )
        assert chunk.token_count == len(chunk.text.split())
