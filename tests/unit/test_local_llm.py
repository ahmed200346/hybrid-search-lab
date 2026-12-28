"""Tests unitaires du module de génération RAG locale.

Ollama mocké via httpx.MockTransport : aucun modèle requis en unitaire.
Le prompt système est vérifié verbatim.
"""

import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "backend" / "generation"))

import local_llm  # noqa: E402


class _Hit:
    """Double minimal d'un HitResult de /search."""

    def __init__(self, chunk_id: str, doc_id: str, text: str) -> None:
        self.chunk_id = chunk_id
        self.doc_id = doc_id
        self.circulaire_num = "2018-09"
        self.page = 4
        self.article_num = "2"
        self.text = text


def test_system_prompt_strict_verbatim():
    assert "RÈGLES STRICTES" in local_llm.SYSTEM_PROMPT
    for rule in (
        "Réponds UNIQUEMENT d'après les passages fournis en contexte",
        "Je ne trouve pas cette information dans le corpus BCT fourni",
        "CITE systématiquement tes sources",
        "Ne fais PAS d'interprétation juridique",
        "Langue : français",
    ):
        assert rule in local_llm.SYSTEM_PROMPT


def test_build_context_labels_and_citations():
    passages = [
        local_llm.passage_from_hit(_Hit("c1", "bct_2018_09", "texte un")),
        local_llm.passage_from_hit(_Hit("c2", "bct_2021_03", "texte deux")),
    ]
    context = local_llm.build_context(passages)
    assert "[S1] (circulaire n°2018-09, article 2, page 4, chunk c1)" in context
    assert "[S2]" in context
    assert "texte un" in context and "texte deux" in context


def test_generate_answer_request_shape_and_result():
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "Selon la circulaire n°2018-09 [S1], ...",
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = local_llm.generate_answer(
        client,
        "Quelles obligations LAB-FT ?",
        [local_llm.passage_from_hit(_Hit("c1", "bct_2018_09", "obligations..."))],
    )
    assert result.model == "qwen3.5:9b"
    assert result.refused is False
    body = seen["body"]
    assert body["stream"] is False
    assert body["think"] is False
    assert body["messages"][0]["content"] == local_llm.SYSTEM_PROMPT
    assert "[S1]" in body["messages"][1]["content"]
    assert "Quelles obligations LAB-FT ?" in body["messages"][1]["content"]


def test_no_context_immediate_refusal_without_call():
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("aucun appel HTTP attendu sans contexte")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    result = local_llm.generate_answer(client, "question ?", [])
    assert result.refused is True
    assert result.answer == local_llm.REFUSAL_PHRASE


def test_validate_model_generic_local_policy():
    # Politique générique : tout modèle local est acceptable (portabilité),
    # seuls les :cloud sont refusés durement.
    assert local_llm.validate_model("qwen3.5:9b") == "qwen3.5:9b"
    assert local_llm.validate_model("mistral:7b") == "mistral:7b"
    assert (
        local_llm.validate_model("llama3:8b", ["qwen3.5:9b", "llama3:8b"])
        == "llama3:8b"
    )
    with pytest.raises(ValueError):
        local_llm.validate_model("gpt-oss:120b-cloud")  # convention -cloud
    with pytest.raises(ValueError):
        local_llm.validate_model("kimi-k2.7-code:cloud")  # convention :cloud
    with pytest.raises(ValueError):
        local_llm.validate_model("mistral:7b", ["qwen3.5:9b"])  # absent du local


def test_validate_model_non_generation_explicite():
    # Tâche 9.1 : présent dans /api/tags mais non générateur (embedding /
    # reranking) -> erreur explicite distincte de « absent du local ».
    raw = ["qwen3.5:9b", "bge-m3:latest", "qllama/bge-reranker-v2-m3:q8_0"]
    with pytest.raises(ValueError, match="embedding/reranking"):
        local_llm.validate_model("bge-m3:latest", ["qwen3.5:9b"], raw=raw)
    with pytest.raises(ValueError, match="embedding/reranking"):
        local_llm.validate_model(
            "qllama/bge-reranker-v2-m3:q8_0", ["qwen3.5:9b"], raw=raw
        )


def test_list_local_models_filters_cloud_and_non_generation():
    # Tâche 9.1 : inventaire réel de la machine — modèles de génération +
    # embedding/reranker + conventions cloud : seuls les premiers survivent.
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen3.5:9b"},
                    {"name": "qwen-16k:latest"},
                    {"name": "gemma4:e2b"},
                    {"name": "bge-m3:latest"},
                    {"name": "qllama/bge-reranker-v2-m3:q8_0"},
                    {"name": "gpt-oss:120b-cloud"},
                    {"name": "kimi-k2.7-code:cloud"},
                ]
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    models = local_llm.list_local_models(client, "http://ollama.test")
    assert models == ["qwen3.5:9b", "qwen-16k:latest", "gemma4:e2b"]


def test_check_model_available():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": [{"name": "qwen3.5:9b"}]})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    local_llm.check_model_available(client, "http://ollama.test", "qwen3.5:9b")
    with pytest.raises(RuntimeError):
        # qwen3:8b désinstallé (Tâche 9.1) : exactement le cas « absent ».
        local_llm.check_model_available(client, "http://ollama.test", "qwen3:8b")


def test_upstream_errors_and_empty_answer():
    ok_handler = httpx.MockTransport(
        lambda r: httpx.Response(500, json={"error": "boom"})
    )
    with pytest.raises(RuntimeError):
        local_llm.generate_answer(
            httpx.Client(transport=ok_handler),
            "q ?",
            [local_llm.passage_from_hit(_Hit("c1", "d", "t"))],
        )
    empty_handler = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"message": {"content": "  "}})
    )
    with pytest.raises(RuntimeError):
        local_llm.generate_answer(
            httpx.Client(transport=empty_handler),
            "q ?",
            [local_llm.passage_from_hit(_Hit("c1", "d", "t"))],
        )


def test_empty_question_rejected():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))
    )
    with pytest.raises(ValueError):
        local_llm.generate_answer(client, "  ", [])
