"""Tests unitaires du gestionnaire de modèles Ollama (libération VRAM).

`subprocess` mocké — aucun Ollama réel requis. Couvre `list_loaded_models`
(parsing de `ollama ps`) et `release_generation_models` : le scénario GPU
limité (RTX 5050 8 Go) où le chat utilise qwen3.5:9b / qwen-16k — avant
RAGAS, le modèle de génération doit être déchargé tandis que le juge
(qwen3.5:2b) et les embeddings (bge-m3) sont protégés.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "backend" / "generation"))

import ollama_model_manager as om  # noqa: E402

# Sortie realiste de `ollama ps` : juge + embeddings + modele de chat 9b
# + modele de chat 16k tous chargés simultanément (cas de saturation).
PS_OUTPUT = (
    "NAME             ID              SIZE    PROCESSOR    CONTEXT    UNTIL\n"
    "qwen3.5:2b       0689d44085e0    2.5 GB  100% GPU     16384      4 minutes from now\n"
    "bge-m3:latest    790764642607    664 MB  100% GPU     8192       4 minutes from now\n"
    "qwen3.5:9b       56671c2ab938    6.5 GB  100% GPU     16384      About a minute from now\n"
    "qwen-16k:latest  3f1335486a32    6.6 GB  14%/86%      16384      About a minute from now\n"
)


class _FakeCompleted:
    def __init__(self, stdout: str = "") -> None:
        self.stdout = stdout


class _FakeRun:
    """Remplace `subprocess.run` : capture les commandes, faux `ollama ps`.

    Seul l'attribut `run` est patché (pas le module) — les types d'exception
    du `except (...)` du manager restent ceux du vrai `subprocess`.
    """

    def __init__(self, ps_stdout: str = PS_OUTPUT, error: Exception | None = None):
        self.ps_stdout = ps_stdout
        self.error = error
        self.calls: list[list[str]] = []

    def __call__(self, cmd, **kwargs):  # noqa: ANN001, ANN003
        self.calls.append(list(cmd))
        if self.error is not None:
            raise self.error
        if list(cmd)[:2] == ["ollama", "ps"]:
            return _FakeCompleted(self.ps_stdout)
        return _FakeCompleted("")


@pytest.fixture
def fake_run(monkeypatch: pytest.MonkeyPatch) -> _FakeRun:
    fake = _FakeRun()
    monkeypatch.setattr(om.subprocess, "run", fake)
    return fake


# ----------------------------------------------------------------------
# list_loaded_models
# ----------------------------------------------------------------------


def test_list_loaded_models_parses_ps(fake_run: _FakeRun):
    names = om.list_loaded_models()
    assert names == ["qwen3.5:2b", "bge-m3:latest", "qwen3.5:9b", "qwen-16k:latest"]
    assert fake_run.calls == [["ollama", "ps"]]


def test_list_loaded_models_header_only(fake_run: _FakeRun):
    fake_run.ps_stdout = "NAME    ID    SIZE    PROCESSOR    CONTEXT    UNTIL\n"
    assert om.list_loaded_models() == []


def test_list_loaded_models_unreachable(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(om.subprocess, "run", _FakeRun(error=FileNotFoundError()))
    assert om.list_loaded_models() == []


# ----------------------------------------------------------------------
# release_generation_models — scénario saturation GPU
# ----------------------------------------------------------------------


def test_release_stops_chat_models_keeps_judge_and_embeddings(fake_run: _FakeRun):
    """Le juge (qwen3.5:2b) + bge-m3 sont protégés ; les modèles de
    génération du chat (qwen3.5:9b, qwen-16k) sont déchargés."""
    released = om.release_generation_models(keep=["qwen3.5:2b", "bge-m3"])
    assert released == ["qwen3.5:9b", "qwen-16k:latest"]
    stops = [c for c in fake_run.calls if c[:2] == ["ollama", "stop"]]
    assert stops == [
        ["ollama", "stop", "qwen3.5:9b"],
        ["ollama", "stop", "qwen-16k:latest"],
    ]


def test_release_tag_normalization(fake_run: _FakeRun):
    """L'entrée « bge-m3 » protège le modèle chargé « bge-m3:latest » ;
    « qwen3.5:2b » ne protège PAS « qwen3.5:9b » (mêmes préfixes, tags
    différents)."""
    released = om.release_generation_models(keep=["bge-m3", "qwen3.5:2b"])
    assert "bge-m3:latest" not in released
    assert "qwen3.5:9b" in released


def test_release_nothing_to_do(fake_run: _FakeRun):
    """Si seuls le juge et les embeddings sont chargés : rien déchargé."""
    fake_run.ps_stdout = (
        "NAME             ID              SIZE    PROCESSOR    CONTEXT    UNTIL\n"
        "qwen3.5:2b       0689d44085e0    2.5 GB  100% GPU     16384      4 minutes from now\n"
        "bge-m3:latest    790764642607    664 MB  100% GPU     8192       4 minutes from now\n"
    )
    assert om.release_generation_models(keep=["qwen3.5:2b", "bge-m3"]) == []
    stops = [c for c in fake_run.calls if c[:2] == ["ollama", "stop"]]
    assert stops == []


def test_release_ollama_down(monkeypatch: pytest.MonkeyPatch):
    """Ollama injoignable : aucune exception, rien déchargé."""
    monkeypatch.setattr(om.subprocess, "run", _FakeRun(error=FileNotFoundError()))
    assert om.release_generation_models(keep=["qwen3.5:2b", "bge-m3"]) == []


def test_release_empty_keep_stops_all(fake_run: _FakeRun):
    """Garde-fou : keep vide → tout est déchargé (aucun modèle protégé)."""
    released = om.release_generation_models(keep=[])
    assert released == ["qwen3.5:2b", "bge-m3:latest", "qwen3.5:9b", "qwen-16k:latest"]
