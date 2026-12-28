"""Gestionnaire de modèles Ollama — libération/chargement de la VRAM.

Permet de décharger un modèle de génération avant une évaluation RAGAS
pour éviter les erreurs CUDA de mémoire insuffisante sur les GPU
limités (ex. RTX 5050 8 Go : qwen3.5:9b ~4,5 Go + bge-m3 ~1 Go > 8 Go).

Utilisation typique dans answer_metrics.py :
    unload_model("qwen3.5:9b")      # avant RAGAS
    # ... ragas s'exécute avec seulement bge-m3 sur le GPU ...
    load_model("qwen3.5:9b")        # après RAGAS
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence


def list_loaded_models(timeout: float = 15.0) -> list[str]:
    """Retourne les noms des modèles actuellement chargés (`ollama ps`).

    Noms complets avec tag (ex. « bge-m3:latest »). Liste vide si Ollama
    est injoignable ou si aucun modèle n'est chargé.
    """
    try:
        result = subprocess.run(
            ["ollama", "ps"],
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return []
    names: list[str] = []
    for line in result.stdout.splitlines()[1:]:  # ligne 0 = en-tête du tableau
        parts = line.split()
        if parts:
            names.append(parts[0])
    return names


def _loaded_matches(loaded: str, keep: str) -> bool:
    """True si le modèle chargé `loaded` correspond à l'entrée `keep`.

    Gère les tags Ollama : l'entrée « bge-m3 » correspond au modèle chargé
    « bge-m3:latest » ; « qwen3.5:2b » ne correspond PAS à « qwen3.5:9b ».
    """
    return loaded == keep or loaded.startswith(keep + ":")


def release_generation_models(keep: Sequence[str], timeout: float = 30.0) -> list[str]:
    """Décharge (`ollama stop`) tous les modèles chargés sauf ceux de `keep`.

    Cas d'usage : avant une évaluation RAGAS, libérer le modèle de
    génération du chat s'il diffère du juge (ex. qwen-16k, qwen3.5:2b) pour
    que le juge (qwen3.5:9b par défaut) + les embeddings (bge-m3) tiennent
    sur un GPU limité (ex. RTX 5050 8 Go). Si le chat utilise déjà le juge
    (9b), l'instance est conservée (elle est dans `keep`) et réutilisée.
    Retourne la liste des modèles déchargés.
    """
    released: list[str] = []
    for name in list_loaded_models(timeout=timeout):
        if any(_loaded_matches(name, k) for k in keep):
            continue
        if unload_model(name, timeout=timeout):
            released.append(name)
    return released


def unload_model(model_name: str, timeout: float = 30.0) -> bool:
    """Décharge un modèle de l'Ollama local pour libérer la VRAM.

    Utilise `ollama stop <model>`. Retourne True si la commande a pu
    être envoyée (même si le modèle n'était pas chargé).
    """
    try:
        subprocess.run(
            ["ollama", "stop", model_name],
            check=False,
            capture_output=True,
            timeout=timeout,
        )
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def load_model(model_name: str, timeout: float = 300.0) -> bool:
    """Charge (ou télécharge si absent) un modèle Ollama via `ollama pull`.

    Retourne True si la commande a pu être envoyée.
    """
    try:
        subprocess.run(
            ["ollama", "pull", model_name],
            check=False,
            capture_output=True,
            timeout=timeout,
        )
        return True
    except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
        return False


def ensure_model_available(model_name: str) -> bool:
    """S'assure qu'un modèle est disponible (télécharge si besoin)."""
    return load_model(model_name)
