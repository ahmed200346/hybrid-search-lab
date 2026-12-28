# 🧪 Jeu de test manuel — Hybrid Search Agent

<p align="center">
  <b>Scénarios de test pas à pas de l'interface web — pour tout utilisateur vérifiant l'agent lui-même.</b>
</p>

<p align="center">
  <i>Requêtes Playground attendues · 9 questions Chat RAG avec réponses de référence vérifiées dans le corpus · test de refus · contrôle du Benchmark — à poser aux deux modèles qwen (qwen3.5:9b et qwen-16k:latest).</i>
</p>

---

## 🎯 Objet

Ce dossier contient le **jeu de test manuel** du projet : tout utilisateur (jury, recruteur, curieux) peut vérifier **lui-même** que l'agent Hybrid Search fonctionne comme documenté, sans lire une ligne de code — en copiant les questions dans le site web et en comparant les réponses générées aux références ci-dessous.

## 📂 Contenu

| Fichier | Rôle |
|---|---|
| [`QUESTIONS_TEST_MANUEL.md`](QUESTIONS_TEST_MANUEL.md) | Le scénario complet : prérequis services, 2 requêtes Search Playground avec résultats attendus (divergence/convergence dense vs sparse vs hybrid), **9 questions Chat RAG** avec faits clés + sources attendues, test de refus hors corpus, chiffres Benchmark attendus, grille de verdict |

## 🚀 Comment l'utiliser

1. Démarrer les services (Ollama, Qdrant, backend uvicorn, frontend Vite — commandes dans [`QUESTIONS_TEST_MANUEL.md`](QUESTIONS_TEST_MANUEL.md) §0 ou le [README racine](../README.md) §Installation) ;
2. Ouvrir **http://localhost:5173** ;
3. **Playground** : saisir les 2 requêtes, comparer les 3 colonnes aux résultats attendus ;
4. **Chat RAG** : poser chaque question aux **DEUX modèles qwen** (`qwen3.5:9b` puis `qwen-16k:latest`), vérifier les faits clés et la source citée pour chaque réponse ;
5. **Benchmark** : lancer l'évaluation du jeu gelé, comparer aux chiffres publiés.

## ⚖️ Règles de lecture

- Les réponses de référence ont été vérifiées **verbatim dans les chunks du corpus BCT** (articles 16/14 de la circ. 2018-12, dispositif LAB-FT, art. 4 de la circ. 2020-11, art. 4 de la circ. 2020-13, art. 2 de la circ. 2019-09, art. 16 de la circ. 2022-01, art. 51-53 de la circ. 2021-05) ;
- Les réponses générées seront **proches mais jamais exactes** (le LLM reformule) — c'est un **échec** quand un fait clé est contredit (horaire, montant, lien, source), pas quand la formulation diffère ;
- Deux particularités **documentées, pas des bugs** : le modèle bge-m3 sélectionné dans le dropdown échoue en 502 (modèle d'embedding — Ollama refuse la génération) ; la question des horaires TUNIBOR a la faithfulness RAGAS la plus basse (0,5 — la réponse peut ajouter des détails hors contexte top-3).

## 🔗 Liens

- [README racine](../README.md) — architecture détaillée, installation, résultats
- [`backend/README.md`](../backend/README.md) — pipeline, API, fidélité RAG (protocole et verdicts)
- [`eval/README.md`](../eval/README.md) — jeu gelé 36 questions, validation indépendante, métriques
- [`RAPPORT_ANALYSE.md`](../RAPPORT_ANALYSE.md) — interprétation des résultats par catégorie
