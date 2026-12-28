# Data Ethics & Compliance — HybridSearch Lab

**Purpose:** Assurer que le traitement du corpus réglementaire BCT respecte la légalité, la transparence et la responsabilité — même dans un cadre purement éducatif.

---

## 1. Source & Licence (Phase 1 — Collecte Corpus)

| Aspect | Vérification | Action |
|--------|--------------|--------|
| **Origine** | Site officiel BCT (`bct.gov.tn`) — circulaires, décisions, textes réglementaires | Documenter URL source par document dans `data/raw/metadata.jsonl` |
| **Statut juridique** | Documents publics officiels (Journal Officiel / site BCT) | Usage recherche/éducation ✅ — pas de restriction apparente |
| **robots.txt / ToS** | Vérifier `bct.gov.tn/robots.txt` si scraping automatisé | Respecter `Crawl-delay`, `Disallow` ; préférer téléchargement manuel des fichiers partagés |
| **Données personnelles** | Noms d'agents, numéros de dossiers, signatures dans les PDF | Scanner les chunks → anonymiser si détecté (regex noms propres, numéros) |
| **Secrets / Infos sensibles** | Seuils de provisionnement, seuils de liquidité non publics | Corpus BCT = déjà publié → risque nul, mais vérifier quand même |

### Fichier de métadonnées requis (`data/raw/metadata.jsonl`)
```json
{
  "doc_id": "bct_2023_07",
  "title": "Circulaire n°2023-07 relative à la lutte contre la fraude",
  "date_publication": "2023-06-15",
  "url_source": "https://www.bct.gov.tn/bct/siteprod/documents/2023-07.pdf",
  "type": "circulaire",
  "langue": "fr",
  "hash_sha256": "...",
  "texte_extractible": true,
  "notes": "PDF natif, pas scanné"
}
```

---

## 2. Traitement & Indexation (Phases 2-3)

| Risque | Mesure de mitigation |
|--------|----------------------|
| **Ré-entraînement involontaire** | Interdiction formelle (cahier des charges) — utiliser uniquement modèles pré-entraînés (bge-m3, qwen3.5:9b) |
| **Fuite de chunks dans les logs** | Désactiver le logging du texte des chunks en production ; logger seulement `chunk_id`, scores, latences |
| **Biais de représentation** | Corpus BCT = régulateur unique → pas de diversité d'opinions. Documenter cette limite dans le README. |
| **Qualité extraction PDF** | PDF scannés → OCR imparfait → bruit dans l'index. Marquer `texte_extractible: false` et exclure ou traiter à part. |
| **Reranker / service externe (Phase 9)** | APIs de reranking cloud (Cohere, Jina…) **interdites** — même logique que le refus `:cloud` : le reranking s'exécute **en local** (llama-server + GGUF local). Intégrité du fichier modèle GGUF vérifiée (SHA-256) avant usage, même philosophie que le gate corpus. |

---

## 3. Génération RAG (Phase 5 — local_llm.py)

### Prompt système obligatoire
```text
Tu es un assistant de recherche sur la réglementation bancaire tunisienne (BCT).
RÈGLES STRICTES :
1. Réponds UNIQUEMENT d'après les passages fournis en contexte.
2. Si l'information n'est pas dans le contexte → réponds : "Je ne trouve pas cette information dans le corpus BCT fourni."
3. CITE systématiquement tes sources : "Selon la circulaire n°2023-07, article 4..." + n° de chunk.
4. Ne fais PAS d'interprétation juridique, ne donne PAS de conseil.
5. Langue : français.
```

### Traçabilité & Audit
| Élément | Implémentation |
|---------|----------------|
| **Log des requêtes** | `logs/rag_queries.jsonl` : `{timestamp, question, mode, retrieved_chunks, answer, latency_ms, model}` |
| **Sources affichées** | UI : liste cliquable (circulaire, article, page, extrait) |
| **Rétention logs** | 30 jours max, puis suppression auto (RGPD-friendly) |

---

## 4. Transparence Utilisateur (Phase 7 — Frontend)

### Badge obligatoire sur chaque réponse
```
🤖 Modèle : qwen3.5:9b (local, Ollama)  |  📚 Corpus : BCT circulaires 2020-2024  |  ⚠️ Outil pédagogique — pas un avis juridique
```

### Disclaimer page d'accueil
> **HybridSearch Lab** est un projet étudiant (ESPRIT, 5ème année IA) à des fins pédagogiques uniquement.
> Les réponses sont générées automatiquement à partir de circulaires publiques de la Banque Centrale de Tunisie.
> Elles ne constituent **pas** un avis juridique, réglementaire ou professionnel.
> Pour toute question réelle, consultez les textes officiels sur `bct.gov.tn` ou un professionnel habilité.

---

## 5. Checklist de conformité (à valider aux jalons)

| Jalon | Vérifications |
|-------|---------------|
| **Jalon 1** (Phase 2 fin) | `metadata.jsonl` complet • `texte_extractible` noté • PII scan OK |
| **Jalon 4** (Phase 5 fin) | Prompt système appliqué • Logs `rag_queries.jsonl` actifs • Sources citées dans 100% réponses |
| **Jalon 5** (Phase 6 fin) | Résultats éval interprétés avec limite "corpus unique régulateur" |
| **Phase 8** (Rapport final) | README inclut section "Limites & Éthique" : source unique, pas de conseil juridique, modèle local non audité |

---

## 6. Références utiles

- RGPD : Art. 5 (minimisation), Art. 25 (privacy by design) — applicable même recherche
- Loi tunisienne n°2004-63 (protection données personnelles)
- BCT — Conditions d'utilisation du site (vérifier à chaque collecte)
- Guide CNIL "IA et protection des données" (2023) — bonnes pratiques transposables

---

## Quand invoquer ce skill

| Phase | Moment clé | Invocation |
|-------|------------|------------|
| **Phase 1** | Constitution corpus + métadonnées | `@data_ethics` → vérifier `metadata.jsonl`, scan PII, `texte_extractible` |
| **Phase 2** | Parsing PDF + chunking | `@data_ethics` → confirmer pas de PII dans chunks, log minimal |
| **Phase 3** | Indexation | `@data_ethics` → pas de ré-entraînement, logs sans texte brut |
| **Phase 5** | Implémentation `local_llm.py` + prompt RAG | `@data_ethics` → valider prompt système obligatoire + logs audit |
| **Phase 7** | Frontend Chat RAG | `@data_ethics` → badge + disclaimer visibles |
| **Phase 8** | README + Rapport final | `@data_ethics` → section "Limites & Éthique" complète |