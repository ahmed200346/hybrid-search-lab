# Corpus Validation Skill — HybridSearch Lab

**Purpose:** Valider de façon reproductible et traçable les documents collectés (manifeste initial LLM + PDF téléchargés) AVANT de lancer le chunking/indexation. Cette étape est un **quality gate** : aucun document non validé n'entre en Phase 2.

**Quand l'invoquer :**
- Dès réception du manifeste initial (proposition LLM — avant/après téléchargement des PDF)
- À chaque ajout de document via `/ingest` (Phase 4)
- Avant de cocher les tâches **1.2**, **1.3**, **1.4** de `@project_tracking`

---

## 1. Sources autorisées (whitelist stricte)

| Domaine | Autorisé | Conditions |
|---------|----------|------------|
| `bct.gov.tn` (+ sous-domaines officiels) | ✅ | Source primaire du corpus |
| `iort.gov.tn` / `jort.gov.tn` | ✅ | Uniquement pour un texte officiel introuvable sur BCT |
| Tout autre domaine (blogs, cabinets, agrégateurs, réseaux sociaux, miroirs) | ❌ | **REJET automatique** (`raison: source_non_officielle`) |

**Vérifications obligatoires :**
- `url_page` ET `url_pdf` appartiennent à la whitelist (analyse du hostname, pas juste le chemin)
- `url_pdf` pointe vers un fichier (extension `.pdf` ou `Content-Type: application/pdf`), pas une page HTML
- Aucune URL inventée / non vérifiée → statut `a_verifier` → **exclue** jusqu'à vérification manuelle

---

## 2. Intégrité des fichiers téléchargés

| Contrôle | Méthode | Seuil / résultat |
|----------|---------|------------------|
| Téléchargement | HTTP 200, `Content-Type` contient `pdf` (ou `octet-stream` accepté si magic bytes OK) | sinon `REJET: lien_mort` / `mauvais_type` |
| Signature | 4 premiers octets == `%PDF` | sinon `REJET: pas_un_pdf` |
| Taille | 20 Ko ≤ taille ≤ 30 Mo | < 20 Ko suspect (`REJET`), > 30 Mo à justifier |
| Nom de fichier | `<doc_id>.pdf`, doc_id `[a-z0-9_]+` | sinon renommer |
| SHA-256 | calculé et stocké dans `metadata.jsonl` | doublons détectés par hash |
| Page count | PyMuPDF `doc.page_count` | 1 ≤ pages ≤ 60 (au-delà : signaler) |

---

## 3. Extractibilité du texte (détection PDF scanné)

Pour chaque page : `text = page.get_text().strip()`, `chars = len(text)`

| Indicateur | Formule | Interprétation |
|------------|---------|----------------|
| `texte_extractible` | `chars_moyens_par_page >= 100` ET `pages_avec_texte / page_count >= 0.8` | PDF texte natif → ✅ |
| `pdf_scanne` | `chars_moyens_par_page < 20` ou `pages_avec_texte / page_count < 0.3` | ❌ → rejeté (`raison: pdf_scanne`) |
| Zone grise | entre les deux | `a_verifier` → inspection manuelle |

**Stockage dans le manifeste :** `pages`, `chars_moyens_par_page`, `texte_extractible` (bool), `sha256`.

> ⚠️ Un PDF scanné peut être signalé `texte_extractible: true` par erreur dans le manifeste initial → c'est **notre vérification PyMuPDF** qui fait foi (source de vérité).

---

## 4. Exactitude des métadonnées (anti-hallucination : le PDF fait foi)

Comparer les métadonnées du manifeste au **contenu réel du PDF** (1ère page + en-tête) :

| Champ | Contrôle | Tolérance |
|-------|----------|-----------|
| `title` | Présence des mots-clés significatifs du titre dans la 1ère page (normalisé, sans accents) | ≥ 70 % des tokens du titre retrouvés |
| `numero` (ex. `2023-07`) | Recherche dans la 1ère page (formes `2023-07`, `2023/07`, `n°2023-07`) | présence requise ; sinon `a_verifier` |
| `type` | Mot `circulaire` / `décision` / `instruction` / `note` dans la 1ère page | cohérence requise |
| `date_publication` | Format ISO `AAAA-MM-JJ` + année présente dans le texte | incohérence → `a_verifier` |
| `doc_id` | Convention `bct_<annee>_<numero>` (ex. `bct_2023_07`) | sinon renommer |
| `url_pdf` | Hostname dans whitelist | sinon `REJET` |

**Règle d'or :** une métadonnée non vérifiable dans le PDF est marquée `a_verifier` — jamais devinée ni « corrigée » silencieusement.

---

## 5. Doublons & cohérence du corpus

| Contrôle | Détection |
|----------|-----------|
| Doublon exact | même `sha256` → garder la première occurrence, rejeter l'autre (`doublon_exact`) |
| Doublon quasi-identique | même `numero` + même année, ou titres normalisés identiques (Jaccard tokens ≥ 0.9) → signaler |
| Collision `doc_id` | deux fichiers avec même doc_id → renommer le second avec suffixe `_2` ou rejeter |
| Couverture cible | 10-20 docs retenus, ≥ 3 thèmes distincts, ≥ 2 années, majorité `fr`, taille 2-30 pages |
| Équilibre thématique | vérifier que `theme` n'est pas quasi-monothématique (dashboard simple : 1 thème ≤ 70 % des docs) |

---

## 6. Attribution du statut (Quality Score)

Chaque document reçoit un statut :

| Statut | Condition | Action |
|--------|-----------|--------|
| `ACCEPTED` | Outil tous contrôles (sources, PDF, texte natif, métadonnées OK) | entre dans le corpus |
| `ACCEPTED_WITH_WARNINGS` | Warnings mineurs uniquement (ex. date à confirmer, thème approximatif) | entre dans le corpus, warning tracé |
| `A_VERIFIER` | Zone grise textuelle ou métadonnée douteuse | **exclu** jusqu'à revue, listé dans le rapport |
| `REJECTED` | Source non officielle, lien mort, PDF scanné, doublon exact, métadonnées fausses | exclu + raison dans `rejections.jsonl` |

**Quality gate avant Phase 2 :**
- [ ] ≥ 10 documents `ACCEPTED` (ou `ACCEPTED_WITH_WARNINGS`)
- [ ] 0 document sans statut
- [ ] 0 URL hors whitelist acceptée
- [ ] `metadata.jsonl` final enrichi (pages, chars_moyens_par_page, texte_extractible, sha256, statut)
- [ ] Rapport de validation relu et validé par l'utilisateur

Sinon → **ne pas passer à la Phase 2** : compléter la collecte (Taches 1.1) ou corriger le manifeste.

---

## 7. Livrables de validation

| Fichier | Contenu |
|---------|---------|
| `data/raw/metadata.jsonl` | Manifeste enrichi (une ligne par document retenu + statut + hash + stats texte) |
| `data/raw/validation_report.md` | Tableau récapitulatif (ACCEPTED / WARNINGS / A_VERIFIER / REJECTED) + statistiques corpus |
| `data/raw/rejections.jsonl` | Documents rejetés avec `raison` et détail |
| `backend/ingestion/validate_corpus.py` | Script de validation automatisé (implémenté — gate du corpus) |

### Format recommandé `validation_report.md`
- Résumé exécutif (N docs retenus, N rejetés, thèmes, années, langues, pages totales)
- Tableau : doc_id | type | numéro | date | pages | texte_extractible | statut | remarques
- Détail des rejets par raison
- Décision finale : **GATE PASSED ✅ / GATE FAILED ❌**

---

## 8. Checklist d'évaluation des manifestes initiaux reçus

1. Lire le manifeste (JSONL) → vérifier schéma et champs obligatoires
2. Filtrer par whitelist d'URLs (hostname exact)
3. Télécharger chaque PDF (script) → vérifier signature `%PDF`, taille, SHA-256
4. Extraire stats PyMuPDF par page → statut `texte_extractible`
5. Croiser métadonnées vs 1ère page → titres, numéro, type, date
6. Détecter doublons (hash, doc_id, numéro)
7. Calculer la couverture (thèmes, années, langues, taille) vs cibles Taches 1.4
8. Écrire `metadata.jsonl` enrichi + `validation_report.md` + `rejections.jsonl`
9. Présenter le rapport à l'utilisateur → décision GATE PASSED/FAILED → mettre à jour `@project_tracking` (Taches 1.2, 1.3, 1.4)

---

## Quand invoquer ce skill

| Phase | Moment | Invocation |
|-------|--------|------------|
| **Phase 1** | Réception du manifeste initial (avant téléchargement) | `@corpus_validation` → contrôles §1, §4 (sources + métadonnées) |
| **Phase 1** | PDF téléchargés dans `data/raw/` | `@corpus_validation` → contrôles §2, §3, §5, §6 + rapport |
| **Phase 1** (fin) | Validation Taches 1.2/1.3/1.4 | `@corpus_validation` → checklist quality gate §6 |
| **Phase 4** | `/ingest` d'un nouveau PDF | `@corpus_validation` → mêmes contrôles sur le nouveau document |
| **Phase 8** | Rapport final / limites | `@corpus_validation` → mentionner rejets et limites de couverture |