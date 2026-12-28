# 🗄️ Données — Corpus BCT

<p align="center">
  <img src="https://img.shields.io/badge/corpus-19_documents_BCT-blue?style=for-the-badge" alt="corpus 19 documents BCT" />
  <img src="https://img.shields.io/badge/pages-212-lightgrey?style=for-the-badge" alt="212 pages" />
  <img src="https://img.shields.io/badge/themes-13-green?style=for-the-badge" alt="13 themes" />
  <img src="https://img.shields.io/badge/gate-PASSED-2ea44f?style=for-the-badge" alt="gate passed" />
  <img src="https://img.shields.io/badge/python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="python 3.12" />
</p>

<p align="center">
  <b>19 documents officiels BCT</b> • <b>212 pages de texte natif</b> • <b>0 PDF scanné</b><br/>
  <i>La source factuelle, datée et vérifiable du labo de recherche hybride dense / sparse / hybride + RAG</i>
</p>

> [!NOTE]
> **Contexte projet** (voir le [README racine](../README.md)) : *HybridSearch Lab* compare la recherche dense (bge-m3), sparse (BM25) et hybride (RRF) sur des PDF réglementaires de la Banque Centrale de Tunisie, évaluées par Recall@5 / NDCG@5. Ce dossier `data/` contient le **corpus validé par un gate qualité complet** (whitelist de sources, intégrité, métadonnées croisées avec les PDF réels, provenance re-vérifiée).

<details>
<summary>📑 Table des matières</summary>

- [Sources et provenance](#-sources-et-provenance)
- [Diversité du corpus](#-diversité-du-corpus)
- [Arborescence et rôles](#-arborescence-et-rôles)
- [Les 19 documents](#-les-19-documents)
- [Process de validation](#-process-de-validation)
- [Quick Start](#-quick-start)
- [Éthique & conformité](#-éthique--conformité)
- [Limites et vigilance](#-limites-et-vigilance)

</details>

---

## 📌 Sources et provenance

La règle d'or du corpus : **un manifeste n'est jamais une preuve**. Les fichiers `b.jsonl`/`b2.jsonl` (manifestes initiaux, propositions assistées par LLM) sont des traces d'entrée ; la vérité est le **PDF réel** (page 1) croisé avec la **source officielle re-téléchargée**.

| Contrôle | Règle appliquée | Preuve obtenue |
|---|---|---|
| **Whitelist** 🔒 | `bct.gov.tn` (+ sous-domaines) uniquement ; `iort.gov.tn`/`jort.gov.tn` seulement si introuvable sur BCT ; tout autre domaine = rejet `source_non_officielle` | Hostname de `url_pdf` **et** `url_page` dans la whitelist : **19/19** |
| **Provenance HTTP** 🌐 | Re-téléchargement de chaque `url_pdf` (`--check-urls`) | HTTP 200 `application/pdf` + **SHA-256 distant identique au fichier local : 19/19** |
| **Page 1** 📄 | Titre/objet, numéro, type et date recopiés depuis l'en-tête du PDF réel | 19/19 relus ; erreurs des manifestes corrigées et tracées (ex. `Cir_2018_16_fr.pdf` contenait la circulaire **2018-61**) |

> [!IMPORTANT]
> **Cas des 2 décisions** : `DECISION_*.pdf` sont des reproductions du Journal Officiel (JORT) **hébergées sur `bct.gov.tn`** — les décisions de la commission d'agréments de la BCT. Leur date est celle de l'en-tête de la décision (12/04/2017, 19/11/2019), pas celle du JORT qui précède dans le fichier.

---

## 🌈 Diversité du corpus

| 📄 Documents | 📑 Pages | 🗂️ Thèmes | 🗓️ Années | 🔎 Statuts |
| :---: | :---: | :---: | :---: | :---: |
| **19** | **212** | **13** | **2017–2025** | 13 `ACCEPTED` + 6 `ACCEPTED_WITH_WARNINGS` |

| Axe | État du corpus |
|---|---|
| **Types** | 17 circulaires + **2 décisions**. Aucune instruction/note isolée confirmée en accès public officiel : le candidat « note » en anglais a été écarté plutôt que deviné (>60 pages non vérifiables). |
| **Thèmes** | `risques_engagements` (4) · `agrements` (2) · `tarification_services` (2) · `change` (2) · 9 thèmes à 1 document (`conformite_labft`, `marche_interbancaire`, `etablissements_paiement`, `centrale_information`, `paiement_mobile`, `microfinance`, `gouvernance`, `creances_non_performantes`, `chèques`) |
| **Années** | 2017:1 · 2018:3 · 2019:2 · 2020:3 · 2021:3 · 2022:2 · 2023:1 · 2024:2 · 2025:2 |
| **Langues** | 100 % français — une extension EN/AR reste possible, jamais forcée |
| **Taille** | 2 à 37 pages/document ; `bct_2021_05` (37 p.) dépasse la cible indicative de 30 p. mais reste sous la limite dure de 60 p. |
| **Équilibre** | Thème dominant = **21 %** (seuil ≤ 70 %) · **0 PDF scanné** · **0 doublon** exact ou de `doc_id` |

> [!WARNING]
> **Versions annuelles redondantes** : les 4 circulaires « Division, couverture des risques et suivi des engagements » (`2021-01`, `2022-02`, `2023-02`, `2024-01`) portent le même objet à 4 années différentes. Valides et utiles pour des questions temporelles, elles sont **dosées** dans le jeu de test pour ne pas écraser la diversité.

---

## 📂 Arborescence et rôles

```
data/
├── README.md                  ← 🧭 Ce fichier : sources, diversité, rôles, process
├── raw/                       ← 📥 La Source : corpus BCT validé (19 PDF) + pilotage
│   ├── b.jsonl                ← manifeste initial v1 (15 docs) — trace d'entrée, ne fait pas foi
│   ├── b2.jsonl               ← manifeste initial v2 diversité (4 docs) — trace d'entrée
│   ├── *.pdf                  ← les 19 documents officiels BCT (exclus du git — à déposer)
│   ├── metadata.jsonl         ← ⭐ manifeste enrichi final (entrée du pipeline)
│   ├── validation_report.md   ← rapport du quality gate (statuts + décision)
│   └── rejections.jsonl       ← documents rejetés avec raison (vide = 0 rejet)
└── qdrant/                    ← 🗄️ L'Index : persistance Qdrant (collection bct_chunks)
```

### 🗂️ Fichiers de pilotage

| Fichier (`raw/`) | Rôle | Fait foi ? |
|---|---|---|
| **`b.jsonl`** | Manifeste initial du corpus (15 documents) — proposition assistée par LLM, entrée du gate | ❌ Trace d'entrée historique |
| **`b2.jsonl`** | Manifeste initial d'extension diversité (2 décisions, LAB-FT, emprunts extérieurs) ; ses pages annoncées étaient fausses, remplacées par les mesures réelles | ❌ Trace d'entrée |
| **`metadata.jsonl`** | **Manifeste enrichi final** : 1 ligne/document (métadonnées croisées page 1 + pages, caractères/page, `texte_extractible`, SHA-256, statut, provenance) | ✅ **Entrée du pipeline** |
| **`validation_report.md`** | Rapport du gate : tableau des statuts, corrections, couverture, **décision GATE PASSED** | ✅ Preuve de validation |
| **`rejections.jsonl`** | Documents rejetés avec leur `raison` (vide à ce jour : 0 rejet) | ✅ Journal des rejets |
| **`qdrant/`** | Stockage persistant de l'index vectoriel (collection `bct_chunks`) — ne pas toucher à la main | — |

### 📄 Les 19 documents

| doc_id (fichier) | Type / n° / date | Rôle dans le corpus |
|---|---|---|
| `bct_2017_01` (`DECISION_20170412_fr.pdf`, 2 p.) | Décision 2017-1, 12/04/2017 | Fixe le règlement intérieur de la commission d'agréments — socle institutionnel des agréments et plus ancien document du corpus. |
| `bct_2018_09` (`Cir_2018_09_fr.pdf`, 17 p.) | Circulaire 2018-09, 18/10/2018 | Règles de contrôle interne contre le blanchiment d'argent et le financement du terrorisme — seul document de conformité LAB/FT. |
| `bct_2018_12` (`Cir_2018_12_fr.pdf`, 9 p.) | Circulaire 2018-12, 28/11/2018 | Encadre le marché interbancaire en dinar — volet liquidité interbancaire (TUNIBOR). |
| `bct_2018_61` (`bct_2018_61.pdf`, 18 p.) | Circulaire 2018-61, 31/12/2018 | Régit l'activité et le fonctionnement des établissements de paiement (fichier renommé : l'URL BCT d'origine `Cir_2018_16_fr.pdf` est conservée dans `metadata.jsonl`). |
| `bct_2019_09` (`Cir_2019_09_fr.pdf`, 7 p.) | Circulaire 2019-09, 14/10/2019 | Définit les procédures de consultation des données de la Centrale d'Informations de la BCT. |
| `bct_2019_20` (`DECISION_2019_20_fr.pdf`, 8 p.) | Décision 2019-20, 19/11/2019 | Complète les procédures de dépôt des demandes d'agrément, avec annexes dont un questionnaire de sécurité des services de paiement. |
| `bct_2020_05` (`Cir_2020_05_fr.pdf`, 2 p.) | Circulaire 2020-05, 19/03/2020 | Mesures exceptionnelles de tarification et de continuité de services bancaires (contexte Covid-19) — document court de 2 pages. |
| `bct_2020_11` (`Cir_2020_11_fr.pdf`, 18 p.) | Circulaire 2020-11, 18/05/2020 | Conditions de fourniture des services de paiement mobile domestique. |
| `bct_2020_13` (`Cir_2020_13_fr.pdf`, 7 p.) | Circulaire 2020-13, 02/06/2020 | Régit les emprunts extérieurs des intermédiaires agréés — croise change et microfinance/inclusion financière. |
| `bct_2021_01` (`Cir_2021_01_fr.pdf`, 6 p.) | Circulaire 2021-01, 11/01/2021 | Version 2021 des règles de division, couverture des risques et suivi des engagements. |
| `bct_2021_03` (`Cir_2021_03_fr.pdf`, 24 p.) | Circulaire 2021-03, 31/05/2021 | Organise le fonctionnement des marchés domestiques en devises (change). |
| `bct_2021_05` (`Cir_2021_05_fr.pdf`, 37 p.) | Circulaire 2021-05, 19/08/2021 | Cadre de gouvernance des banques et établissements financiers — plus long document du corpus. |
| `bct_2022_01` (`Cir_2022_01_fr.pdf`, 11 p.) | Circulaire 2022-01, 01/03/2022 | Prévention et résolution des créances non performantes. |
| `bct_2022_02` (`Cir_2022_02_fr.pdf`, 6 p.) | Circulaire 2022-02, 04/03/2022 | Version 2022 des règles de division, couverture des risques et suivi des engagements. |
| `bct_2023_02` (`Cir_2023_02_fr.pdf`, 6 p.) | Circulaire 2023-02, 24/02/2023 | Version 2023 des règles de division, couverture des risques et suivi des engagements. |
| `bct_2024_01` (`Cir_2024_01_fr.pdf`, 6 p.) | Circulaire 2024-01, 19/01/2024 | Version 2024 des règles de division, couverture des risques et suivi des engagements. |
| `bct_2024_02` (`Cir_2024_02_fr.pdf`, 15 p.) | Circulaire 2024-2 (en-tête), 29/01/2024 | Conditions de commercialisation et de tarification des produits/services financiers — protection du consommateur (numéro écrit « 2024-2 » en page 1, normalisé « 2024-02 » pour le doc_id). |
| `bct_2025_03` (`Cir_2025_03_fr.pdf`, 9 p.) | Circulaire 2025-03, 31/01/2025 | Conditions d'exploitation de la Plateforme Électronique Unique des Chèques (prévention de la fraude). |
| `bct_2025_12` (`Cir_2025_12_fr.pdf`, 4 p.) | Circulaire 2025-12, 09/10/2025 | Procédures de dépôt et traitement à distance des demandes d'autorisation en opérations de change (dématérialisation). |

---

## 🛡️ Process de validation

Le gate est automatisé par [`../backend/ingestion/validate_corpus.py`](../backend/ingestion/validate_corpus.py) et régénère `metadata.jsonl`, `validation_report.md` et `rejections.jsonl` à chaque run.

### 🔄 Flux du gate

```
Manifestes initiaux (b.jsonl + b2.jsonl)
   → Whitelist hostname (url_pdf + url_page)
   → Téléchargement : %PDF, taille, SHA-256, pages
   → PyMuPDF : texte extractible ou PDF scanné ?
   → Cross-check page 1 : titre, numéro, type, date (vérité = PDF)
   → Doublons / collisions / objets quasi identiques
   → Couverture : 10-20 docs · ≥3 thèmes · ≥2 années · ≤70 %/thème
   → Statuts + re-téléchargement HTTP/SHA (--check-urls)
   → metadata.jsonl enrichi + rapport + GATE ✅/❌
```

1. **Schéma** — lire et fusionner les manifestes initiaux, vérifier les champs obligatoires.
2. **Whitelist** — hostname exact de `url_pdf` **et** `url_page` dans `bct.gov.tn` / `iort.gov.tn` / `jort.gov.tn`.
3. **Intégrité** — signature `%PDF`, taille 20 Ko–30 Mo, 1–60 pages, SHA-256 calculé et stocké.
4. **Extractibilité** — `texte_extractible` si ≥100 car./page en moyenne **et** ≥80 % de pages pleines ; PDF scanné = rejeté (`pdf_scanne`), zone grise = `A_VERIFIER`.
5. **Exactitude** — croiser le manifeste avec la page 1 (titre ≥70 % des tokens retrouvés, numéro, type, date ISO accolée au numéro) ; non vérifiable = `a_verifier`, **jamais deviné**.
6. **Doublons** — hash exact, collision `doc_id`, quasi-identiques signalés (versions annuelles conservées avec warning).
7. **Couverture + statut** — `ACCEPTED` / `ACCEPTED_WITH_WARNINGS` / `A_VERIFIER` (exclu) / `REJECTED` (raison journalisée).
8. **Provenance live** — avec `--check-urls`, exiger HTTP 200 `application/pdf` et SHA-256 distant = local.

---

## 🚀 Quick Start

Reproduire le gate complet depuis la racine du repo :

```powershell
# Windows (venv du projet) — re-télécharge les 19 PDF BCT et compare les SHA-256
.\env\Scripts\python.exe backend\ingestion\validate_corpus.py --check-urls
```

```bash
# Linux/macOS
python backend/ingestion/validate_corpus.py --check-urls
```

```
Analyzed 19 PDFs | accepted=19 | rejected=0
Gate: PASSED
```

> [!TIP]
> Sans `--check-urls`, le run est **hors-ligne** (whitelist + fichiers locaux uniquement) et marque la provenance `http_non_reverifiee` en warning : utile en CI rapide, insuffisant pour figer un corpus.

---

## ⚖️ Éthique & conformité

Audit du corpus (`raw/` + texte extrait `processed/pages.jsonl`, 212 pages) :

| Contrôle | Résultat |
|---|---|
| **Source & licence** | 19/19 documents hébergés `bct.gov.tn`, documents publics officiels (BCT/JORT) en usage recherche/éducation. `robots.txt` BCT injoignable au moment de l'audit (HTTP 503) → aucune preuve de `Disallow`, mais aussi aucun crawl massif : collecte par fichiers partagés + téléchargements ciblés des 19 PDF. **Ne pas scraper largement sans re-vérifier robots/conditions d'utilisation.** |
| **Métadonnées** | 19/19 sur tous les champs requis : `url_source`→`url_pdf` (+`url_page`), `hash_sha256`→`sha256`, `notes`→`note_manifeste`+`warnings` ; dates ISO, `texte_extractible` booléen, provenance HTTP vérifiée 19/19, SHA-256 local recalculé identique 19/19 |
| **PII — scan regex (212 pages)** | **0** téléphone, IBAN/RIB, carte bancaire, passeport/identifiant, adresse postale, personne privée (titre + nom). **3 emails** : boîte fonctionnelle BCT publiée aux articles 57/59 de `bct_2021_03` (déclarations des intermédiaires agréés) — pas une donnée privée |
| **Noms de personnes** | Uniquement des **officiels publics en exercice** signant des textes officiels publiés : le Gouverneur (16 pages) et un prédécesseur (1 page en 2017). Données professionnelles publiques, proportionnées — pas d'anonymisation requise pour ce corpus public |
| **Secrets** | 4 occurrences normatives (« secret professionnel », « mot de passe » comme facteur d'authentification) — **aucune valeur secrète**. Les seuils présents dans les textes sont publiés par la BCT |
| **Logs & entraînement** | Le parser ne journalise que des comptes (doc/pages/caractères), jamais le texte des pages ; **aucun ré-entraînement** — modèles pré-entraînés uniquement (bge-m3, qwen3.5:9b) |
| **Biais de représentation** | Source unique = le régulateur BCT : pas de diversité d'opinions ni de sources concurrentes. Limite documentée ; le frontend affiche le badge/disclaimer « outil pédagogique — pas un avis juridique » |

> [!IMPORTANT]
> **Portée transposable à d'autres données** : ce verdict « conforme » vaut pour des documents **publics officiels** publiés par leur émetteur. Tout autre type de donnée (dépôt utilisateur, source tierce, document interne) repart de zéro : licence/source documentée + URL et hash, robots/ToS ou dépôt manuel, scan PII/secrets **avant** chunking avec blocage ou rédaction en cas de détection, et métadonnées complètes — sinon rejet. Le scan est rejoué sur les chunks par le chunker (politique `warn` corpus audité, `block` pour tout dépôt utilisateur — voir `/ingest`).

---

## ⚠️ Limites et vigilance

- **Langue** : corpus 100 % FR — assumé pour des questions en français ; toute extension EN/AR devra repasser le gate complet.
- **Types** : pas d'instruction/note confirmée à ce jour ; les 2 décisions sont des décisions de la commission d'agréments (JORT hébergé BCT), pas des décisions de politique monétaire.
- **Redondance** : 4 versions annuelles du même objet prudentiel — leur poids est dosé dans le jeu de test et elles servent de questions temporelles.
- **Ajout futur** : tout nouveau document impose de **relancer ce process complet** (téléchargement → audit page 1 → gate → rapport relu) avant ingestion/indexation. Le corpus ci-dessus est figé tant que ce nouveau gate n'est pas vert.

---

<p align="center">
  ← Retour au <a href="../README.md">README racine</a> • Rapport détaillé : <a href="raw/validation_report.md"><code>raw/validation_report.md</code></a>
</p>
