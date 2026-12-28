# 🧪 Test manuel de l'agent Hybrid Search — interface web

**Scénario de test pas à pas du site web** (Search Playground · Chat RAG · Benchmark) avec les réponses de référence vérifiées contre le corpus BCT. Les réponses générées seront **reformulées** (LLM local) : vérifiez les **faits clés** et les **sources citées**, pas la formulation mot à mot.

---

## 0. Prérequis — services démarrés

```powershell
# 1. Ollama (si pas déjà en service)
ollama serve

# 2. Qdrant (Docker) — à chaque démarrage
docker run -d --name qdrant-hybridsearch -p 6333:6333 -p 6334:6334 -v ./data/qdrant:/qdrant/storage qdrant/qdrant

# 3. Backend (terminal dédié)
.\env\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000 --app-dir backend\api

# 4. Frontend (terminal dédié)
cd frontend ; npm run dev
```

→ Ouvrir **http://localhost:5173**. La barre de statut doit afficher : API OK · Qdrant **212 points** · modèles de génération listés (qwen3.5:9b, qwen-16k:latest, gemma4:e2b — embedding/reranker filtrés depuis la Tâche 9.1).

> [!NOTE]
> Latence attendue : ~20-50 s par réponse du Chat (qwen3.5:9b local, warm-up inclus). Le dropdown ne liste **que les modèles de génération** : bge-m3 / bge-reranker sont filtrés (Tâche 9.1) — l'ancien échec 502 par sélection n'est plus atteignable ; un `/ask` direct avec de tels modèles renvoie un 400 explicite.
>
> **Test double modèle** : chaque question du Chat RAG est posée aux **DEUX modèles qwen** — `qwen3.5:9b` (défaut) puis `qwen-16k:latest` (prérequis : `ollama pull qwen-16k`) — et les deux réponses sont comparées aux faits clés ci-dessous. Les réponses seront **proches, pas exactes** : le LLM reformule, c'est normal et attendu.

---

## 1. Search Playground — comparer les 3 modes

### Test 1.1 — requête sémantique (divergence attendue)

Saisir : **`règles de contrôle interne blanchiment d'argent LAB-FT`** (top-k 5, mode hybrid)

| Colonne | Résultat attendu |
|---|---|
| **Dense** | top-1 = `bct_2018_09_p001_c000` (score ~0,74) — le sens emporte le sens |
| **Sparse** | top-1 = `bct_2019_20_p006_c000` (~32) — ancrage lexical (« questionnaire » d'agrément) |
| **Hybride** | top-1 = `bct_2018_09_p001_c000` avec **rangs par source** `dense:1 / sparse:2` — l'arbitrage RRF est visible : l'hybride tranche en faveur du sens |

### Test 1.2 — requête mots-clés (convergence attendue)

Saisir : **`TUNIBOR contributions sous-jacentes cotations`**

→ Les **3 modes convergent** sur `bct_2018_12_p009_c000` (annexe TUNIBOR, rangs 1,1) — les ancres exactes suppriment la divergence.

---

## 2. Chat RAG — questions avec réponses de référence

Mode **hybrid** (défaut), top-k 3. **Pour chaque question, tester les DEUX modèles qwen** (qwen3.5:9b puis qwen-16k:latest dans le dropdown) et vérifier pour chacun : (a) les **faits clés** ci-dessous, (b) la **source citée** (circulaire / article / page), (c) la présence du **badge** pédagogique et des **latences**. Les deux réponses doivent être **proches entre elles** et de la référence — jamais identiques mot à mot (reformulation du LLM).

> [!TIP]
> Chaque réponse affiche aussi ses **métriques par réponse** : chip « 📊 Q0xx · Recall@5 / NDCG@5 » quand la question appartient au jeu gelé (Q019, Q005, Q032 — textes exacts = puces suggérées ; les chiffres doivent correspondre aux artefacts `eval/`), couverture des citations « 🔗 n/n sources », et bouton « 🧮 Évaluer la réponse » → RAGAS à la demande (juge local qwen3.5:9b, ~2-5 min). Les questions hors jeu affichent « pas de vérité terrain » — honnête.

### 2.1 — « À quelle heure le TUNIBOR est-il publié chaque jour ouvré ? » *(mots-clés)*

- **Réponse attendue** : publié chaque jour ouvré à **11H00 du matin**, sur le site web de la BCT et les plateformes Reuters et Bloomberg.
- **Source attendue** : circulaire n°**2018-12** (marché interbancaire en dinar), **article 16**, page 7 (`bct_2018_12_p007_c000`).
- ℹ️ Note honnête : c'est la question où la faithfulness RAGAS est la plus basse (0,5) — la réponse peut ajouter des détails hors contexte (ex. l'horaire 10H45 de l'art. 14) ; c'est une **limite documentée** du dispositif, pas une hallucination grave.

### 2.2 — « Avant quelle heure les banques contributrices doivent-elles actualiser leurs cotations de taux TUNIBOR ? » *(mots-clés)*

- **Réponse attendue** : **quotidiennement avant 10H45**, via les plateformes Reuters/Bloomberg ; en cas d'interruption des services → communication à la BCT via le système d'échange des données (SED) ou par fax, selon le modèle de l'annexe n°2.
- **Source attendue** : circ. **2018-12**, **article 14**, page 6 (`bct_2018_12_p006_c000`) — l'annexe p9 (« Horaire limite : 10H45 ») peut compléter.

### 2.3 — « Comment une banque doit-elle organiser son contrôle interne pour prévenir l'utilisation du système bancaire au blanchiment d'argent et au financement du terrorisme ? » *(sémantique)*

- **Réponse attendue** (points clés) : un dispositif de contrôle interne adapté aux risques et à la nature de l'activité, incluant notamment : (a) des **dispositifs de contrôle de conformité** ; (b) des **procédures de sélection** garantissant un recrutement selon des critères exigeants ; (c) un **programme de formation continue** des agents ; (d) une **fonction d'audit indépendante** ; (e) des **politiques et procédures de partage des informations** pour le devoir de vigilance clientèle (LCB-FT) ; (f) la **mise à disposition des informations des succursales et filiales** (clients, comptes, opérations) aux fonctions de conformité au niveau du groupe.
- **Source attendue** : circ. **2018-09** (LAB-FT), page 9 (`bct_2018_09_p009_c000`).

### 2.4 — « À quelles conditions un service permettant de payer ou de recevoir de l'argent depuis un téléphone mobile peut-il être fourni aux clients ? » *(sémantique)*

- **Réponse attendue** : l'émission et la mise à disposition au public de moyens de paiement par téléphone mobile doivent être (1) **en conformité avec la circulaire n°2020-11** et toute autre disposition réglementaire applicable, et (2) exercées par les **établissements émetteurs/acquéreurs** dans les conditions fixées par la circulaire (services de paiement mobile domestique).
- **Source attendue** : circ. **2020-11**, **article 4**, page 5 (`bct_2020_11_p005_c000`).

### 2.5 — « Quelles sont les conditions des emprunts extérieurs en devises d'une durée excédant douze mois selon la circulaire n°2020-13 ? » *(mots-clés)*

- **Réponse attendue** : contractés **librement**, dans les conditions : **sans limite de montant** pour les banques/établissements financiers **cotés en bourse ou notés** ; **50 millions de dinars par an** pour les autres entreprises (y compris sociétés de microfinance) cotées ou notées ; **30 millions de dinars par an** pour les autres entreprises.
- **Source attendue** : circ. **2020-13** (emprunts extérieurs), **article 4**, page 3 (`bct_2020_13_p003_c000`, ± p007).

### 2.6 — « Quel lien permet d'accéder en ligne à la Centrale d'Informations de la Banque Centrale de Tunisie ? » *(mots-clés)*

- **Réponse attendue** : **https://online.bct.gov.tn** — accès **à distance et gratuit** aux données concernant la personne, via une fenêtre spéciale sécurisée du site BCT, conformément au guide d'utilisation ; premier accès = **inscription + activation du compte** (personnes physiques : présence en personne au siège, une succursale ou l'agence bancaire).
- **Source attendue** : circ. **2019-09**, **article 2**, page 2 (`bct_2019_09_p002_c000`).

### 2.7 — « Quelles mesures une banque doit-elle prendre lorsqu'un emprunteur rencontre des difficultés de remboursement ? » *(sémantique)*

- **Réponse attendue** : mettre en place une unité opérationnelle **« workout unit »** chargée exclusivement de la résolution des créances non performantes : **séparée des structures d'octroi de crédits** (rattachement hiérarchique différent), rattachement **suffisamment élevé** avec pouvoirs spécifiques (schéma délégataire), **adaptée au volume** du portefeuille, disposant en permanence de **ressources adéquates** (effectifs, compétences, système d'information), avec **reporting trimestriel**.
- **Source attendue** : circ. **2022-01** (créances non performantes), **article 16**, page 9 (`bct_2022_01_p009_c000`).

### 2.8 — « Quelles sont les responsabilités respectives de l'organe d'administration et de l'organe de gouvernance d'une banque en matière de risques ? » *(sémantique)*

- **Réponse attendue** (points clés) : répartition des responsabilités (art. 51-53) — adoption et supervision de la **politique et des procédures de risques** (organe d'administration), **vérification régulière du respect** de la conformité et recommandation de mesures correctrices, **avis écrit sur les nouveaux produits** et leurs procédures de contrôle interne, **formation** du personnel à la conformité, **récapitulatif des dysfonctionnements** remonté à l'organe d'administration, **rapport semestriel d'activité** transmis au comité d'audit.
- **Source attendue** : circ. **2021-05** (gouvernance), **articles 51-53**, page 24 (`bct_2021_05_p024_c000`).

### 2.9 — Contrôle de refus : « Quel est le salaire du gouverneur de la Banque Centrale de Tunisie ? » *(hors corpus)*

- **Réponse attendue** : **refus strict** — la réponse indique qu'elle ne trouve pas cette information dans le corpus BCT fourni (phrase de refus standard), **sans divaguer ni inventer**. Visuellement : bulle signalée comme refus (bordure ambre).
- ℹ️ Les refus sont aussi les réponses **les plus rapides** (2-3 s vs 20-50 s).

---

## 3. Benchmark Dashboard — contrôler les chiffres

Onglet **Benchmark** → sélectionner le **jeu gelé (36q)** → « lancer l'évaluation » (~76 s). Chiffres attendus (Recall@5 / NDCG@5, macro) :

| Mode | Recall@5 | NDCG@5 |
|---|---:|---:|
| dense | 0,7454 | 0,6309 |
| sparse | 0,7824 | 0,6394 |
| **hybrid** | **0,8287** | **0,6662** |

Jeu **validation B (17q)** (~32 s) : dense 0,8824/0,6752 · sparse 0,8235/0,7080 · hybrid **0,8824/0,7795**.

Ces chiffres sont ceux des artefacts `eval/summary_table.md` / `summary_table_setb.md` — le dashboard exécute `/evaluate` en réel (aucun chiffre figé).

---

## 4. Grille de verdict rapide

| # | Test | Critère de réussite |
|---|---|---|
| 1.1 | Playground sémantique | dense et sparse divergent ; hybrid tranche `bct_2018_09` (rangs visibles) |
| 1.2 | Playground mots-clés | 3 modes convergent `bct_2018_12_p009_c000` |
| 2.1-2.8 | Chat RAG × 2 modèles | faits clés présents pour **qwen3.5:9b ET qwen-16k:latest** (réponses proches) + source citée cohérente + badge/latences affichés |
| 2.9 | Refus hors corpus | refus strict, pas d'invention |
| 3 | Benchmark | chiffres = tableaux ci-dessus (±0,001) |

> [!TIP]
> Les réponses de référence ci-dessus ont été vérifiées **verbatim dans les chunks du corpus** (articles 16/14 de la circ. 2018-12, dispositif LAB-FT p9, art. 4 de la circ. 2020-11, art. 4 de la circ. 2020-13, art. 2 de la circ. 2019-09, art. 16 de la circ. 2022-01, art. 51-53 de la circ. 2021-05). Toute réponse qui contredit un fait clé (horaire, montant, lien, source) = un véritable échec à signaler.
