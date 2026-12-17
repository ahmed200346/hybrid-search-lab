# 📊 Rapport d'analyse — HybridSearch Lab

<p align="center">
  <b>Interprétation des résultats par catégorie (sémantique / mots-clés) — retrieval gelé, validation indépendante et génération RAGAS croisés.</b>
</p>

<p align="center">
  <i>Toutes les valeurs proviennent des artefacts du repo (aucun chiffre inventé) · Jeu gelé <code>eval/v1.2</code> intact (hash <code>48a70548…</code>).</i>
</p>

---

## 🎯 Objet et méthode

Ce rapport interprète les résultats du projet **par catégorie de question** (sémantique vs mots-clés), en croisant trois couches d'évaluation indépendantes :

| Couche | Artefact source | Ce qu'elle mesure |
|---|---|---|
| **Retrieval — jeu gelé A** (36q) | `eval/summary_table.md` + `statistical_tests.json` | Recall@5 / NDCG@5 (k=5 figé par le protocole), IC 95 % bootstrap seed 42, Wilcoxon paired |
| **Retrieval — validation B** (17q) | `eval/summary_table_setb.md` + `statistical_tests.json` | Idem sur le set indépendant (questions générées par LLM depuis des chunks tirés au sort, seed 42 — anti-biais-créateur) |
| **Génération — RAGAS** (10q subset) | `eval/ragas_report.json` / `.md` | Faithfulness + answer-relevancy, judge **qwen3:8b local** (LLM-as-judge), mode hybrid top-3 |

S'y ajoutent les verdicts manuels de la **validation de fidélité RAG** (4/5 fidèles, 2/2 refus) et le diagnostic de l'**étude du chunking** (hypothèse réfutée par la mesure). Les moyennes RAGAS par catégorie sont calculées sur le subset stratifié 5+5 ; la faithfulness sémantique porte sur **4 questions scorées** (une question en NaN ragas consignée honnêtement, exclue — pas de moyenne sur NaN).

---

## 🧭 Catégorie « sémantique » — la conclusion la plus stable du projet

### Retrieval

| Set | Mode | Recall@5 | NDCG@5 |
|---|---|---:|---:|
| A gelé (36q) | dense | 0,713 | 0,573 |
| | sparse | 0,648 | 0,541 |
| | **hybrid** | **0,741** | **0,604** |
| B validation (17q) | dense | 1,000 | 0,831 |
| | sparse | 1,000 | 0,805 |
| | **hybrid** | 1,000 | **0,883** |

- **Classement identique sur les deux jeux : hybrid ≥ dense > sparse** (NDCG). C'est la conclusion la plus robuste du projet — elle survit au set indépendant.
- En B, le Recall@5 est au **plafond (1,000 pour les 3 modes)** : les questions B ont une réponse chunk-unique par construction → le **NDCG est la métrique discriminante** sur ce set (le classement sémantique se lit sur l'ordre, pas sur la présence).
- Lecture mécanique : une question reformulée sans ancre exacte (« difficultés de remboursement », « organisation du contrôle interne ») est portée par le **sens** (dense bge-m3) ; le sparse ajoute les ancres résiduelles (numéros de circulaire présents dans le texte) ; la fusion RRF récompense les chunks présents dans **les deux** listes (d'où l'efficacité du pool profond `max(10, 4×top_k)`).

### Génération (RAGAS, judge qwen3:8b local)

| Métrique | Moyenne | Détail |
|---|---:|---|
| Faithfulness | **0,977** (n=4 scorées) | 0,909 · 1,000 · 1,000 · 1,000 — quasi-ancrage parfait |
| Answer-relevancy | 0,839 (n=5) | étendue 0,701-0,930 |

Quand le bon chunk est dans le top-3, le **prompt RAG strict ancre réellement la réponse** dans le contexte — cohérent avec la validation de fidélité manuelle (4/5 fidèles, 2/2 refus verbatim hors corpus).

---

## 🔑 Catégorie « mots-clés » — la catégorie honnêtement difficile

### Retrieval : un classement instable selon le jeu

| Set | Mode | Recall@5 | NDCG@5 |
|---|---|---:|---:|
| A gelé (36q) | dense | 0,778 | 0,689 |
| | **sparse** | **0,917** | **0,738** |
| | hybrid | 0,917 | 0,729 |
| B validation (17q) | dense | **0,750** | 0,500 |
| | sparse | 0,625 | 0,599 |
| | **hybrid** | **0,750** | **0,664** |

- En A, les ancres exactes (n° de circulaire, « TUNIBOR », horaires) favorisent le lexical : **sparse meilleur** (NDCG 0,738 vs hybrid 0,729, R@5 à égalité 0,917).
- En B, la keyword devient le **point faible commun aux 3 modes** (R@5 0,625-0,750 ; NDCG 0,500-0,664) et l'avantage sparse **s'inverse** (0,599 < hybrid 0,664).
- **Conclusion publiée as-is : « sparse meilleur sur keyword » ne généralise pas entre jeux** — classement keyword instable. Cohérent avec le trou de retrieval observé sur une question nommant explicitement un document (corrigé côté pool de fusion).

### Génération (RAGAS) : la faiblesse du retrieval se propage

| Métrique | Moyenne | Détail |
|---|---:|---|
| Faithfulness | **0,742** (n=5) | 0,500 · 0,667 · 0,833 · 0,875 · 0,833 |
| Answer-relevancy | 0,758 (n=5) | étendue 0,634-0,912 |

La faithfulness keyword (0,742) est **très en dessous** de la sémantique (0,977). Les deux plus faibles sont des questions d'horaires TUNIBOR (0,5 et 0,667) : la réponse contient des détails **non ancrés dans le contexte top-3 récupéré** (le juge décompose la réponse en affirmations et marque celles sans support).

> [!IMPORTANT]
> **Lecture croisée (la plus intéressante du rapport)** : la faiblesse keyword apparaît à **trois couches indépendantes** — (1) retrieval B (NDCG 0,50-0,66), (2) génération RAGAS (faithfulness 0,74 vs 0,98), (3) diagnostic de l'étude du chunking : les 10 échecs hybrid du jeu gelé sont **10/10 near-misses** (bon document, mauvaise page), 0 far-miss. Le mécanisme est cohérent : le bon **document** est retrouvé (les ancres lexicales marchent), mais la bonne **page** ne l'est pas toujours → le contexte top-3 ne contient pas le détail exact (horaire, montant) → le modèle ajoute un détail hors contexte → le juge faithfulness le signale. Le goulot est le **classement inter-pages**, pas le découpage (hypothèse chunking réfutée par la mesure : Δ=+0,0000, 211/212 chunks identiques).

---

## 🌐 Global et significativité statistique

| Set | Mode | Recall@5 (ALL) | NDCG@5 (ALL) | IC 95 % NDCG |
|---|---|---:|---:|---|
| A gelé (36q) | dense | 0,745 | 0,631 | [0,546 ; 0,716] |
| | sparse *(best single)* | 0,782 | 0,639 | [0,557 ; 0,720] |
| | **hybrid** | **0,829** | **0,666** | [0,596 ; 0,736] |
| B validation (17q) | dense | 0,882 | 0,675 | [0,524 ; 0,798] |
| | sparse *(best single)* | 0,824 | 0,708 | [0,580 ; 0,822] |
| | **hybrid** | **0,882** | **0,780** | [0,667 ; 0,876] |

**Wilcoxon signed-rank (paired par question, α=0,05) :**

| Comparaison | A (n=36) R@5 / NDCG | B (n=17) R@5 / NDCG |
|---|---|---|
| hybrid vs dense | p=0,1875 / p=0,5485 — non sig. | p=1,0 / **p=0,0058 ✅ sig.** |
| hybrid vs sparse *(best single)* | p=0,3739 / p=0,4684 — non sig. | p=0,3173 / p=0,1520 — non sig. |

Lecture honnête :

1. **Hybrid = meilleur estimateur GLOBAL sur les deux jeux** (NDCG ALL 0,666 en A, 0,780 en B) — conclusion centrale robuste, pas un artefact du jeu A.
2. **Mais sur A l'avantage n'est PAS significatif** (p ≥ 0,19) : n=36 questions ne tranche pas au seuil 0,05. **Seul test significatif du projet : B, NDCG, hybrid vs dense, p=0,0058** — l'apport de la fusion se voit surtout face au dense seul, sur le set indépendant.
3. Nuance importante : **best single (NDCG ALL) = sparse sur les deux jeux** (0,639 / 0,708) — le meilleur mode *simple* n'est pas le dense ; la fusion dépasse néanmoins les deux simples sur le NDCG ALL des deux jeux.
4. Valeurs absolues **non comparables entre A et B** (constructions de questions différentes : B = réponse chunk-unique) — seuls les **classements** le sont.

---

## ⚖️ Limites (spécifiques à cette analyse)

Résumé du tableau « Limites connues » de [`TECHNIQUE.md`](TECHNIQUE.md) :

| Domaine | Limite | Impact sur l'interprétation |
|---|---|---|
| Corpus | **Régulateur unique (BCT)** — 19 documents d'une seule source | Les métriques mesurent l'adéquation question↔textes BCT, **pas la généralité** d'un moteur hybride |
| Puissance statistique | n=36 (A) / n=17 (B) | Avantage hybrid non significatif sur A ; le seul test significatif est sur B — **élargir le jeu de test est le levier n°1** |
| Comparabilité | Valeurs absolues A ≠ B | Seuls les classements sont comparables entre jeux |
| Annotation | Accord inter-annotateurs impossible (lab mono-personne) | Mitigé par triple vérification LLM + relecture humaine + set B généré par LLM (seed 42) ; l'indépendance de B porte sur la **rédaction des questions**, pas l'annotation |
| RAGAS | Subset 10q (coût du juge local) · judge qwen3:8b local · une question en NaN même après retry · génération mesurée **hybrid top-3 uniquement** (pas les 3 modes) | Moyennes par catégorie à lire avec leur n (faithfulness sémantique n=4) ; le NaN est consigné, pas imputé |
| Retrieval | Goulot mesuré = **classement inter-pages** (10/10 near-misses) — hors portée du chunking ; pool/pondération/reranker non explorés au-delà du correctif pool | Les pistes du tableau suivant restent non mesurées |

---

## 🚀 Pistes d'amélioration (classées, contrainte protocole)

| # | Levier | Pourquoi | Contrainte |
|---|---|---|---|
| 1 | **Élargir le jeu de test** (36 → 60+ questions) | Le problème n°1 n'est pas la qualité du système mais la **puissance statistique** (p ≥ 0,19 sur A) — un gel plus large trancherait la significativité | Nouveau gel **avant tout tuning** ; accord requis |
| 2 | **Sweep dev set** (pondérations RRF, k, profondeur du pool) | Goulot inter-pages mesuré → poids dense/sparse mieux calibrés ou pool plus profond | **Dev set uniquement** (5q) — jamais le test gelé ; espérance modeste |
| 3 | **Reranker** (cross-encoder sur le pool élargi) | Reclave le top-K après fusion — cible directement les near-misses inter-pages | Nouveau modèle + latence — hors périmètre actuel |
| 4 | **Subset RAGAS élargi** (10 → 36q) | Moyennes génération plus stables par catégorie | Plusieurs heures de juge local qwen3:8b |

---

## ✅ Conclusion

1. **Sémantique** : hybrid ≥ dense > sparse sur les **deux** jeux (retrieval) + faithfulness 0,977 (génération) — la conclusion la plus stable du projet.
2. **Mots-clés** : catégorie honnêtement difficile — classement retrieval **instable selon le jeu** (sparse meilleur en A, pas en B), et la faiblesse se propage à la génération (faithfulness 0,74) via un mécanisme unique et mesuré : le **classement inter-pages** (10/10 near-misses).
3. **Global** : hybrid = meilleur estimateur sur les deux jeux, mais avantage **non significatif sur A** (n=36) — publié as-is ; seul test significatif : B NDCG hybrid vs dense (p=0,0058). Best single = sparse (NDCG ALL) sur les deux jeux.
4. **Génération** : faithfulness 0,8464 / relevancy 0,7982 (judge local qwen3:8b) — cohérents avec la validation manuelle (4/5) ; le prompt strict ancre les réponses quand le retrieval aide.
5. **Chunking** : hypothèse **réfutée par la mesure** (Δ=+0,0000) — « ne pas ajuster » est un résultat, pas un abandon.

> [!NOTE]
> Ce rapport ne modifie aucun artefact d'évaluation : il interprète. Le jeu gelé `eval/v1.2` (hash `48a70548…`) reste intact ; toute évolution du dispositif passerait par un nouveau gel **avant** toute métrique — règle anti-biais du protocole d'évaluation.

---

## 📎 Sources traçables

`eval/summary_table.md` · `eval/summary_table_setb.md` · `eval/statistical_tests.json` (IC 95 % + Wilcoxon, scipy 1.14.1, seed 42) · `eval/results_detailed.csv` / `results_detailed_setb.csv` (scores par question) · `eval/ragas_report.json` / `.md` (run complet 10/10) · `eval/README.md` (process de gel, set B, étude chunking, RAGAS) · `TECHNIQUE.md` (choix + limites) · READMEs de module. Reproductible : `python backend/evaluation/jalon5_report.py` + `python backend/evaluation/ragas_report.py`.
