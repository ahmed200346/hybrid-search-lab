# Validation Report — Corpus BCT

_Généré par `backend/ingestion/validate_corpus.py`_

## Résumé exécutif

- Documents analysés : **19** (manifestes d'entrée : `b.jsonl, b2.jsonl`)
- Retenus (`ACCEPTED` / `ACCEPTED_WITH_WARNINGS`) : **19**
- En attente (`A_VERIFIER`) : **0** | Rejetés (`REJECTED`) : **0**
- Pages totales (retenus) : **212**
- Années couvertes (9) : 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025
- Thèmes (13) : `risques_engagements` (4), `agrements` (2), `tarification_services` (2), `change` (2), `conformite_labft` (1), `marche_interbancaire` (1), `etablissements_paiement` (1), `centrale_information` (1), `paiement_mobile` (1), `microfinance` (1), `gouvernance` (1), `creances_non_performantes` (1), `chèques` (1)
- Thème dominant : **21%** des retenus (seuil §5 : ≤ 70 %)
- Langue : 100% `fr`
- Whitelist §1 (`url_pdf`) : **19/19** `www.bct.gov.tn` | HTTP re-vérifié SHA-256 identique : **19/19**

## Tableau de validation

| doc_id | fichier | type | numéro | date | pages | avg chars | texte_extractible | thème | statut | remarques |
|---|---|---|---|---|---|---|---|---|---|---|
| bct_2017_01 | DECISION_20170412_fr.pdf | décision | 2017-01 | 2017-04-12 | 2 | 3850.0 | True | agrements | **ACCEPTED** | — |
| bct_2018_09 | Cir_2018_09_fr.pdf | circulaire | 2018-09 | 2018-10-18 | 17 | 1896.1 | True | conformite_labft | **ACCEPTED** | — |
| bct_2018_12 | Cir_2018_12_fr.pdf | circulaire | 2018-12 | 2018-11-28 | 9 | 1863.0 | True | marche_interbancaire | **ACCEPTED** | — |
| bct_2018_61 | bct_2018_61.pdf | circulaire | 2018-61 | 2018-12-31 | 18 | 1631.6 | True | etablissements_paiement | **ACCEPTED_WITH_WARNINGS** | manifeste_numero_a_verifier_corrige_par_pdf:2018-61, manifeste_date_a_verifier_corrige_par_pdf:2018-12-31, manifeste_titre_non_retrouve_pdf:0.50, doc_id_manifeste_corrige:bct_2018_16->bct_2018_61, theme_manifeste_corrige_par_pdf:KYC / identification client->etablissements_paiement |
| bct_2019_09 | Cir_2019_09_fr.pdf | circulaire | 2019-09 | 2019-10-14 | 7 | 1230.0 | True | centrale_information | **ACCEPTED** | — |
| bct_2019_20 | DECISION_2019_20_fr.pdf | décision | 2019-20 | 2019-11-19 | 8 | 2667.4 | True | agrements | **ACCEPTED** | — |
| bct_2020_05 | Cir_2020_05_fr.pdf | circulaire | 2020-05 | 2020-03-19 | 2 | 1429.0 | True | tarification_services | **ACCEPTED** | — |
| bct_2020_11 | Cir_2020_11_fr.pdf | circulaire | 2020-11 | 2020-05-18 | 18 | 1759.0 | True | paiement_mobile | **ACCEPTED** | — |
| bct_2020_13 | Cir_2020_13_fr.pdf | circulaire | 2020-13 | 2020-06-02 | 7 | 1413.1 | True | microfinance | **ACCEPTED** | — |
| bct_2021_01 | Cir_2021_01_fr.pdf | circulaire | 2021-01 | 2021-01-11 | 6 | 1486.0 | True | risques_engagements | **ACCEPTED_WITH_WARNINGS** | objet_similaire:bct_2022_02, objet_similaire:bct_2023_02, objet_similaire:bct_2024_01 |
| bct_2021_03 | Cir_2021_03_fr.pdf | circulaire | 2021-03 | 2021-05-31 | 24 | 1597.9 | True | change | **ACCEPTED** | — |
| bct_2021_05 | Cir_2021_05_fr.pdf | circulaire | 2021-05 | 2021-08-19 | 37 | 2056.6 | True | gouvernance | **ACCEPTED_WITH_WARNINGS** | pages_hors_cible_30:37 |
| bct_2022_01 | Cir_2022_01_fr.pdf | circulaire | 2022-01 | 2022-03-01 | 11 | 1877.8 | True | creances_non_performantes | **ACCEPTED** | — |
| bct_2022_02 | Cir_2022_02_fr.pdf | circulaire | 2022-02 | 2022-03-04 | 6 | 1367.5 | True | risques_engagements | **ACCEPTED_WITH_WARNINGS** | manifeste_numero_a_verifier_corrige_par_pdf:2022-02, manifeste_date_a_verifier_corrige_par_pdf:2022-03-04, manifeste_titre_non_retrouve_pdf:0.00, theme_manifeste_corrige_par_pdf:gouvernance (probable, non confirmé)->risques_engagements, objet_similaire:bct_2021_01, objet_similaire:bct_2023_02, objet_similaire:bct_2024_01 |
| bct_2023_02 | Cir_2023_02_fr.pdf | circulaire | 2023-02 | 2023-02-24 | 6 | 1366.0 | True | risques_engagements | **ACCEPTED_WITH_WARNINGS** | objet_similaire:bct_2021_01, objet_similaire:bct_2022_02, objet_similaire:bct_2024_01 |
| bct_2024_01 | Cir_2024_01_fr.pdf | circulaire | 2024-01 | 2024-01-19 | 6 | 1206.8 | True | risques_engagements | **ACCEPTED_WITH_WARNINGS** | objet_similaire:bct_2021_01, objet_similaire:bct_2022_02, objet_similaire:bct_2023_02 |
| bct_2024_02 | Cir_2024_02_fr.pdf | circulaire | 2024-02 | 2024-01-29 | 15 | 1730.9 | True | tarification_services | **ACCEPTED** | — |
| bct_2025_03 | Cir_2025_03_fr.pdf | circulaire | 2025-03 | 2025-01-31 | 9 | 1575.4 | True | chèques | **ACCEPTED** | — |
| bct_2025_12 | Cir_2025_12_fr.pdf | circulaire | 2025-12 | 2025-10-09 | 4 | 1677.5 | True | change | **ACCEPTED** | — |

## Points d'attention

### 🔧 Métadonnées du manifeste corrigées depuis la page 1 du PDF (§4, vérité = PDF)
- `bct_2018_61` (`bct_2018_61.pdf`, manifeste `bct_2018_16`) : manifeste_numero_a_verifier_corrige_par_pdf:2018-61; manifeste_date_a_verifier_corrige_par_pdf:2018-12-31; doc_id_manifeste_corrige:bct_2018_16->bct_2018_61; theme_manifeste_corrige_par_pdf:KYC / identification client->etablissements_paiement
  - titre retenu (objet PDF) : Règles régissant l’activité et le fonctionnement des établissements de paiement | date : 2018-12-31 | thème : etablissements_paiement
- `bct_2022_02` (`Cir_2022_02_fr.pdf`, manifeste `bct_2022_02`) : manifeste_numero_a_verifier_corrige_par_pdf:2022-02; manifeste_date_a_verifier_corrige_par_pdf:2022-03-04; theme_manifeste_corrige_par_pdf:gouvernance (probable, non confirmé)->risques_engagements
  - titre retenu (objet PDF) : Division, couverture des risques et suivi des engagements | date : 2022-03-04 | thème : risques_engagements

### ⚠️ Objets quasi-identiques (versions annuelles successives)
- `bct_2021_01` (Division, couverture des risques et suivi des engagements) ≈ bct_2022_02, bct_2023_02, bct_2024_01
- `bct_2022_02` (Division, couverture des risques et suivi des engagements) ≈ bct_2021_01, bct_2023_02, bct_2024_01
- `bct_2023_02` (Division, couverture des risques et suivi des engagements) ≈ bct_2021_01, bct_2022_02, bct_2024_01
- `bct_2024_01` (Division, couverture des risques et suivi des engagements) ≈ bct_2021_01, bct_2022_02, bct_2023_02

> Ces circulaires annuelles portent sur le même objet (`Division, couverture des risques et suivi des engagements`).
> Elles restent valides (versions distinctes, utiles en questions temporelles) mais réduisent la diversité thématique ; à arbitrer dans le jeu de test.

### Provenance URL (§1 whitelist + §2 HTTP)

- Manifestes initiaux lus : `b.jsonl, b2.jsonl` (19 entrées fusionnées) ; entrées sans PDF local : aucune.
- Hostname `url_pdf` dans la whitelist (`bct.gov.tn` / `iort.gov.tn` / `jort.gov.tn`) : **19/19** ; `url_page` idem : 17/19.
- Re-téléchargement `--check-urls` : HTTP 200 `application/pdf` et SHA-256 distant identique au fichier local pour **19/19** documents → provenance vérifiée, pas seulement whitelistée.
- Les PDF contiennent bien l'en-tête « Banque Centrale de Tunisie », la mention « Le Gouverneur », des numéros de circulaire et des dates cohérents.
- Liens internes officiels trouvés dans certains PDF :
  - `Cir_2019_09_fr.pdf` : https://online.bct.gov.tn/
  - `Cir_2025_12_fr.pdf` : https://exop.bct.gov.tn/
- Cas `bct_2018_61.pdf` : l'URL amont BCT s'appelle encore `Cir_2018_16_fr.pdf` (HTTP 200 vérifié) mais le contenu est la circulaire n°2018-61 du 31/12/2018 → fichier local renommé `bct_2018_61.pdf`, `ancien_nom_fichier` conservé dans `metadata.jsonl`.

## Décision finale

**GATE TECHNIQUE PASSED ✅ — en attente relecture/validation utilisateur (§6)**

- [x] ≥ 10 documents retenus, 0 sans statut, 0 URL hors whitelist acceptée
- [x] `metadata.jsonl` enrichi (pages, chars_moyens_par_page, texte_extractible, sha256, statut, provenance)
- [ ] Rapport relu et validé par l'utilisateur avant ingestion
