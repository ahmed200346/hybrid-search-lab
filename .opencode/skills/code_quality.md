# Code Quality — HybridSearch Lab

**Purpose:** Garantir un niveau de qualité statique minimal sur tout code livré (syntaxe, lint, formatage, typage) — rendre les problèmes visibles **avant** les tests fonctionnels, et consigner le verdict pour chaque tâche.

---

## 1. Quand est-il invoqué ?

- **Toute tâche créant ou modifiant du code** (ou une configuration exécutable) : le skill est exécuté sur les fichiers touchés **avant de cocher** la tâche correspondante dans `@project_tracking`.
- **Fin de chaque phase** : relancé sur **l'ensemble des modules** livrés dans la phase, avant la mise à jour README de fin de phase.

---

## 2. Gates Python

| Contrôle | Commande | Bloque si… |
|----------|----------|------------|
| Syntaxe | `python -m py_compile <fichiers>` | Erreur de syntaxe |
| Lint | `ruff check <fichiers>` | Erreur (les warnings sont consignés dans la note de tâche) |
| Formatage | `black --check <fichiers>` | Fichier à reformatar (correctif : `black <fichiers>`) |
| Typage | `mypy --ignore-missing-imports <fichiers>` | Erreur de type — `--ignore-missing-imports` car certaines tiers n'ont pas de stubs (ex. PyMuPDF) |
| Smoke import | `python -c "import <module>"` depuis la racine du repo | Erreur d'import / dépendance circulaire |

---

## 3. Gates frontend (JS/TS)

| Contrôle | Commande | Bloque si… |
|----------|----------|------------|
| Types stricts + build | `npm run build` (tsc strict + Vite) | Erreur TypeScript |
| Lint | `npm run lint` (oxlint) | Erreur (exit code non nul) |

---

## 4. Verdict attendu par tâche

Consigné dans la note de la tâche `@project_tracking` : **outils exécutés, fichiers couverts, verdict (✅ / ❌ + corrections apportées), dette technique éventuelle** (ex. dette de formatage legacy explicitement journalisée plutôt que corrigée en silence).

> [!IMPORTANT]
> La qualité statique ne remplace **pas** les tests fonctionnels (`@testing_strategy`) : les deux vérifications sont requises quand elles s'appliquent. Inversement, une suite de tests verte n'autorise pas un gate statique en échec.

---

## 5. Configuration appliquée dans le projet

- Outils épinglés dans `requirements.txt` : `ruff 0.8.1` · `black 24.10.0` · `mypy 1.13.0` · `pytest 8.3.4`
- Tests unitaires à services mockés (`httpx.MockTransport`, `TestClient`) — aucune dépendance live Ollama/Qdrant
- Gates verts à chaque clôture de phase (125 tests unitaires au closing du projet)
