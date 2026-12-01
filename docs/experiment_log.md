# Journal d'expériences et de décisions

Ce journal trace, dans l'ordre chronologique, chaque décision, expérience et résultat réellement obtenu.
Les résultats ne sont jamais recopiés de mémoire : ils proviennent des sorties enregistrées (`results/`) ou des commandes exécutées.

## Modèle d'entrée

```
## AAAA-MM-JJ — [ID] Titre
- Phase / étape :
- Objectif :
- Environnement : local CPU / Colab (GPU : ...), versions
- Commit Git :
- Configuration : (fichier de configuration, graine(s))
- Résultats (validation) :
- Observations :
- Décisions / suites :
```

---

## 2026-11-30 — Cadrage du projet

- Problématique, questions de recherche RQ1–RQ5 et plan en 13 phases (0 à 12) définis.
- Dataset retenu : UCI HAR, fichiers Inertial Signals. Vue 1 : `total_acc`, vue 2 : `body_gyro`. `body_acc` réservé à une expérience complémentaire.

## 2026-12-01 — Phase 0.1 : diagnostic matériel

- **Local :** Intel Core i5-1135G7 (4 cœurs / 8 threads), 15,7 Go de RAM (1,6 Go libres au moment de la mesure), GPU intégré Intel Iris Xe (pas de CUDA), 30,2 Go libres sur `C:`. Python 3.10, 3.11 et 3.12 disponibles ; Git 2.40.0.
- **Google Colab :** Tesla T4 (15,6 Go de VRAM), 2 threads CPU, 13,6 Go de RAM, 120,8 Go de disque, Python 3.13.16, torch 2.14.1+cu130.
- **Décision :** développement, tests et EDA en local (CPU) ; entraînements sur Colab (GPU). Code transmis à Colab via un dépôt GitHub privé (option A, à créer plus tard avec autorisation) ; données et résultats persistants sur Google Drive.

## 2026-12-01 — Phase 0.2 : environnement local

- `.venv` en Python 3.12.5. Versions épinglées identiques à Colab : numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, matplotlib 3.10.0, seaborn 0.13.2, torch 2.14.1 (build `+cpu` en local).
- Outils de développement : jupyterlab 4.6.6, ipykernel 7.4.0, pytest 9.2.0.
- Vérifications : `pip check` sans incompatibilité ; test Conv1d sur un faux batch (64, 3, 128) → (64, 16, 128), gradient calculé.
- Écart documenté : Python 3.12 en local, 3.13 sur Colab.

## 2026-12-01 — Phase 0.3 : structure du projet

- Arborescence créée : `data/raw`, `data/processed`, `docs`, `notebooks`, `results/{figures,tables,runs}`, `src/multiview_har`, `tests`.
- Fichiers créés : `.gitignore`, `pyproject.toml`, `CLAUDE.md`, `README.md`, `docs/protocol.md` (version initiale, hypothèses H1–H5), `docs/experiment_log.md`, `src/multiview_har/__init__.py`, `tests/test_environment.py`.
- Package installé en mode éditable (`pip install -e . --no-deps`).
- Tests : 8/8 réussis (`pytest -v`) — package importable, 6 versions installées conformes à `requirements.txt`.
- Dépôt Git local initialisé (branche `main`), sans dépôt distant.

## 2026-12-01 — Phase 0.3 (complément) : étude du regroupement des variables

- **Décision :** extension de la problématique à la répartition des variables entre les vues. Ajout de RQ6, RQ7 et des hypothèses H6, H7 dans `docs/protocol.md` (rédigées avant toute exploration des données). Dataset, architectures CNN 1D / LSTM et trois stratégies de fusion inchangés.
- **Espace étudié :** les 10 partitions distinctes des six variables en deux vues de trois — P01 (naturelle, par capteur) et P02–P10 (mixtes, échange d'un axe accéléromètre avec un axe gyroscope). Énumération vérifiée par script (`itertools.combinations`) : 20 sous-ensembles de 3 variables, 10 partitions distinctes, table du protocole identique à l'énumération exhaustive.
- **Regroupement guidé :** score de cohésion = somme des $|\rho|$ de Pearson à l'intérieur des vues, calculé sur les participants du train uniquement ; partition sélectionnée par recherche exhaustive. Variantes exploratoires fixées à la fin de la Phase 2.
- **Architecture VGS :** encodeurs spécifiques à chaque vue (même architecture, poids distincts) → concaténation des représentations temporelles → encodeur partagé → classifieur ; variantes CNN 1D et LSTM. Nombre de paramètres identique pour les 10 partitions. Interprétation de l'« encodeur partagé » à confirmer.
- **Analyse exploratoire proposée :** partitions à axes alignés (P02, P06, P10), qui regroupent une vitesse angulaire avec les deux axes d'accélération dont elle fait varier la composante de gravité.
- **Plan :** nouvelle Phase 10 (VGS) ; benchmark → Phase 11, analyse → Phase 12, documentation → Phase 13 (14 phases au total, de 0 à 13).
- **Budget prévu :** 60 entraînements supplémentaires (10 partitions × 3 graines × 2 architectures). Durées à mesurer pendant le pilote ; priorité à VGS-CNN si nécessaire.
- **Points ouverts :** normalisation (Phase 3) ; mesure statistique définitive (fin de Phase 2) ; politique d'hyperparamètres de la VGS (Phase 10, après le pilote).

## 2026-12-01 — Phase 0.3 : validation

- **Architecture VGS :** interprétation A retenue comme choix méthodologique du projet — encodeurs spécifiques à chaque vue, concaténation des représentations temporelles, encodeur commun, classifieur. La variante à poids partagés n'est pas retenue.
- **Validés :** les 10 partitions P01–P10, les variantes VGS-CNN et VGS-LSTM, l'étude des corrélations entre variables.
- **Analyse statistique de la VGS :** si les mêmes graines sont utilisées pour toutes les partitions, les runs sont appariés par graine ; un test pour mesures appariées (Friedman) sera comparé à Kruskal–Wallis avant toute évaluation sur le test.
- **Budget :** le nombre d'entraînements pourra être ajusté après la campagne pilote.

## 2026-12-01 — Phase 0.3 : fichiers exclus du versionnement

- Les fichiers personnels de l'assistant de code (`CLAUDE.md`, `CLAUDE.local.md`, dossier `.claude/`) sont conservés en local et exclus de Git.
- Motifs d'exclusion des secrets complétés (`.env`, `.env.*`, `*.pem`, `*.key`, `credentials*.json`, `secrets/`) ainsi que des configurations personnelles d'éditeur.
- Exclusions vérifiées avec `git check-ignore` avant le premier commit.
