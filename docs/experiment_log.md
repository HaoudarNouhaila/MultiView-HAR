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

## 2026-12-01 — Phase 1.1 : téléchargement et vérification du dataset

- **Source officielle :** `https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip` — 61 005 872 octets, signature zip valide.
- **Empreintes SHA-256 :** archive téléchargée `c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031` ; archive interne `UCI HAR Dataset.zip` `2045e435c955214b38145fb5fa00776c72814f01b203fec405152dac7d5bfeb0`.
- **Structure :** archive imbriquée (zip contenant un zip et un fichier `.names`). Contenu inspecté avant extraction (aucun chemin suspect) ; 40 entrées `__MACOSX` non extraites ; 29 fichiers extraits dans `data/raw/UCI HAR Dataset/` (dont un `.DS_Store` sans importance).
- **Vérifié sur les fichiers :** 21 participants en train, 9 en test (2, 4, 9, 10, 12, 13, 18, 20, 24), aucun en commun, 30 au total ; 7 352 + 2 947 = 10 299 fenêtres ; 128 valeurs sur chaque ligne des 18 fichiers de signaux ; labels 1 à 6 ; 561 features par ligne de `X_*`.
- **Distribution des classes (train / test) :** WALKING 1226 / 496, WALKING_UPSTAIRS 1073 / 471, WALKING_DOWNSTAIRS 986 / 420, SITTING 1286 / 491, STANDING 1374 / 532, LAYING 1407 / 537. Fenêtres par participant : 281–409 (train), 288–381 (test).
- **Documenté seulement (README, features_info) :** 50 Hz ; fenêtres de 2,56 s avec 50 % de chevauchement ; unités *g* et rad/s ; filtres médian et Butterworth d'ordre 3 à 20 Hz ; séparation de la gravité par Butterworth à 0,3 Hz (accélération uniquement) ; Samsung Galaxy S II à la taille ; 19–48 ans ; annotation vidéo ; découpage train/test par participant (70 % / 30 % des volontaires).
- **Licence (README du dataset) :** citation obligatoire d'Anguita et al., ESANN 2013 ; usage commercial interdit.
- **Points ouverts :** le README ne précise pas que les axes de l'accéléromètre et du gyroscope partagent le même repère (prérequis de l'analyse des axes alignés) ; vérification empirique proposée en Phase 2 via $\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$. Le README du dataset est encodé en Latin-1.

## 2026-12-01 — Phase 1.2a : module de chargement

- **Branche Git :** `phase-1/data-loading` (créée depuis `main`, commit `b8b8df1`).
- **Fichier créé :** `src/multiview_har/data.py` — constantes du dataset (vues, activités, longueur de fenêtre), `signal_file_path`, `load_signal_file` (`np.loadtxt`), `load_view` (`np.stack(axis=-1)`), `load_labels`, `load_subjects`, `load_split`. Chargement fidèle : float64, labels 1..6, participants 1..30 (conversions réservées à la Phase 3).
- **Résultats (local, CPU) :** train `acc` et `gyro` (7352, 128, 3) float64, 22,6 Mo chacun ; `labels` et `subjects` (7352,) int64 ; test (2947, 128, 3) et (2947,). Durées : 0,20 s pour un fichier, 1,2 s pour tout le train, 0,5 s pour le test.
- **Vérifications :** valeurs parsées identiques au texte brut (ex. `1.0128170e+000` → 1.012817) ; aller-retour `X[:, :, c]` identique au fichier du canal c pour les 6 canaux du train.
- **Observation (une seule fenêtre) :** fenêtre 0 du train = STANDING, participant 1 ; `total_acc` au premier pas ≈ (1,013 ; −0,123 ; 0,103) *g*, norme ≈ 1,025 *g*, compatible avec une posture immobile (gravité ≈ 1 *g*). À examiner systématiquement en Phase 2.

## 2026-12-01 — Phase 1.2b : tests automatiques du chargement

- **Fichier créé :** `tests/test_data.py` — 4 tests unitaires sur fichiers synthétiques (toujours exécutés) et 9 fonctions de test sur les données réelles (17 cas paramétrés, ignorés si le dataset est absent).
- **Calibration du test physique (exploration avant écriture du test) :** gravité = `total_acc − body_acc`. Norme par échantillon : train [0,902 ; 1,109] *g*, médiane 1,026 ; test [0,894 ; 1,091] *g*, médiane 1,027. Variation moyenne entre échantillons consécutifs : gravité 0,0003 *g* contre 0,032 *g* pour `total_acc` (rapport ≈ 0,009).
- **Contrôle négatif (train) :** sur des données volontairement désalignées, le rapport des variations passe à 1,48 (body décalé d'une fenêtre), 1,73 (lignes mélangées) et 1,17 (axes x et y échangés), et 29 % à 41 % des échantillons sortent de l'intervalle [0,85 ; 1,15] *g* (0 % sur les données correctes). Seuils retenus : norme dans [0,85 ; 1,15] *g* et rapport < 0,1.
- **Résultats :** avec le dataset, 21/21 tests de `test_data.py` réussis (7,0 s) ; suite complète 29/29. Sans le dataset (dossier masqué temporairement puis restauré) : 12 réussis, 17 ignorés.
- **Observation :** la norme médiane de la gravité vaut ≈ 1,026 *g* et non 1,000 *g* (écart d'environ 2,6 %, origine non déterminée : calibration du capteur possible). À garder en tête pour l'EDA.
- **Limite :** le test physique vérifie l'alignement entre `total_acc` et `body_acc`, pas entre l'accéléromètre et le gyroscope (piste : relation $\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$ en Phase 2).

## 2026-12-01 — Phase 1.2c : téléchargement reproductible

- **Code ajouté dans `src/multiview_har/data.py` :** constantes `DATASET_URL`, `ARCHIVE_SHA256`, `INNER_ARCHIVE_SHA256` ; fonctions `sha256_of_file` (lecture par blocs de 1 Mio), `verify_sha256`, `safe_extract` (refus des chemins sortant du dossier, `__MACOSX` et `.DS_Store` ignorés), `required_dataset_files` (24 fichiers), `is_dataset_complete`, `_download` (fichier temporaire `.part` puis renommage), `download_uci_har(raw_dir, force, verbose)`. Bibliothèque standard uniquement (`hashlib`, `urllib.request`, `zipfile`, `shutil`).
- **Tests ajoutés :** `tests/test_download.py`, 7 tests sans accès réseau (vecteur de test SHA-256 de « abc », lecture par blocs, empreinte erronée, métadonnées macOS, traversée de chemin `../`, téléchargement corrompu, pipeline complet et idempotence avec l'archive locale via `monkeypatch`). Résultats : 7/7 ; suite complète 36/36.
- **Configuration pytest :** `tmp_path_retention_policy = "failed"` dans `pyproject.toml`, pour ne pas conserver les ~270 Mo extraits par le test de pipeline.
- **Vérification réelle (réseau) :** téléchargement complet dans un dossier temporaire en 26,7 s ; empreintes SHA-256 identiques à celles du 2026-12-01 (Phase 1.1) ; 28 fichiers extraits (le `.DS_Store` de la Phase 1.1 n'est plus extrait) ; `load_split` fonctionne sur le résultat. Second appel : rien n'est retéléchargé (0,2 s). Appel sur `data/raw/` du projet : tout est reconnu comme présent et valide. Dossier temporaire supprimé ensuite.
- **README :** commande de téléchargement ajoutée à l'installation.

## 2026-12-02 — Phase 1.2d : exploration initiale des données (`notebooks/01_data_overview.ipynb`)

- **Objectif :** décrire la structure des tenseurs, la répartition des classes et des participants, le chevauchement des fenêtres et les différences entre activités statiques et dynamiques, avant tout prétraitement.
- **Périmètre :** analyses sur le train officiel ; test consulté uniquement pour des contrôles de structure (formes, participants, effectifs par classe).
- **Environnement :** local CPU, `.venv` Python 3.12.5 (NumPy 2.4.6, pandas 2.2.3, Matplotlib 3.10.0, scikit-learn 1.6.1), kernel Jupyter `multiview-har`.
- **Reproductibilité :** exécution complète de haut en bas (`python -m nbconvert --execute`, kernel `multiview-har`) en 7,8 s, sans erreur ; sorties textuelles identiques à la version enregistrée (hors durée de chargement), figures identiques octet par octet. Les sorties ne contiennent aucun chemin absolu local (cellule 1 : chemins relatifs à la racine du projet).
- **Résultats reproductibles dans le notebook :**
  - Structure : `acc` et `gyro` de forme (7352, 128, 3) en train et (2947, 128, 3) en test ; 21 et 9 participants, disjoints.
  - Classes : ratio d'effectifs max/min de 1,43 (train) et 1,28 (test) ; LAYING majoritaire (19,1 % du train). Les 21 participants du train présentent les 6 activités (36 à 95 fenêtres par couple participant × activité) ; 281 à 409 fenêtres par participant (moyenne 350,1 ; CV 0,10).
  - Chevauchement : 6 752 des 7 351 paires de fenêtres consécutives du train partagent exactement 64 mesures sur les 6 canaux ; aucune paire chevauchante entre participants différents (20 paires) ni lors d'un changement d'activité (259 paires) ; 320 paires consécutives de même participant et de même activité sans chevauchement.
  - Caractéristiques par fenêtre : `acc_norm_std` (écart-type de la norme de `total_acc`), `gyro_norm_mean` (moyenne de la norme de `body_gyro`), `tilt_x` (angle entre l'accélération moyenne et l'axe x).
  - Statique / dynamique : médianes de `acc_norm_std` de 0,003–0,004 *g* (statique) et 0,231–0,395 *g* (dynamique) ; AUC descriptives de 0,99999 (`acc_norm_std`) et 0,99964 (`gyro_norm_mean`). Médiane de `acc_norm_std` plus élevée en dynamique pour 21 participants sur 21 (test du signe exact bilatéral, p = 9,5·10⁻⁷).
  - Postures : médianes de `gyro_norm_mean` de 0,022 à 0,031 rad/s pour SITTING, STANDING et LAYING ; médianes de `tilt_x` de 85,4° (LAYING), 15,0° (SITTING) et 11,9° (STANDING). SITTING / STANDING selon `tilt_x` : AUC 0,582 ; angle supérieur en position assise pour 12 participants sur 21 (p = 0,66).
- **Calculs complémentaires (scripts temporaires non versionnés, à reproduire dans un notebook avant toute décision qui s'y appuierait) :**
  - 600 chaînes de fenêtres chevauchantes dans le train (1 à 29 fenêtres, médiane 12) ; aucune fenêtre du train ne prolonge une fin de chaîne ; origine des ruptures non documentée dans le README. Signal unique estimé à 508 928 mesures (169,6 min), contre 941 056 mesures contenues dans les fenêtres, sous l'hypothèse que les chaînes ne partagent pas de mesures entre elles.
  - Séparation aléatoire 80/20 des fenêtres du train (graine 0) : 95,0 % des fenêtres de validation ont une voisine chevauchante dans l'ensemble d'entraînement et 54,6 % y sont entièrement contenues. Ces chiffres mesurent l'exposition à la fuite ; son effet sur les métriques n'a pas été évalué.
  - Proportion de fenêtres statiques par participant : de 43,2 % à 64,7 %.
  - Fenêtre 88 (WALKING, participant 1) : pics d'autocorrélation de la norme de l'accélération à 0,54 s et 1,10 s.
  - 4 fenêtres statiques dépassent la plus faible valeur dynamique de `acc_norm_std` (maximum 0,162 *g* : fenêtre 70, LAYING, participant 1).
- **Interprétation (hypothèses à confirmer expérimentalement) :** la distinction statique / dynamique semble accessible à partir de caractéristiques simples ; la distinction SITTING / STANDING pourrait constituer la principale difficulté ; `gyro_norm_mean` ne différencie pas les postures, ce qui suggère qu'un modèle fondé sur le seul gyroscope pourrait les confondre (RQ1).
- **Conséquences méthodologiques :** la mesure du chevauchement confirme le choix d'une validation par participant ; analyses statistiques au niveau des participants ou des graines plutôt que des fenêtres. À trancher en Phase 3 : standardisation par canal avec les statistiques d'entraînement, sans centrage par fenêtre susceptible d'effacer l'information d'orientation ; contrôle des proportions de classes de la validation ; pondération éventuelle des classes, décidée sur les effectifs du train.
- **Limites :** exploration conduite sur les 21 participants du train, futurs participants de validation inclus ; AUC descriptives, sans évaluation sur des participants inconnus ; `tilt_x` ne résume qu'une composante de l'orientation de la gravité.

## 2026-12-02 — Phase 1 : clôture

- **Tests :** suite complète 36/36 réussie en 6,1 s (local CPU, dataset présent).
- **README :** statut, vérification empirique du chevauchement, enregistrement du kernel et réexécution des notebooks, tableau d'avancement.
- **Décision :** fusion de `phase-1/data-loading` dans `main` par un commit de fusion (`--no-ff`), afin de conserver dans l'historique les sous-étapes 1.2a à 1.2d et la frontière de la phase. Aucun dépôt distant.

## 2026-12-02 — Phase 2.0 : découpage train / validation par participants

- **Branche Git :** `phase-2/eda`, créée depuis `main` (`e1ada02`).
- **Décision de protocole :** découpage avancé de la Phase 3 au début de la Phase 2, pour qu'aucune statistique de l'analyse exploratoire ne soit calculée sur les participants de validation (protocole, sections 4, 5.3 et 12).
- **Nombre de participants de validation :** 5 sur 21 (24 %). Compromis entre la fiabilité de l'estimation de validation, qui dépend du nombre de personnes et non du nombre de fenêtres corrélées, et le nombre de participants conservés pour l'entraînement (16). Validation croisée par groupes de participants non retenue : elle multiplierait le nombre d'entraînements sur GPU.
- **Règle de sélection (`src/multiview_har/splits.py`) :** énumération des 20 349 ensembles de 5 participants ; distance en variation totale entre la distribution des classes de l'ensemble et celle des 16 autres participants (min 0,0022 ; médiane 0,0224 ; max 0,0891) ; conservation des 10 175 ensembles de distance inférieure ou égale à la médiane ; tirage uniforme avec la graine 0, fixée avant le tirage. La règle combine représentativité et absence de choix manuel des participants.
- **Résultat :** validation = participants 8, 14, 21, 25, 27 (1 797 fenêtres) ; entraînement = 16 participants (5 555 fenêtres) ; distance 0,0198. Proportions de classes (WALKING → LAYING) : validation 0,161 / 0,144 / 0,128 / 0,178 / 0,199 / 0,190 ; entraînement 0,168 / 0,147 / 0,136 / 0,174 / 0,183 / 0,192. Les 6 activités sont présentes en validation ; aucun participant commun avec le test.
- **Tests :** `tests/test_splits.py` (5 tests synthétiques et 1 test de reproduction de la sélection sur les données réelles).

## 2026-12-02 — Phase 2.1 : distributions, échelles et effet participant (`notebooks/02_distributions_and_subjects.ipynb`)

- **Données :** 16 participants d'entraînement (5 555 fenêtres) ; validation exclue ; test non chargé.
- **Modules ajoutés :** `windows.py` (chaînes de fenêtres chevauchantes, segments continus, échantillons uniques), `stats.py` (décomposition emboîtée de la variance, test du signe exact), `descriptors.py` (descripteurs par fenêtre, utilisés en 2.5), avec `tests/test_windows.py` et `tests/test_stats_and_descriptors.py`.
- **Échantillons uniques :** 458 chaînes (2 à 29 fenêtres, médiane 12) ; 384 832 mesures uniques (128,3 min) contre 711 040 mesures dans les fenêtres.
- **Distributions :** accéléromètre décalé par la gravité (`a_x` : moyenne 0,811 *g*), kurtosis en excès de 0,13 à 0,69, aucune mesure au-delà de 4 écarts-types ; gyroscope centré (|μ| ≤ 0,0022 rad/s), kurtosis en excès de 4,4 à 9,1, 0,5 % à 0,7 % des mesures au-delà de 4 écarts-types (max 15,7 pour `g_y`). Écarts-types : 0,33 à 0,42 *g* et 0,24 à 0,42 rad/s.
- **Décomposition de la variance (activité / participant | activité / fenêtre | participant / intra-fenêtre) :** `a_x` 73,8 / 2,0 / 1,5 / 22,7 % ; `a_y` 69,8 / 13,6 / 7,8 / 8,8 % ; `a_z` 43,6 / 28,8 / 19,0 / 8,6 % ; `g_x` 0,4 / 1,0 / 19,3 / 79,3 % ; `g_y` 0,0 / 0,1 / 2,2 / 97,7 % ; `g_z` 0,2 / 0,2 / 5,1 / 94,5 %.
- **Statistiques de normalisation :** retrait d'un participant → variation de la moyenne ≤ 0,012 *g* et ≤ 0,0033 rad/s, de l'écart-type ≤ 4,7 % ; rapport écart-type / IQR de 2,7 à 3,6 pour le gyroscope, de 1,00 à 1,19 pour l'accéléromètre.
- **Orientation de la gravité en statique :** dispersion entre participants de la direction moyenne (médiane / max) : STANDING 6,1° / 12,9°, SITTING 10,0° / 25,8°, LAYING 17,7° / 55,2° ; angle assis–debout d'un même participant : 9,2° à 42,7° (médiane 21,6°) ; dispersion des fenêtres d'un même participant : 4,0° (STANDING), 11,6° (SITTING), 8,0° (LAYING).
- **Interprétation (hypothèses) :** l'accéléromètre informe surtout par son niveau (orientation), le gyroscope par sa dynamique, ce qui est favorable à la complémentarité des vues (H2). La distinction SITTING / STANDING paraît accessible pour un participant connu mais fragile pour un participant nouveau, du fait de la variabilité d'orientation du téléphone.
- **Éléments pour la Phase 3 :** standardisation par variable avec les statistiques des 16 participants d'entraînement, plutôt qu'une normalisation par l'IQR ; pas de centrage par fenêtre ; pas d'écrêtage par défaut des valeurs extrêmes du gyroscope.
- **Résultats enregistrés :** `results/tables/phase2/` (`variable_distributions.csv`, `variance_decomposition.csv`, `normalisation_statistics.csv`, `posture_directions_by_subject.csv`) ; `results/figures/phase2/` (`variable_histograms.png`, `variance_decomposition.png`, `posture_gravity_directions.png`).

## 2026-12-02 — Phase 2.2 : analyse fréquentielle et échelles de temps (`notebooks/03_frequency_analysis.ipynb`)

- **Méthode :** segments continus reconstruits à partir des chaînes de fenêtres (458 segments, médiane 832 mesures) ; densité spectrale de Welch (fenêtre de Hann, sous-segments de 256 mesures, Δf = 0,195 Hz, moyenne retirée) ; autocorrélation de la norme de `total_acc` pour la cadence ; module `src/multiview_har/spectral.py` (périodogramme, Welch, puissance par bande, autocorrélation), testé par `tests/test_spectral.py`.
- **Spectres :** puissance des activités statiques inférieure de 2 à 3 ordres de grandeur à celle des activités dynamiques ; en dynamique, 68 % à 75 % de la puissance de `a_x` entre 1 et 3 Hz, fréquence dominante 1,76 Hz ; fréquences dominantes du gyroscope plus basses (0,78 à 0,98 Hz pour `g_x`) ; en escalier, 23 % à 27 % de la puissance de `g_x` sous 0,3 Hz (2 % en marche à plat).
- **Cadence (médiane des segments) :** pas 0,58 / 0,60 / 0,56 s et cycle 1,15 / 1,19 / 1,10 s (WALKING / UPSTAIRS / DOWNSTAIRS) ; rapport cycle / pas 2,0 ; période médiane du pas par participant de 0,46 à 0,78 s selon l'activité. Ce résultat reproduit à l'échelle de l'entraînement l'estimation faite sur une seule fenêtre en Phase 1.2d (0,54 s et 1,10 s).
- **Filtres documentés :** au plus 0,027 % de la puissance au-delà de 20 Hz ; composante de gravité (`total_acc` − `body_acc`) : 94,3 % de sa puissance sous 0,3 Hz (98,2 % sous 0,5 Hz), contre 1,3 % pour `body_acc` (sous-segments de 512 mesures, Δf = 0,098 Hz). Les deux filtres sont confirmés.
- **Interprétation (hypothèses) :** l'accélération suit le rythme des pas, les rotations dominantes celui des cycles ; échelles utiles d'environ 28 mesures (pas) à 57 mesures (cycle), ordre de grandeur pour le champ réceptif du CNN 1D et la mémoire du LSTM (H3, Phase 6).
- **Résultats enregistrés :** tables `band_power_shares.csv`, `dominant_frequencies.csv`, `cadence_by_segment.csv`, `gravity_filter_check.csv` ; figures `power_spectral_density.png`, `acceleration_norm_autocorrelation.png`, `gravity_filter_check.png`.

## 2026-12-02 — Phase 2.3 : cohérence des repères accéléromètre / gyroscope (`notebooks/04_sensor_frame_consistency.ipynb`)

- **Question :** les axes du gyroscope correspondent-ils à ceux de l'accéléromètre (point ouvert depuis la Phase 1.1, prérequis de l'analyse des partitions P02, P06, P10) ?
- **Méthode :** relation cinématique $\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$ pour un vecteur fixe dans le repère terrestre ; gravité = `total_acc` − `body_acc`, dérivée par différences centrées ; vitesse angulaire `body_gyro` centrée par segment ; 48 permutations signées des axes du gyroscope ; même passe-bas idéal appliqué aux deux membres (0,3 ; 0,5 ; 1 Hz) ; 50 mesures retirées aux extrémités ; corrélation globale et par participant ; 266 segments continus d'activités dynamiques (59,2 min). Module `src/multiview_har/kinematics.py`, testé par `tests/test_kinematics.py` (rotation simulée : l'identité est retrouvée).
- **Résultats :** (−x, −y, −z) est la meilleure correspondance pour les trois coupures (r = 0,244 / 0,302 / 0,393) ; à 0,5 Hz, meilleure pour 13 participants sur 16, r > 0 pour 16 sur 16 (médiane 0,320 ; test du signe exact p = 3,1·10⁻⁵) ; identité classée 48ᵉ sur 48 (r = −0,302) ; deuxième : (+x, −y, −z), r = 0,181 ; corrélation maximale pour un décalage de 0 à 0,1 s ; pente de régression 0,167.
- **Conclusion :** même ordre d'axes pour les deux capteurs ; convention de signe de la vitesse angulaire inversée par rapport à la règle de la main droite dans le repère de l'accéléromètre (non documentée). Prérequis de l'analyse des axes alignés vérifié ; protocole mis à jour (sections 3 et 12).
- **Limites :** comparaison limitée aux variations lentes (gravité estimée par filtrage à 0,3 Hz) ; corrélations modestes ; amplitude non reproduite ; signe de ω_x moins bien identifié, la gravité étant proche de l'axe x pendant la marche.
- **Résultats enregistrés :** tables `sensor_axes_mappings.csv`, `sensor_axes_by_subject.csv` ; figures `sensor_axes_mappings.png`, `sensor_axes_example.png`.

## 2026-12-02 — Phase 2.4 : dépendances entre variables et score de cohésion (`notebooks/05_variable_dependencies.ipynb`)

- **Méthode :** 16 participants d'entraînement ; Pearson (mesure principale, 711 040 mesures des fenêtres), Spearman, Pearson intra- et inter-fenêtres (loi de la covariance totale, identité vérifiée numériquement), information mutuelle (k plus proches voisins, k = 3, 3 sous-échantillons de 20 000 mesures uniques, écart maximal entre estimations 0,028 nats) ; score $S(P)$ des 10 partitions ; bootstrap par participant (2 000 tirages, graine 0) ; corrélations canoniques entre vues. Modules `partitions.py` et `dependence.py`, testés par `tests/test_partitions.py` (dont l'exemple fictif du protocole : S = 3,0 et 1,4) et `tests/test_dependence.py`.
- **Dépendances :** Pearson entre axes de l'accéléromètre −0,72 / −0,56 / 0,58 (inter-fenêtres −0,80 / −0,63 / 0,62 ; intra-fenêtre −0,31 / −0,19 / 0,19) ; entre axes du gyroscope ≤ 0,22 en valeur absolue ; entre capteurs ≤ 0,08. Information mutuelle : 1,05 à 1,17 nats (accéléromètre), 0,40 à 0,41 (gyroscope), 0,15 à 0,31 (entre capteurs), contre des références gaussiennes ≤ 0,36, ≤ 0,03 et ≈ 0.
- **Cohésion (Pearson) :** P01 2,220 ; P10 1,104 ; P04 0,978 ; P09 0,930 ; P07 0,907 ; P08 0,863 ; P06 0,837 ; P03 0,790 ; P02 0,746 ; P05 0,705. $P_{stat}$ = P01 pour les cinq mesures ; τ de Kendall entre classements de 0,07 à 0,82.
- **Bootstrap :** P01 = $P_{stat}$ dans 100 % des tirages, intervalle à 95 % de S [1,85 ; 2,58] disjoint des autres (P10 : [0,95 ; 1,24]) ; rangs des partitions mixtes instables (par exemple P02 : 5 à 10 ; P06 : 4 à 9), sauf P10 (2 à 3).
- **Corrélations canoniques entre vues :** $\rho_1$ = 0,083 pour P01 contre 0,616 à 0,753 pour les partitions mixtes (intra-fenêtre : 0,182 contre 0,258 à 0,364).
- **Décision (protocole, sections 5.3, 5.5 et 12) :** liste des mesures figée avant tout entraînement (Pearson principale ; variantes Spearman, information mutuelle, Pearson intra- et inter-fenêtres ; indice $\rho_1$). $P_{stat}$ = P01 : l'énoncé secondaire de H7 devient sans objet, les comparaisons confirmatoires sur le test portent sur P01 et $P_{val}$, et une corrélation exploratoire sur les 9 partitions mixtes est ajoutée. Énoncés des hypothèses inchangés.
- **Interprétation (hypothèses) :** le regroupement par capteur est le plus cohésif et le moins redondant entre vues ; la dépendance non linéaire entre capteurs pourrait traduire une modulation commune par l'activité.
- **Résultats enregistrés :** tables `dependence_*.csv`, `cohesion_scores.csv`, `cohesion_bootstrap.csv`, `between_view_canonical_correlations.csv` ; figures `dependence_matrices.png`, `cohesion_scores.png`.

## 2026-12-02 — Phase 2.5 : complémentarité discriminante des vues (`notebooks/06_view_complementarity.ipynb`)

- **Méthode (sans modèle) :** 24 descripteurs par fenêtre (moyenne, écart-type, log-puissance 0,3–3 Hz et 3–20 Hz de chaque variable ; `descriptors.py`) ; pour chacune des 15 paires d'activités et chaque vue, meilleur descripteur selon la séparabilité max(AUC, 1 − AUC) en groupé (16 participants), puis médiane de l'AUC du même descripteur par participant ; redondance = |ρ| de Spearman entre les meilleurs descripteurs des deux vues ; comparaison par participant avec un test du signe exact (exploratoire, descripteurs choisis sur les mêmes données).
- **Résultats :** statique / dynamique : AUC groupées ≥ 0,9995 pour les deux vues. Postures : accéléromètre 1,000 (LAYING contre SITTING ou STANDING) et 0,921 en groupé / 1,000 intra-participant (SIT–STAND) ; gyroscope 0,62 à 0,77. Activités dynamiques : accéléromètre 0,874 à 0,968, gyroscope 0,722 à 0,834. Accéléromètre meilleur pour 16/16 participants (WALK–DOWN, SIT–LAY, STAND–LAY ; p = 3,1·10⁻⁵), 14/16 (UP–DOWN ; p = 0,0042), 13/16 (SIT–STAND ; p = 0,021), 12/16 (WALK–UP ; p = 0,077). Redondance faible pour WALK–UP (0,24), SIT–STAND (0,37), SIT–LAY (0,19), STAND–LAY (0,26).
- **Interprétation (hypothèses à tester) :** cohérent avec H1 (avantage de l'accéléromètre, marqué sur les postures) ; gain de fusion le plus plausible entre activités dynamiques (WALK–UP) et pour SITTING–STANDING (H2) ; l'écart entre séparabilités groupée et intra-participant confirme que la variabilité entre participants est la difficulté principale.
- **Résultats enregistrés :** table `view_separability_by_pair.csv` ; figure `view_separability_by_pair.png`.

## 2026-12-02 — Phase 2.6 : synthèse et clôture de l'analyse exploratoire

- **Reproductibilité :** les notebooks 01 à 06, réexécutés de haut en bas (`python -m nbconvert --execute`, kernel `multiview-har`) dans un dossier temporaire, ne produisent aucune erreur, des sorties textuelles identiques aux versions enregistrées (hors durée de chargement ; pour le notebook 03, une cellule ne diffère que par l'ordre d'entrelacement entre texte et figure) et des figures identiques octet par octet ; durée totale 67 s. Aucune sortie ne contient de chemin absolu local.
- **Tests :** suite complète 66/66 réussie en 10,9 s (local CPU, dataset présent).
- **Observations principales :** accéléromètre informatif surtout par son niveau (orientation), gyroscope par sa dynamique (2.1) ; pas ≈ 0,56–0,60 s, cycle ≈ 1,10–1,19 s, filtres documentés vérifiés (2.2) ; même ordre d'axes pour les deux capteurs, signe de rotation inversé (2.3) ; $P_{stat}$ = P01, stable, et redondance linéaire entre vues minimale pour P01 (2.4) ; avantage de l'accéléromètre sur toutes les paires d'activités avec des descripteurs simples, variabilité entre participants comme difficulté principale (2.5).
- **Hypothèses précisées (énoncés du protocole inchangés) :** H1 plausible, surtout pour les postures ; gain de fusion (H2) le plus plausible entre activités dynamiques et pour SITTING / STANDING ; échelles temporelles utiles de 28 à 57 mesures (H3) ; P01 attendu parmi les meilleures partitions si la logique de cohésion prévaut (H6, H7).
- **Éléments transmis à la Phase 3 (décisions à y prendre) :** standardisation par variable avec les statistiques des 16 participants d'entraînement plutôt qu'une normalisation par l'IQR ; pas de centrage par fenêtre ; pas d'écrêtage par défaut des valeurs extrêmes du gyroscope ; respect de la convention de signe du gyroscope pour toute transformation physique des signaux ; contrôle des proportions de classes de la validation (déjà assuré par la règle de la Phase 2.0).
- **Documentation :** README (statut, découpage, principaux constats, structure, avancement) et protocole (sections 3, 4, 5.3, 5.5 et 12) mis à jour.

## 2026-12-02 — Réécriture des métadonnées d'auteur avant la première publication

- **Motif :** protéger l'adresse électronique personnelle avant la création du dépôt distant. Aucun commit n'avait encore été publié.
- **Opérations :** sauvegarde complète de l'historique (bundle Git conservé localement hors du dépôt, non publié) ; adresse « noreply » du compte GitHub configurée pour ce seul dépôt ; remplacement de l'adresse d'auteur et de committer dans les 15 commits des branches `main`, `phase-1/data-loading` et `phase-2/eda` (`git filter-branch --env-filter`) ; suppression des références de secours internes (`refs/original/*`).
- **Vérifications :** pour les 15 commits, l'objet réécrit est identique à l'original après substitution de l'adresse et des empreintes des parents : arbres identiques (fichiers, notebooks et résultats inchangés octet par octet), mêmes noms, dates, messages et structure de branches ; suite de tests 66/66 réussie après réécriture.
- **Correspondance des empreintes** (les entrées antérieures du journal citent les anciennes empreintes `b8b8df1` et `e1ada02`) :

| Ancienne | Nouvelle | Commit |
|---|---|---|
| `b8b8df1` | `7c675c7` | Phase 0: project structure, environment and scientific protocol |
| `a0248a3` | `3bc3f95` | Phase 1.2a: data loading module |
| `11450f6` | `baeab05` | Phase 1.2b: automated data loading tests |
| `4353d46` | `131feb9` | Phase 1.2c: reproducible dataset download |
| `db49a46` | `55b7905` | Phase 1.2d: data overview notebook and exploration log |
| `d3f0204` | `37918dd` | Phase 1: README update and phase closure |
| `e1ada02` | `a052579` | Merge Phase 1: data loading and initial exploration |
| `68b3c01` | `ef568ed` | Phase 2.0: subject-wise training/validation split |
| `7f50b5d` | `93dadcd` | Phase 2.1: distributions, scales and participant effect |
| `a8a38c6` | `0cb5076` | Phase 2.2: frequency analysis and time scales |
| `e615048` | `5a79728` | Phase 2.3: consistency of the accelerometer and gyroscope axes |
| `7082a6d` | `4c7fdd8` | Phase 2.4: variable dependencies and cohesion score |
| `bad6299` | `a0d9265` | Phase 2.5: discriminative complementarity of the views |
| `345e727` | `c3d7ce7` | Phase 2.6: exploratory analysis synthesis and documentation |
| `f4d2d7b` | `984997f` | Merge Phase 2: exploratory data analysis |

## 2026-12-02 — Note de traçabilité et déclaration d'utilisation de l'IA

- Deux entrées du 2026-12-01 (Phase 0.3 : structure du projet ; fichiers exclus du versionnement) mentionnent `CLAUDE.md`, `CLAUDE.local.md` et le dossier `.claude/`. Il s'agit des fichiers de configuration locaux d'un assistant de programmation fondé sur l'IA, utilisé pendant le projet. Ils ne sont pas versionnés (exclusion par `.gitignore`, conservée). Ces entrées sont maintenues sans modification, conformément au caractère chronologique du journal.
- **Déclaration d'utilisation de l'IA :** le code, les analyses et la documentation ont été produits avec l'assistance d'un outil d'IA générative, sous la direction de l'autrice, qui a défini les objectifs et le protocole, et validé les choix méthodologiques et les résultats. Tous les résultats rapportés proviennent d'exécutions réelles et reproductibles (notebooks et tests). Cette déclaration est à compléter selon les obligations propres à l'établissement.

## 2026-12-02 — Rapport de la Phase 2

- **Fichier créé :** `docs/phase2_report.md` — méthodes, formules, résultats réellement obtenus, figures, interprétations, limites et implications pour les phases suivantes, rédigé à partir des sorties des notebooks 02 à 06.

## 2026-12-02 — Création et publication du dépôt privé

- **Dépôt :** `HaoudarNouhaila/MultiView-HAR`, visibilité privée, vérifiée avant et après la publication.
- **Audit préalable :** 17 commits publiés, une seule identité (adresse « noreply ») ; aucun message comportant une mention d'outil ou une signature automatique ; aucune donnée personnelle, aucun secret ni chemin local dans les versions publiées ; 70 fichiers suivis, sans fichier de configuration d'assistant, sans données ni environnement virtuel ; exclusions de `.gitignore` actives ; 66 tests réussis.
- **Publication :** seule la branche `main` (`20a4cee`) a été poussée ; les branches de phase et la sauvegarde de l'historique restent locales.

## 2026-12-02 — Phase 3.1 : module de prétraitement et paramètres de standardisation

- **Branche Git :** `phase-3/preprocessing`, créée depuis `main`.
- **Décisions (protocole, section 4) :** standardisation par variable $z = (x - \mu_c)/\sigma_c$, avec $\mu_c$ et $\sigma_c$ (écart-type de population) calculés sur toutes les mesures des fenêtres des 16 participants d'entraînement, chaque fenêtre ayant le même poids, puis appliqués sans modification à la validation et au test ; aucun centrage par fenêtre ; stockage float32 ; labels encodés de 0 à 5 (identifiant officiel − 1) ; identifiants des participants conservés ; disposition `(N, 128, C)`. `body_acc` est traité de la même façon pour l'expérience complémentaire du protocole.
- **Options rejetées :** absence de normalisation (vues mixtes d'échelles hétérogènes), normalisation par l'IQR (échelle relative du gyroscope multipliée par ≈ 3), centrage par fenêtre (perte de l'orientation), normalisation par participant (statistiques du test requises).
- **Code :** `src/multiview_har/preprocessing.py` (`fit_standardizer`, `Standardizer`, `encode_labels`, `build_processed_dataset`, sauvegarde et chargement, empreintes SHA-256 des tableaux ; commande `python -m multiview_har.preprocessing`) ; `partition_views` ajoutée à `partitions.py`. Tests : `tests/test_preprocessing.py` (13 tests, dont l'invariance des paramètres à une modification massive des données de validation et de test, et l'absence de fenêtre partagée entre ensembles).
- **Paramètres (versionnés dans `configs/standardization.json`) :** `total_acc` $\mu$ = 0,8073 / 0,0371 / 0,0922 *g*, $\sigma$ = 0,4209 / 0,3972 / 0,3366 *g* ; `body_gyro` $\mu$ = −0,0022 / −0,0003 / 0,0002 rad/s, $\sigma$ = 0,4112 / 0,3765 / 0,2388 rad/s ; `body_acc` $\sigma$ = 0,2017 / 0,1202 / 0,1024 *g*.

## 2026-12-02 — Phase 3.2–3.3 : application, vérifications et absence de fuite (`notebooks/07_preprocessing.ipynb`)

- **Ensembles produits (`data/processed/uci_har_standardized.npz`, non versionné, 47,6 Mo) :** entraînement 5 555 fenêtres (16 participants), validation 1 797 (5), test 2 947 (9) ; pour chacun, `acc`, `gyro`, `body_acc` en `(N, 128, 3)` float32, labels et participants `(N,)` int64. Empreintes SHA-256 des 15 tableaux : `results/tables/phase3/processed_arrays.csv` ; identiques entre la commande du module et le notebook (régénération déterministe).
- **Résultats :** sur l'entraînement, moyennes standardisées de l'ordre de 10⁻¹¹ et écarts-types égaux à 1 ; erreur maximale de la transformation inverse en float32 : 5,7·10⁻⁸ *g* et 1,9·10⁻⁷ rad/s ; paramètres estimés sur les mesures uniques : écart des écarts-types de −0,5 % à +2,2 % (effet négligeable du chevauchement). Niveaux d'orientation conservés (relation affine vérifiée à 2,0·10⁻⁸ près ; médianes standardisées de LAYING : −1,74 / 1,87 / 1,52).
- **Contrôle a posteriori sur la validation (paramètres déjà figés) :** moyennes standardisées entre −0,09 et +0,03, écarts-types de 0,93 à 1,27 pour les six variables des modèles. Aucune statistique calculée sur le test.
- **Absence de fuite :** participants disjoints et conformes à la Phase 2.0 ; aucune moitié de fenêtre commune entre ensembles ; paramètres identiques à un recalcul sur les seuls participants d'entraînement ; empreinte des 24 fichiers bruts identique avant et après le traitement ; alignement des vues, labels et participants ; six classes présentes dans chaque ensemble.
- **Structures pour les modèles :** mono-vue `(N, 128, 3)` ; fusion précoce `(N, 128, 6)` ; fusions intermédiaire et tardive et VGS : deux vues `(N, 128, 3)` (`partition_views`) ; disposition `(N, 6, 128)` pour les CNN 1D, à appliquer au chargement (Phase 4).
- **Résultats enregistrés :** tables `standardization_parameters.csv`, `processed_arrays.csv`, `before_after_standardization.csv`, `posture_levels_standardized.csv`, `split_structure.csv` ; figures `standardization_before_after.png`, `posture_levels_after_standardization.png` (`results/*/phase3/`).

## 2026-12-02 — Phase 3.4 : synthèse et clôture du prétraitement

- **Reproductibilité :** réexécution complète du notebook 07 (11,6 s) : sorties identiques, et paramètres, tables, figures et tableaux régénérés identiques aux versions enregistrées. Suite de tests : 79/79 réussis (66 existants et 13 nouveaux).
- **Documentation :** `docs/phase3_report.md` créé ; protocole (sections 4 et 12) et README (statut, structure, commande de prétraitement, avancement) mis à jour.
- **Transmis à la Phase 4 :** chargement par `load_processed` ou régénération par `python -m multiview_har.preprocessing`, avec vérification des empreintes ; permutation `(N, C, 128)` pour les CNN 1D ; entrées construites par `six_variables` et `partition_views` ; identifiants des participants conservés pour les analyses par participant.

## 2026-12-02 — Phase 4.1–4.3 : pipeline PyTorch

- **Branche Git :** `phase-4/pytorch-pipeline`, créée depuis `main`.
- **Modules :** `reproducibility.py` (graines, déterminisme, générateur dédié au mélange), `metrics.py` (métriques du protocole, macro-F1 par participant), `tracking.py` (dossier et métadonnées de chaque run, racine configurable par `MULTIVIEW_HAR_RUNS`), `torch_data.py` (chargement vérifié par SHA-256, entrées des 15 configurations, `WindowDataset` en disposition `(128, C)` ou `(C, 128)`, `make_loaders` sans chargeur de test par défaut), `training.py` (`TrainingConfig`, entraînement avec arrêt précoce sur le macro-F1 de validation, restauration de la meilleure epoch, checkpoints, évaluation, test protégé par `allow_test`, temps d'inférence), `smoke.py` (mini-modèles et *smoke tests*, non expérimentaux).
- **Appariement par graine :** le modèle est créé après `set_seed`, et l'ordre des batchs dépend d'un générateur initialisé par la graine : à graine égale, mêmes poids initiaux et mêmes batchs pour toutes les partitions (protocole, section 5.5).
- **Tests :** `tests/test_pipeline.py` (16 tests). Corrections issues des tests : macro-F1 par participant moyenné sur les classes présentes chez le participant ; nom de dossier de run rendu unique en cas de création simultanée (suffixe), sans écrasement.

## 2026-12-02 — Phase 4.4–4.5 : vérifications locales et préparation de Colab

- **Notebook 08 (`notebooks/08_pipeline_checks.ipynb`, CPU) :** 15 tableaux conformes au manifeste de la Phase 3 ; batchs `(64, 128, C)` et `(64, C, 128)` pour les 15 entrées ; premier batch de validation identique aux tableaux ; même ordre de batchs et mêmes poids initiaux pour P02 et P05 à graine égale ; ordre différent pour une autre graine ; participants disjoints ; aucun chargeur de test ; gradients finis et non nuls pour un CNN 1D, un LSTM et un modèle à deux vues.
- **Smoke test** (1 024 fenêtres d'entraînement, 512 de validation, 2 epochs, mini-modèles de 182 à 1 446 paramètres) : cinq cas exécutés, perte d'entraînement en baisse, historiques identiques pour deux exécutions de même graine ; valeurs identiques entre `python -m multiview_har.smoke` et le notebook. Macro-F1 de 0,08 à 0,26 : sans portée expérimentale.
- **Colab (`notebooks/09_colab_setup.ipynb`) :** vérification du GPU et des versions ; dossier des runs sur Google Drive ; clonage du dépôt privé par un jeton GitHub en lecture seule stocké dans les secrets Colab et transmis par une fonction d'identification (ni écrit, ni placé dans l'URL, ni affiché ; mécanisme vérifié localement avec un jeton factice) ; installation sans dépendances ; régénération du prétraitement et contrôle des 15 empreintes ; suite de tests ; *smoke test* CUDA. **Exécution sur Colab à réaliser et à consigner.**

## 2026-12-02 — Phase 4.6 : synthèse

- **Tests :** 95/95 réussis (79 existants et 16 nouveaux). Notebook 08 réexécuté : sorties identiques, à l'exception de la durée mesurée.
- **Documentation :** `docs/phase4_report.md` ; protocole (sections 7, 8, 11 et 12) ; README (statut, structure, pipeline, procédure Colab, avancement).
- **Pour la Phase 5 :** même découpage et mêmes données vérifiées ; réutilisation de `descriptors.py`, `metrics.py` et `tracking.py` pour la baseline B01 ; choix sur la seule validation.

## 2026-12-02 — Phase 4.7 : exécution sur Colab et correction de la gestion des périphériques

- **Exécution de `notebooks/09_colab_setup.ipynb` (commit `ba21adb`) :** Tesla T4 (15 360 Mio), Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 ; Google Drive monté ; dépôt privé cloné, URL sans identifiant et jeton absent de `.git/config` ; tests d'environnement 8/8 ; **15/15 empreintes SHA-256 du prétraitement identiques au manifeste local** ; suite de tests : 94 réussis, 1 échec ; *smoke test* CUDA : cinq cas exécutés, pertes en baisse, deux exécutions de même graine identiques sur GPU, runs écrits sur Google Drive.
- **Échec :** `test_training_learns_saves_and_is_reproducible`, `RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same`.
- **Cause :** `evaluate_split` choisissait le périphérique d'après `config.device` (`auto`, donc CUDA sur Colab) et y envoyait les données, alors que le modèle rechargé était resté sur le CPU ; en local, `auto` désignant le CPU, le défaut n'apparaissait pas. Défaut du pipeline, et non du test.
- **Correction (`src/multiview_har/training.py`) :** règle unique `place_model` pour l'évaluation, l'inférence et le rechargement : sans périphérique explicite, les données suivent le périphérique du modèle ; avec un périphérique explicite, le modèle y est déplacé ; `load_checkpoint(model, path, device=None)` lit les poids sur le CPU puis place le modèle ; `measure_inference_time` enregistre le périphérique utilisé ; `config.device` ne concerne plus que l'entraînement.
- **Tests de non-régression (`tests/test_pipeline.py`) :** modèle sur CPU évalué avec une configuration indiquant `cuda` (échoue avec l'ancien code sur toute machine, vérifié en local) ; entraînement, rechargement et évaluation pour les quatre combinaisons {CPU, CUDA} × {CPU, CUDA} (prédictions identiques, probabilités égales à 10⁻⁴ près) ; test d'origine rechargé sur le périphérique d'entraînement. Aucun test supprimé ni désactivé ; CUDA reste utilisé.
- **Notebook Colab :** commandes exécutées par une fonction `run` qui lève une erreur en cas d'échec (arrêt de l'exécution complète) ; suppression des commandes `!` d'IPython, qui ne s'interrompaient pas ; erreur explicite si le *smoke test* n'est pas reproductible ; fonctionnement vérifié localement sur une commande réussie et une commande en échec.
- **Résultats locaux :** 100 tests ; 97 réussis, 3 ignorés faute de GPU (combinaisons CUDA).
- **Suite :** réexécuter la version corrigée sur Colab ; la Phase 5 ne commence qu'après une exécution entièrement réussie sur GPU.

## 2026-12-02 — Phase 4.8 : validation finale sur GPU et clôture de la Phase 4

- **Exécution complète du notebook 09 corrigé sur Colab (commit `947e264`, nouvel environnement d'exécution) :** Tesla T4 (15 360 Mio), pilote NVIDIA 580.82.07, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 ; Google Drive monté ; URL du dépôt sans identifiant, jeton absent de `.git/config` ; tests d'environnement 8/8 ; 15/15 empreintes du prétraitement identiques au manifeste local ; **suite complète : 100 réussis en 44,8 s, aucun échec, aucun test ignoré** (combinaisons CUDA comprises) ; toutes les cellules exécutées sans interruption.
- **Smoke test CUDA :** cinq cas réussis, historiques identiques pour deux exécutions de même graine ; pertes d'entraînement : CNN `acc` 1,7110 → 1,6240 ; LSTM `gyro` 1,7859 → 1,7723 ; CNN `early_fusion` 1,7869 → 1,7546 ; `two_views` 1,7040 → 1,6083 ; `P02` 1,7273 → 1,6338 (identiques aux valeurs locales sur CPU à 4 décimales ; égalité bit à bit non vérifiée). Runs écrits sur Google Drive (`SMOKE-CNN`, `SMOKE-LSTM`, `SMOKE-TWO-VIEW`). Valeurs sans portée expérimentale.
- **Décision :** Phase 4 validée sur CPU et GPU ; rapport (`docs/phase4_report.md`) et README mis à jour. Aucune expérience de la Phase 5 lancée.

## 2026-12-02 — Phase 5 : baseline B01 (`notebooks/10_baselines.ipynb`)

- **Branche Git :** `phase-5/baselines`. Spécification de B01 commitée dans le protocole avant tout entraînement (section 6).
- **Code :** `features.py` (82 caractéristiques par fenêtre, unités physiques), `baselines.py` (grilles, sélection, importance par permutation groupée) ; tests : `tests/test_features_baselines.py` (7 tests).
- **Exécution (CPU local, Intel Core i5-1135G7, 454 s) :** 23 ajustements pour la grille principale, 23 pour chacune des deux variantes mono-capteur ; test non chargé.
- **Résultats de validation :** régression logistique 0,8821 à 0,9069 (meilleure : $C = 0{,}1$) ; Random Forest 0,8223 à 0,8434 (meilleure : √p, feuille ≥ 20 ; 0,8434 ± 0,0019 sur 3 graines). **B01 = régression logistique, $C = 0{,}1$ : macro-F1 0,9069**, accuracy 0,9137, F1 par classe 0,83 / 0,85 / 0,88 / 0,94 / 0,95 / 1,00, macro-F1 par participant de 0,70 (participant 14) à 0,99 ; coût CPU : ajustement 0,21 s, prédiction 0,0011 ms par fenêtre, 498 paramètres.
- **Exploratoire :** baisse du macro-F1 par permutation 0,63 (accéléromètre) contre 0,24 (gyroscope) ; variantes : accéléromètre seul 0,8690, gyroscope seul 0,8077.
- **Interprétation :** confusions surtout entre types de marche ; l'hypothèse de la Phase 2 sur SITTING / STANDING n'est pas confirmée pour B01 ; constats cohérents avec H1 et H2, à tester par E01 à E10. Rapport : `docs/phase5_report.md`.

## 2026-12-02 — Préparation des Phases 6 à 10 (campagne GPU)

- **Branche Git :** `phase-6-10/campaign`.
- **Conception fixée dans le protocole avant tout entraînement :** architectures (encodeur CNN à 3 blocs, noyau 7, 64 canaux ; encodeur LSTM à 2 couches de 64 unités ; classifieur avec dropout 0,3 ; modèles mono-vue, fusion précoce, fusion intermédiaire, VGS-CNN et VGS-LSTM), optimisation commune (AdamW, batch 64, ≤ 60 epochs, patience 10, écrêtage à 1,0), recherche commune (4 configurations, graine 100) puis 3 graines principales (0, 1, 2), fusion tardive pondérée choisie sur la validation, politique d'hyperparamètres de la VGS — option (a) —, comparabilité des coûts entre CPU et GPU (sections 5.2, 5.4, 6, 7, 8 et 12).
- **Code :** `models.py`, `experiments.py` (registre de 30 expériences, dont 28 entraînées), `campaign.py` (ordre, sélection, reprise, détection des runs terminés, tableaux de suivi, calibration et estimation du coût, fusion tardive) ; `training.train` accepte un dossier de run fixe et écrit `summary.json` en dernier, de façon atomique.
- **Vérifications :** 15 nouveaux tests (`tests/test_models_campaign.py`), suite complète 119 réussis et 3 ignorés faute de GPU ; nombres de paramètres identiques pour les 10 partitions (VGS-CNN 143 686, VGS-LSTM 85 382) ; exécution à blanc sur un sous-ensemble des données réelles (CPU, 1 configuration, 1 graine, 1 epoch, sans portée expérimentale) : 56 entraînements en 135 s, 30 expériences sur 30 complètes.
- **Exécution :** `notebooks/11_training_campaign_colab.ipynb` (196 entraînements et 2 fusions tardives sur GPU, reprise automatique, export léger `campaign_results.zip`). **Expériences des Phases 6 à 10 non encore exécutées.** Procédure : `docs/training_campaign.md`.

## 2026-12-02 — Préparation de la publication publique du dépôt

- **Contexte :** campagne GPU des Phases 6 à 10 lancée sur Colab par l'autrice ; préparation de la publication menée en parallèle, sans aucun résultat de la campagne. Le dépôt reste privé.
- **README :** réécrit en anglais (problématique, RQ1–RQ7, données et protocole d'évaluation, architectures et stratégies de fusion avec schémas Mermaid, VGS et scores de cohésion de la Phase 2.4, résultats réels de la Phase 5, état des Phases 6 à 10 sans résultat rapporté, reproduction, structure, limites, licences, citations, déclaration d'utilisation de l'IA). La documentation détaillée reste en français.
- **Résultats partiels :** `src/multiview_har/campaign_report.py` (lecture d'une archive ou d'un dossier exporté, recalcul des tableaux de la campagne, résultats de la recherche, F1 par activité, figure avec B01 en référence, rapport marqué PARTIAL ; validation uniquement, aucun test statistique) ; `notebooks/12_export_partial_results_colab.ipynb` (export léger depuis Google Drive dans une seconde session Colab, sans dépôt ni jeton) ; `tests/test_campaign_report.py` (3 tests). Code d'entraînement inchangé (`models.py`, `experiments.py`, `campaign.py`, `training.py`) : une reprise de session qui récupère ces commits poursuit la campagne à l'identique.
- **Notebooks 09 et 11 :** le secret `GITHUB_TOKEN` n'est utilisé que s'il est défini (dépôt privé) ; sans secret, clonage sans identifiant (dépôt public). Logique vérifiée localement avec un module `userdata` simulé, avec et sans jeton (jeton masqué dans les messages d'erreur).
- **Dépendances :** `seaborn` retiré de `requirements.txt` (importé nulle part : code, notebooks, tests) ; le test de version correspondant disparaît (tests paramétrés par les versions épinglées).
- **Licences et citations vérifiées :** page UCI du dataset : licence CC BY 4.0, DOI 10.24432/C54S4K ; README du dataset : distribution « AS-IS », usage commercial interdit, citation de [1] obligatoire. Les deux références sont citées ; le dataset n'est pas redistribué. Dépendances : NumPy, pandas, scikit-learn, JupyterLab, ipykernel (BSD-3-Clause), Matplotlib (licence Matplotlib, de type PSF), PyTorch (BSD-3-Clause, composants tiers sous leurs propres licences), pytest (MIT). Licence du code : non choisie, décision réservée à l'autrice.
- **Tests :** 121 réussis, 3 ignorés faute de GPU (118 tests existants après le retrait du test de version de seaborn, 3 nouveaux).

## 2026-12-02 — Publication publique du dépôt

- **Licence :** MIT pour le code original (choix de l'autrice), fichier `LICENSE` ; licence détectée par GitHub. Le README distingue le code (MIT), le dataset (non couvert par la licence MIT, non redistribué ; page UCI : CC BY 4.0 ; README du dataset : usage commercial interdit, citation obligatoire), les résultats dérivés du dataset et les dépendances tierces (licences propres).
- **README :** liens internes (fichiers, ancres, figures) et externes (page UCI, licence CC BY 4.0, DOI) vérifiés ; schémas de la chaîne de traitement et de la VGS réorientés verticalement pour la lisibilité. Protocole scientifique et code d'entraînement inchangés pendant la campagne Colab.
- **Audit final avant publication (40 commits) :** une seule identité (adresse noreply) ; aucun secret, jeton, adresse e-mail personnelle, chemin local, prompt, fichier de configuration d'assistant ni donnée brute versionné dans l'historique ; métadonnées des notebooks et des figures sans information personnelle ; seule la branche `main` publiée. Les noms des fichiers de configuration locaux restent mentionnés dans `.gitignore` et dans les entrées existantes du journal ; la note de traçabilité est maintenue.
- **GitHub :** description « Multi-view deep learning for human activity recognition from multivariate inertial time series: CNN, LSTM, sensor fusion and variable grouping study. » ; topics `human-activity-recognition`, `multivariate-time-series`, `multi-view-learning`, `sensor-fusion`, `deep-learning`, `pytorch`, `cnn`, `lstm`, `machine-learning`, `reproducible-research` ; visibilité passée de privée à **publique**.
- **Vérifications sans authentification :** page du dépôt (HTTP 200) ; API publique (`private: false`, licence MIT) ; README et figures accessibles ; `git ls-remote` anonyme ; rendu du README contrôlé dans un navigateur non connecté (sections, tableaux, formules, figures, trois schémas Mermaid).
- **Statut scientifique :** Phases 6 à 10 en cours d'exécution sur Colab, aucun résultat rapporté ; test réservé à la Phase 11.

## 2026-12-02 — Exécution de la campagne des Phases 6 à 10 (Colab, par l'autrice)

- **Environnement :** commit `b58a628` ; Tesla T4 (15 360 Mio), Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 ; suite complète sur GPU avant la campagne : 124 réussis en 63,88 s.
- **Exécution :** 196 entraînements GPU et 6 fusions tardives, soit 202/202 exécutions terminées.
- **Incident :** dernière cellule du notebook 11 arrêtée par `NameError: name 'campaign' is not defined` (objet créé dans une cellule antérieure, absent après une reprise de session) ; export réalisé avec le notebook 12 : 1 198 fichiers, 202 runs terminés, archive de 4,4 Mo (`results/runs/campaign_results_partial.zip`, non versionné ; malgré son nom, campagne complète). Cellule corrigée : elle reconstruit les tableaux à partir des seuls fichiers de la campagne.

## 2026-12-02 — Phases 6 à 10 : vérification, résultats de validation et clôture

- **Outil :** `src/multiview_har/campaign_analysis.py` (vérification, tableaux, statistiques de la VGS sur la validation, figures, décisions figées) ; tests statistiques ajoutés à `stats.py` (Wilcoxon exact, Holm, Friedman par permutation, Spearman exact, bootstrap, permutation exacte entre groupes), vérifiés contre SciPy.
- **Vérification :** 10 contrôles réussis — exhaustivité (196 + 6), configurations, GPU unique (Tesla T4) et code commité, commit unique `b58a628`, paramètres, arrêt précoce et historiques, fichiers de métriques, alignement des prédictions de validation, sélection des hyperparamètres, recalcul des fusions tardives.
- **Résultats de validation (moyenne sur 3 graines) :** E01 0,9222 ; E02 0,8233 ; E03 0,8568 ; E04 0,5663 ; E05 0,9132 ; E06 0,9026 ; E07 0,9301 ; E08 0,9058 ; E09 0,9298 ; E10 0,8989 ; VGS-CNN 0,9203 (P02) à 0,9364 (P04) ; VGS-LSTM 0,8525 (P07) à 0,9128 (P02) ; B01 0,9069.
- **H7 (analyse préenregistrée sur la validation) :** Spearman entre $S(P)$ et le macro-F1 moyen : ρ = 0,61 (p exacte = 0,067, VGS-CNN) ; ρ = −0,21 (p = 0,56, VGS-LSTM) : association non significative, de signe différent selon l'architecture ; H7 non confirmée.
- **H6 sur la validation (descriptif) :** Friedman, blocs = graines : p = 0,23 (VGS-CNN) et 0,048 (VGS-LSTM) par permutation ; P01 au 3ᵉ et au 2ᵉ rang. Le test confirmatoire est réalisé sur le test (Phase 11).
- **Décision :** Phases 6 à 10 closes sur la validation ; rapport `docs/phase6_10_report.md` ; tableaux `results/tables/phase6_10/`, figures `results/figures/phase6_10/`.

## 2026-12-02 — Phase 11 : plan figé avant tout accès au test

- **Protocole :** section 9.1 ajoutée (modèles évalués, contrôles préalables, choix figés, test de Wilcoxon apparié par participant, familles H1–H4 et H6 avec correction de Holm, H7 sur la validation, coûts dans une même session, unicité de l'évaluation) ; historique mis à jour (section 12).
- **Décisions figées :** `results/tables/phase11/frozen_selection.json` (SHA-256 `8e4dae75f5c190b33684b6e50cdde0777eaa98ed8cac00bb626073eacea5bb30`), produit à partir de la validation : meilleur mono-vue E01 / E03, meilleure fusion E07 / E08, $P_{val}$ P04 / P02, $P_{stat}$ P01, meilleur réseau VGS-CNN-P04, poids des fusions tardives, B01 ($C$ = 0,1).
- **Outils :** `src/multiview_har/final_evaluation.py` (contrôles sur la validation, évaluation unique du test, coûts sur un même GPU et un même CPU, marqueur de fin) ; `src/multiview_har/final_analysis.py` (analyses du plan) ; `notebooks/14_final_evaluation_colab.ipynb` ; `tests/test_final_evaluation.py` (7 tests sur données synthétiques).
- **Test :** aucune prédiction n'a été calculée sur le test officiel ; l'évaluation est réalisée sur Colab, où se trouvent les checkpoints, après la publication de ce plan.

## 2026-12-02 — Correction : empreinte SHA-256 du fichier des décisions figées

- L'empreinte consignée dans l'entrée « Phase 11 : plan figé avant tout accès au test » (`8e4dae75…`) correspond à la copie locale écrite sous Windows avec des fins de ligne CRLF ; le fichier versionné, de contenu identique, est en LF. **Empreinte de référence (fichier versionné) : `5bbb2fd64a526cb624a1574b6fc2b5c5bdd4bd603798e1ac2ab41694dd1f6de1`**, identique à celle du fichier servi par GitHub.
- Le fichier est désormais écrit en LF sur tous les systèmes ; régénéré à partir de la campagne, il est inchangé (même empreinte). Aucune décision n'a été modifiée et le test n'a pas été consulté.

## 2026-12-02 — Phase 11 : adaptation matérielle avant tout accès au test

- **Contexte :** quota GPU gratuit de Colab épuisé ; aucun entraînement relancé ; le test n'a pas été consulté.
- **Faisabilité sur CPU (mesurée sur des entrées aléatoires, sans données) :** un passage complet sur 2 947 fenêtres prend de 0,29 à 0,53 s selon le type de modèle (CPU local, 4 threads) ; l'évaluation des 84 runs et la mesure des coûts tiennent en quelques minutes.
- **Décision (protocole, section 9.1, « Adaptation matérielle ») :** évaluation sur le CPU local (celui de la Phase 5), à partir des checkpoints téléchargés depuis Google Drive ; modèles, décisions figées (`5bbb2fd6…6de1`) et plan statistique inchangés. Contrôle de reproduction adapté : écart des probabilités de validation ≤ 10⁻⁴ et classes identiques, sauf fenêtres numériquement ambiguës (écart entre les deux plus fortes probabilités de la campagne ≤ 10⁻⁴), dénombrées. Coûts d'inférence de tous les réseaux et de B01 mesurés sur ce même CPU ; mesure sur GPU reportée à une session facultative, séparée de l'évaluation du test (notebook 14 réaffecté à cette seule mesure, sans labels ni métriques).
- **Code :** `final_evaluation.reproduction_check`, `prepare_campaign` (téléchargement Drive, une ou plusieurs archives, checkpoints des runs principaux uniquement), `run_gpu_costs` ; `campaign_report.extract` accepte les checkpoints et plusieurs archives ; tests : règle de reproduction, extraction, évaluation complète depuis une archive au format du téléchargement Drive.

## 2026-12-03 — Phase 11 : premier lancement arrêté avant le test, écart au protocole

- **Archive Google Drive :** `campaign-20261202T225459Z-1-001.zip` (non versionnée) ; zip intègre, 1 506 fichiers, 196 checkpoints dont les 84 des runs principaux, aucun manquant ; fichier des décisions figées conforme (SHA-256 `5bbb2fd6…6de1`, identique à la version publiée).
- **Premier lancement (CPU local, 4 threads) :** décisions figées conformes aux fichiers de la campagne ; contrôle de reproduction sur la validation **en échec pour 10 runs** (E03 graines 0 et 2, E08 graine 1, VGS-LSTM P04, P06, P07, P08, P09, P10 ×2) ; l'évaluation s'est arrêtée avant la première prédiction sur le test, comme prévu.
- **Diagnostic (validation uniquement) :** pour les 84 runs, classes prédites identiques (0 fenêtre modifiée sur 150 948 prédictions) et macro-F1 de validation recalculé identique ; écart maximal des probabilités : ≤ 8,3·10⁻⁷ pour les CNN, jusqu'à 3,0·10⁻³ pour les LSTM (médiane 6,3·10⁻⁵), par accumulation des arrondis sur les 128 pas récurrents (cuDNN sur GPU, implémentation CPU).
- **Décision (protocole, section 9.1, « Écart au protocole ») :** seuil de 10⁻⁴ sur les probabilités retiré ; critère sur les classes prédites conservé (fenêtres ambiguës seules admises) et étendu aux fusions tardives, recalculées sur la validation avec les poids figés ; écart des probabilités rapporté pour chaque run. Décision fondée sur la seule validation, publiée avant le second lancement ; modèles, décisions figées et plan statistique inchangés.

## 2026-12-03 — Phase 11 : évaluation finale unique sur le test (CPU local)

- **Lancement retenu :** commit `ea2942b`, CPU local (4 threads), décisions figées `5bbb2fd6…6de1` ; tentative précédente (arrêtée avant le test) effacée automatiquement ; marqueur de fin écrit à 2026-12-02T23:07:40Z (UTC).
- **Contrôles avant le test, tous réussis :** décisions conformes aux fichiers de la campagne ; 90/90 reproductions de validation (84 runs, 6 fusions tardives), 0 fenêtre modifiée, macro-F1 de validation identiques ; écart maximal des probabilités 3,0·10⁻³ (LSTM), 8,3·10⁻⁷ (CNN) ; B01 réajusté : 0,9069 retrouvé.
- **Test (macro-F1 moyen sur 3 graines) :** E01 0,9190 ; E02 0,8011 ; E03 0,8614 ; E04 0,5671 ; E05 0,9133 ; E06 0,9084 ; E07 0,9271 ; E08 0,8854 ; E09 0,9393 ; E10 0,8873 ; VGS-CNN 0,9195 (P10) à 0,9544 (P04) ; VGS-LSTM 0,8575 (P04) à 0,8955 (P08) ; B01 0,9267.
- **Coûts (même CPU, même session) :** 0,113 à 0,142 ms par fenêtre pour les réseaux à une entrée, 0,212 à 0,278 ms pour les modèles à deux encodeurs et les fusions tardives, 0,135 ms pour B01 (caractéristiques comprises). Inférence sur GPU non mesurée (limite d'utilisation gratuite de Colab) ; notebook 14 disponible pour une mesure ultérieure.
- **Fichiers :** tableaux `results/tables/phase11/` (résultats, contrôles, environnement, coûts) ; prédictions et archives dans `results/runs/` (non versionnés).

## 2026-12-03 — Phase 12 : analyse statistique préenregistrée

- **Tests appariés par participant (Wilcoxon exact, Holm) :** H1 confirmée (E01 vs E02 +0,112, E03 vs E04 +0,278 ; p Holm 0,0078) ; H2 non confirmée (E07 vs E01 +0,013, p Holm 0,36 ; E08 vs E03 +0,028, p Holm 0,11) ; H3 : différence significative pour E01/E03, E02/E04 et VGS-P01 (CNN meilleur ; p Holm 0,047, 0,023, 0,039), non significative pour les fusions précoce, intermédiaire et tardive ; H4 non confirmée, fusion précoce significativement meilleure que la fusion intermédiaire pour le LSTM (p Holm 0,047) ; H6 secondaire : $P_{val}$ vs P01 non significatif (p Holm 1,0) ; B01 vs VGS-CNN-P04 non significatif (+0,025, p = 0,30).
- **H6 principal (Friedman, blocs = graines, test) :** VGS-CNN significatif (Q = 19,65, p = 0,0023, p Holm = 0,0046, W = 0,73) ; VGS-LSTM non significatif (p = 0,31). Rang de P01 : 3ᵉ (CNN), 7ᵉ (LSTM).
- **H7 :** non confirmée (validation, préenregistrée : ρ = 0,61, p = 0,067 et ρ = −0,21, p = 0,56 ; test, secondaire : ρ = 0,08 et −0,41).
- **Exploratoire :** axes alignés sans effet ; variabilité entre participants (écart-type 0,06 à 0,15) supérieure à la variabilité entre graines (0,003 à 0,038) ; participants de test 9 et 10 les plus difficiles.
- **Rapport :** `docs/phase11_12_report.md` ; tableaux `results/tables/phase12/` ; figures `results/figures/phase11_12/`.

## 2026-12-03 — Phase 13 : finalisation

- README anglais mis à jour avec les résultats définitifs, validation et test distingués ; résultats principaux et verdicts des hypothèses mis en avant ; limites et écarts au protocole indiqués ; modifications manuelles de l'autrice conservées (sections « AI assistance » et « License » retirées du README ; fichier `LICENSE` et section sur la licence du dataset maintenus).
- Mesure de l'inférence sur GPU reportée (limite d'utilisation gratuite de Colab), sans effet sur les tests d'hypothèses.
- Projet terminé : toutes les phases du protocole exécutées, évaluation sur le test réalisée une seule fois.
