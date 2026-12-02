# MultiView-HAR

Classification multi-vue de séries temporelles multivariées issues de capteurs inertiels (accéléromètre et gyroscope) pour la reconnaissance d'activités humaines (Human Activity Recognition, HAR), sur le dataset public UCI HAR.

Le projet compare des architectures CNN 1D et LSTM, trois stratégies de fusion (Early, Intermediate, Late) et une étude du regroupement des variables (*Variable Grouping Study*) : les 10 façons de répartir les six variables inertielles en deux vues de trois, dont un regroupement guidé par les relations statistiques entre variables.

> **Statut : Phase 5 terminée (baseline B01) ; Phases 6 à 10 préparées, campagne GPU à exécuter.** Seuls des résultats de validation sont disponibles ; le test est réservé à l'évaluation finale (Phase 11). B01 (régression logistique sur 82 caractéristiques statistiques) : macro-F1 de validation 0,9069 ([rapport](docs/phase5_report.md)). Campagne des Phases 6 à 10 : [docs/training_campaign.md](docs/training_campaign.md).

## Questions de recherche

- **RQ1** — Quel capteur fournit les informations les plus discriminantes pour reconnaître les activités humaines ?
- **RQ2** — La fusion de l'accéléromètre et du gyroscope améliore-t-elle les performances par rapport aux approches mono-vue ?
- **RQ3** — Quelle architecture est la plus adaptée aux séries temporelles étudiées : CNN 1D ou LSTM ?
- **RQ4** — Quelle stratégie de fusion est la plus efficace : Early, Intermediate ou Late Fusion ?
- **RQ5** — Quels sont les compromis entre performances prédictives, complexité et coût computationnel ?
- **RQ6** — Comment la répartition initiale des variables entre les vues influence-t-elle les performances de classification ?
- **RQ7** — Les relations statistiques entre les variables permettent-elles d'identifier des regroupements plus performants ?

Les hypothèses associées et le protocole expérimental sont décrits dans [docs/protocol.md](docs/protocol.md).

## Données

[UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) : 30 participants, 6 activités, signaux échantillonnés à 50 Hz et découpés en fenêtres de 128 mesures (2,56 s, chevauchement de 50 %). Les nombres de participants (21 en train, 9 en test, disjoints), de fenêtres (7 352 + 2 947 = 10 299), d'activités et la longueur des fenêtres ont été vérifiés sur les fichiers (Phase 1.1), de même que le chevauchement de 50 % entre fenêtres consécutives d'un même enregistrement (Phase 1.2d) ; la fréquence d'échantillonnage provient de la documentation officielle.

Seuls les fichiers **Inertial Signals** (déjà filtrés et segmentés par les auteurs du dataset) sont utilisés :

| Vue | Canaux | Unité | Forme d'un ensemble |
|---|---|---|---|
| Vue 1 — accéléromètre | `total_acc_x`, `total_acc_y`, `total_acc_z` | g | (N, 128, 3) |
| Vue 2 — gyroscope | `body_gyro_x`, `body_gyro_y`, `body_gyro_z` | rad/s | (N, 128, 3) |

**Découpage :** les 21 participants du train officiel sont répartis en 16 participants d'entraînement et 5 participants de validation (8, 14, 21, 25, 27), selon une règle fixée avant toute analyse (`src/multiview_har/splits.py`) ; les 9 participants du test officiel ne sont évalués qu'une fois, en fin de campagne (protocole, section 4).

Les données ne sont pas versionnées dans ce dépôt (voir `data/`).

## Analyse exploratoire : principaux constats (Phase 2)

Constats descriptifs, obtenus sur les 16 participants d'entraînement ; ils orientent les hypothèses sans remplacer les expériences. Rapport détaillé : [docs/phase2_report.md](docs/phase2_report.md).

- L'accéléromètre informe surtout par son niveau (orientation de la gravité : 44 % à 74 % de sa variance expliqués par l'activité), le gyroscope par sa dynamique interne aux fenêtres (79 % à 98 % de sa variance) — [notebook 02](notebooks/02_distributions_and_subjects.ipynb).
- Période du pas ≈ 0,56–0,60 s et du cycle de marche ≈ 1,10–1,19 s ; filtres documentés (20 Hz, séparation de la gravité à 0,3 Hz) vérifiés — [notebook 03](notebooks/03_frequency_analysis.ipynb).
- Les axes du gyroscope suivent le même ordre que ceux de l'accéléromètre, avec une convention de signe de rotation inversée — [notebook 04](notebooks/04_sensor_frame_consistency.ipynb).
- Le regroupement le plus cohésif selon les dépendances statistiques est le regroupement naturel par capteur (P01), de façon stable entre participants ; c'est aussi celui dont les vues sont le moins redondantes — [notebook 05](notebooks/05_variable_dependencies.ipynb).
- Avec des descripteurs simples, l'accéléromètre sépare chaque paire d'activités au moins aussi bien que le gyroscope ; la variabilité entre participants est la principale difficulté, notamment pour SITTING / STANDING — [notebook 06](notebooks/06_view_complementarity.ipynb).

## Expériences prévues

| ID | Architecture | Entrée | Fusion |
|---|---|---|---|
| B01 | Régression logistique ou Random Forest sur features statistiques | à définir (Phase 5) | — |
| E01 / E02 | CNN 1D | accéléromètre / gyroscope | mono-vue |
| E03 / E04 | LSTM | accéléromètre / gyroscope | mono-vue |
| E05 / E06 | CNN 1D / LSTM | acc + gyro (N, 128, 6) | Early |
| E07 / E08 | CNN 1D / LSTM | deux encodeurs | Intermediate |
| E09 / E10 | CNN 1D / LSTM | modèles mono-vue | Late |
| VGS-CNN-P01…P10 / VGS-LSTM-P01…P10 | CNN 1D / LSTM : encodeurs spécifiques + encodeur partagé + classifieur | 10 partitions des 6 variables en 2 vues de 3 | regroupement des variables |

Les 10 partitions (P01 = regroupement naturel par capteur, P02–P10 = regroupements mixtes) et le critère de regroupement statistique sont définis dans [docs/protocol.md](docs/protocol.md), section 5.

## Structure du projet

```
MultiView-HAR/
├── README.md               # présentation du projet
├── pyproject.toml          # déclaration du package Python et configuration de pytest
├── requirements.txt        # bibliothèques scientifiques, versions épinglées (= Colab)
├── requirements-dev.txt    # outils de développement locaux (JupyterLab, pytest)
├── configs/
│   └── standardization.json  # paramètres de standardisation (Phase 3)
├── data/
│   ├── raw/                # dataset téléchargé, jamais modifié (non versionné)
│   └── processed/          # tenseurs préparés (non versionné)
├── docs/
│   ├── protocol.md         # protocole scientifique et hypothèses
│   ├── experiment_log.md   # journal des décisions et des résultats
│   ├── phase2_report.md    # rapport de l'analyse exploratoire (Phase 2)
│   ├── phase3_report.md    # rapport du prétraitement (Phase 3)
│   ├── phase4_report.md    # rapport du pipeline PyTorch (Phase 4)
│   ├── phase5_report.md    # rapport de la baseline B01 (Phase 5)
│   └── training_campaign.md  # inventaire et exécution de la campagne GPU (Phases 6 à 10)
├── notebooks/              # notebooks numérotés par étape
│   ├── 01_data_overview.ipynb                # exploration initiale (Phase 1)
│   ├── 02_distributions_and_subjects.ipynb   # distributions, échelles, effet participant (Phase 2.1)
│   ├── 03_frequency_analysis.ipynb           # spectres, cadence, filtres documentés (Phase 2.2)
│   ├── 04_sensor_frame_consistency.ipynb     # repère commun accéléromètre / gyroscope (Phase 2.3)
│   ├── 05_variable_dependencies.ipynb        # dépendances et score de cohésion des partitions (Phase 2.4)
│   ├── 06_view_complementarity.ipynb         # complémentarité discriminante des vues (Phase 2.5)
│   ├── 07_preprocessing.ipynb                # standardisation, encodage, contrôles de fuite (Phase 3)
│   ├── 08_pipeline_checks.ipynb              # vérifications et smoke tests du pipeline PyTorch (Phase 4)
│   ├── 09_colab_setup.ipynb                  # préparation et vérification d'une session Colab GPU (Phase 4)
│   ├── 10_baselines.ipynb                    # baseline B01 : caractéristiques, grilles, sélection (Phase 5)
│   └── 11_training_campaign_colab.ipynb      # campagne GPU automatique des Phases 6 à 10 (Colab)
├── results/
│   ├── figures/            # figures retenues (versionnées)
│   ├── tables/             # tableaux de résultats (versionnés)
│   └── runs/               # sorties brutes par run (non versionnées, sur Google Drive)
├── src/multiview_har/      # code réutilisable du projet
└── tests/                  # tests automatiques (pytest)
```

## Installation locale (Windows, CPU)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
.\.venv\Scripts\python.exe -c "from multiview_har.data import download_uci_har; download_uci_har()"
.\.venv\Scripts\python.exe -m pytest -v
```

`download_uci_har()` télécharge l'archive officielle dans `data/raw/`, vérifie ses empreintes SHA-256 (archive et archive interne) et extrait les fichiers. Un second appel ne retélécharge rien si les fichiers présents sont valides.

### Données prétraitées

```powershell
.\.venv\Scripts\python.exe -m multiview_har.preprocessing
```

La commande standardise chaque variable avec les statistiques des 16 participants d'entraînement (paramètres : `configs/standardization.json`), encode les labels de 0 à 5 et écrit `data/processed/uci_har_standardized.npz` (entraînement, validation, test ; float32). Les empreintes SHA-256 attendues des tableaux sont listées dans `results/tables/phase3/processed_arrays.csv`.

### Pipeline PyTorch

`multiview_har.torch_data` (Dataset et DataLoader pour chaque entrée : `acc`, `gyro`, `early_fusion`, `two_views`, `body_acc`, `P01` à `P10`, en disposition `(B, 128, C)` ou `(B, C, 128)`), `multiview_har.training` (entraînement avec arrêt précoce sur le macro-F1 de validation, checkpoints, temps d'inférence), `multiview_har.metrics` et `multiview_har.tracking` (dossier de chaque run). Vérification rapide, sans résultat expérimental :

```powershell
.\.venv\Scripts\python.exe -m multiview_har.smoke --device cpu
```

### Notebooks

Les notebooks s'exécutent avec le Python du `.venv`, enregistré une fois comme kernel Jupyter. La seconde commande réexécute un notebook de haut en bas et régénère ses sorties (même commande pour les notebooks 02 à 07, qui écrivent aussi leurs figures et tables dans `results/figures/` et `results/tables/`) :

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name multiview-har --display-name "Python 3.12 (MultiView-HAR)"
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_data_overview.ipynb --ExecutePreprocessor.kernel_name=multiview-har
```

## Exécution sur Google Colab (GPU)

Les entraînements sont exécutés sur Google Colab avec `notebooks/09_colab_setup.ipynb` : vérification du GPU, montage de Google Drive (dossier des runs désigné par `MULTIVIEW_HAR_RUNS`), récupération du dépôt privé par un jeton GitHub en lecture seule stocké dans les secrets Colab (`GITHUB_TOKEN`, jamais écrit ni affiché), régénération des données prétraitées avec contrôle des empreintes SHA-256, suite de tests et smoke test en CUDA. Procédure détaillée : `docs/phase4_report.md`, section 7. La campagne des Phases 6 à 10 (196 entraînements, reprise automatique, sauvegarde sur Google Drive) se lance avec `notebooks/11_training_campaign_colab.ipynb` : voir `docs/training_campaign.md`.

Sur Colab, ne pas installer `requirements.txt` : PyTorch avec CUDA y est déjà installé. Vérifier simplement les versions avec `python -m pytest tests/test_environment.py`.

## Avancement

| Phase | Contenu | Statut |
|---|---|---|
| 0 | Initialisation | terminée |
| 1 | Collecte et compréhension des données | terminée |
| 2 | Analyse exploratoire | terminée |
| 3 | Prétraitement et partitions | terminée |
| 4 | Préparation PyTorch | terminée (validée sur GPU Colab) |
| 5 | Baseline Machine Learning | terminée (validation) |
| 6 | Architectures mono-vue (E01–E04) | préparée, exécution GPU en attente |
| 7 | Early Fusion (E05–E06) | préparée, exécution GPU en attente |
| 8 | Intermediate Fusion (E07–E08) | préparée, exécution GPU en attente |
| 9 | Late Fusion (E09–E10) | préparée, dépend des expériences E01–E04 |
| 10 | Étude du regroupement des variables (VGS) | préparée, exécution GPU en attente |
| 11 | Benchmarking expérimental | à faire |
| 12 | Analyse des résultats | à faire |
| 13 | Documentation finale | à faire |

## Référence du dataset

Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra et Jorge L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013), Bruges, Belgique, 2013.

Selon le README du dataset, toute publication utilisant ces données doit citer la référence ci-dessus, et tout usage commercial est interdit.
