# MultiView-HAR

Classification multi-vue de séries temporelles multivariées issues de capteurs inertiels (accéléromètre et gyroscope) pour la reconnaissance d'activités humaines (Human Activity Recognition, HAR), sur le dataset public UCI HAR.

Le projet compare des architectures CNN 1D et LSTM, trois stratégies de fusion (Early, Intermediate, Late) et une étude du regroupement des variables (*Variable Grouping Study*) : les 10 façons de répartir les six variables inertielles en deux vues de trois, dont un regroupement guidé par les relations statistiques entre variables.

> **Statut : Phase 1 terminée (collecte et compréhension des données).** Aucun modèle n'a encore été entraîné : aucun résultat de classification n'est disponible.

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

Les données ne sont pas versionnées dans ce dépôt (voir `data/`).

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
├── data/
│   ├── raw/                # dataset téléchargé, jamais modifié (non versionné)
│   └── processed/          # tenseurs préparés (non versionné)
├── docs/
│   ├── protocol.md         # protocole scientifique et hypothèses
│   └── experiment_log.md   # journal des décisions et des résultats
├── notebooks/              # notebooks numérotés par étape
│   └── 01_data_overview.ipynb  # exploration initiale des données (Phase 1)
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

### Notebooks

Les notebooks s'exécutent avec le Python du `.venv`, enregistré une fois comme kernel Jupyter. La seconde commande réexécute un notebook de haut en bas et régénère ses sorties :

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name multiview-har --display-name "Python 3.12 (MultiView-HAR)"
.\.venv\Scripts\python.exe -m nbconvert --to notebook --execute --inplace notebooks/01_data_overview.ipynb --ExecutePreprocessor.kernel_name=multiview-har
```

## Exécution sur Google Colab (GPU)

Les entraînements sont exécutés sur Google Colab. Le protocole d'exécution (récupération du code, montage de Google Drive, vérification des versions) sera documenté en Phase 4.

Sur Colab, ne pas installer `requirements.txt` : PyTorch avec CUDA y est déjà installé. Vérifier simplement les versions avec `python -m pytest tests/test_environment.py`.

## Avancement

| Phase | Contenu | Statut |
|---|---|---|
| 0 | Initialisation | terminée |
| 1 | Collecte et compréhension des données | terminée |
| 2 | Analyse exploratoire | à faire |
| 3 | Prétraitement et partitions | à faire |
| 4 | Préparation PyTorch | à faire |
| 5 | Baseline Machine Learning | à faire |
| 6 | Architectures mono-vue (E01–E04) | à faire |
| 7 | Early Fusion (E05–E06) | à faire |
| 8 | Intermediate Fusion (E07–E08) | à faire |
| 9 | Late Fusion (E09–E10) | à faire |
| 10 | Étude du regroupement des variables (VGS) | à faire |
| 11 | Benchmarking expérimental | à faire |
| 12 | Analyse des résultats | à faire |
| 13 | Documentation finale | à faire |

## Référence du dataset

Davide Anguita, Alessandro Ghio, Luca Oneto, Xavier Parra et Jorge L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013), Bruges, Belgique, 2013.

Selon le README du dataset, toute publication utilisant ces données doit citer la référence ci-dessus, et tout usage commercial est interdit.
