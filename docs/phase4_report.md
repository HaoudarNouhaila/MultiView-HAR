# Rapport de la Phase 4 — Pipeline PyTorch

> **Statut : phase validée.** Pipeline vérifié en local (CPU) et sur Colab (GPU Tesla T4). La première exécution sur GPU a révélé un défaut de gestion des périphériques lors de l'évaluation d'un modèle rechargé ; après correction et ajout de tests de non-régression (section 8), la réexécution complète sur GPU a réussi : 100 tests sur 100, sans test ignoré (section 7). Aucune expérience officielle n'a été lancée ; les scores des *smoke tests* ne sont pas des résultats expérimentaux.

## 1. Objectifs et sous-étapes

Construire un pipeline unique d'apprentissage et d'évaluation, commun à toutes les expériences du protocole (mono-vue, fusions précoce, intermédiaire et tardive, VGS), qui respecte le découpage par participants, les paramètres de standardisation de la Phase 3, la comparaison équitable entre architectures et la traçabilité des runs.

| Sous-étape | Contenu |
|---|---|
| 4.1 | Reproductibilité (graines, déterminisme), métriques du protocole, suivi des runs |
| 4.2 | Chargement vérifié des données, Dataset, DataLoader, entrées de chaque expérience, dispositions des tenseurs |
| 4.3 | Entraînement, validation, arrêt précoce, checkpoints, évaluation, temps d'inférence |
| 4.4 | Tests unitaires et *smoke tests* sur les données réelles (`notebooks/08_pipeline_checks.ipynb`) |
| 4.5 | Préparation sécurisée de Colab et de Google Drive (`notebooks/09_colab_setup.ipynb`) |
| 4.6 | Documentation, audit, fusion et publication |

## 2. Architecture du pipeline

```
data/processed/uci_har_standardized.npz          (Phase 3, float32, standardisé sur l'entraînement)
   │  load_verified_arrays : contrôle SHA-256 de chaque tableau contre results/tables/phase3/processed_arrays.csv
   ▼
select_inputs(arrays, split, input_name)          → tuple de vues (N, 128, C)
   ▼
WindowDataset(views, labels, subjects, layout)    → échantillon (vues, label, participant)
   ▼                                                 layout : (128, C) « time_major » ou (C, 128) « channel_major »
make_loaders(..., seed)                           → train (mélangé, générateur dédié), validation ; test seulement sur demande
   ▼
train(model_factory, TrainingConfig, arrays)      → set_seed → modèle → epochs → validation → arrêt précoce
   ▼                                                 restauration de la meilleure epoch
dossier du run : config, environnement, résumé, courbes, métriques, probabilités de validation, checkpoint
```

**Convention des modèles :** `model(*vues) → logits (B, 6)`. Un modèle mono-vue ou de fusion précoce reçoit une vue, un modèle à deux vues (fusion intermédiaire, VGS) en reçoit deux.

## 3. Modules, classes et fonctions

| Module | Éléments principaux | Rôle |
|---|---|---|
| `reproducibility.py` | `set_seed`, `configure_determinism`, `make_generator`, `seed_worker` | Graines Python, NumPy et PyTorch ; algorithmes déterministes (`CUBLAS_WORKSPACE_CONFIG` sur GPU) ; générateur dédié au mélange des batchs |
| `metrics.py` | `classification_metrics`, `per_subject_macro_f1` | Macro-F1, accuracy, macro-précision, macro-rappel, micro-F1, F1 par classe, matrice de confusion ; macro-F1 par participant |
| `tracking.py` | `runs_root`, `create_run_directory`, `environment_info`, `git_state`, `write_json` | Dossier unique par run ; versions, matériel, commit, sans donnée personnelle |
| `torch_data.py` | `INPUTS`, `load_verified_arrays`, `select_inputs`, `WindowDataset`, `make_loaders`, `check_disjoint_subjects` | Entrées de chaque expérience, dispositions, alignement, protections contre la fuite |
| `training.py` | `TrainingConfig`, `train`, `evaluate`, `evaluate_split`, `load_checkpoint`, `count_parameters`, `measure_inference_time` | Boucle générique, sélection sur la validation, test protégé |
| `smoke.py` | `TinyConv1d`, `TinyLSTM`, `TinyTwoView`, `run_smoke_tests` | Mini-modèles et *smoke tests* (non expérimentaux) |

## 4. Structure et dimensions des tenseurs

| Entrée (`input_name`) | Expériences | Vues d'un batch, `time_major` | Vues d'un batch, `channel_major` |
|---|---|---|---|
| `acc`, `gyro` | E01–E04 (et modèles mono-vue de E09, E10) | (B, 128, 3) | (B, 3, 128) |
| `early_fusion` | E05, E06 | (B, 128, 6) | (B, 6, 128) |
| `two_views` | E07, E08 | (B, 128, 3) + (B, 128, 3) | (B, 3, 128) + (B, 3, 128) |
| `P01` à `P10` | VGS | (B, 128, 3) + (B, 128, 3) | (B, 3, 128) + (B, 3, 128) |
| `body_acc` | expérience complémentaire | (B, 128, 3) | (B, 3, 128) |

Signaux en float32, labels en int64 (0 à 5), participants en int64. `time_major` correspond à `torch.nn.LSTM(batch_first=True)` ; `channel_major` à `torch.nn.Conv1d`. L'ordre des variables de `early_fusion` est $a_x, a_y, a_z, g_x, g_y, g_z$ ; les vues de la VGS suivent `PARTITIONS` (protocole, section 5.1). Ensembles : entraînement 5 555 fenêtres, validation 1 797, test 2 947.

## 5. Dataset et DataLoader

- **`WindowDataset`** reçoit des vues `(N, 128, C)`, les labels et les participants ; il vérifie leur alignement sur le premier axe, applique une fois la permutation demandée (copie contiguë) et renvoie `(vues, label, participant)`. Le participant accompagne chaque échantillon pour les analyses par participant (protocole, sections 8 et 9).
- **`make_loaders`** vérifie que les participants des ensembles sont disjoints, construit le chargeur d'entraînement mélangé par un générateur initialisé avec la graine du run, et le chargeur de validation sans mélange. Le chargeur de test n'est construit que si `include_test=True` (évaluation finale, protocole, section 4).
- **Appariement par graine :** l'ordre des batchs ne dépend que de la graine et du nombre de fenêtres ; il est donc identique pour les 10 partitions de la VGS et pour toutes les entrées d'un même ensemble. Comme le modèle est créé juste après `set_seed`, une même architecture reçoit les mêmes poids initiaux quelle que soit la partition (vérifié par les tests et le notebook 08).

## 6. Entraînement et évaluation

- **Entraînement :** entropie croisée ; optimiseur Adam ou AdamW ; écrêtage optionnel de la norme du gradient (utile aux LSTM). Après chaque epoch : évaluation de la validation, enregistrement de la perte d'entraînement, de la perte et du macro-F1 de validation, de l'accuracy et de la durée.
- **Sélection :** meilleure epoch = macro-F1 de validation le plus élevé (amélioration stricte, la plus précoce en cas d'égalité) ; arrêt précoce après `patience` epochs sans amélioration ; restauration des poids de la meilleure epoch.
- **Évaluation :** probabilités (softmax), prédictions, métriques du protocole, macro-F1 par participant. `evaluate_split(..., "test")` lève une erreur sauf avec `allow_test=True`.
- **Sorties d'un run :** `config.json`, `environment.json`, `summary.json` (paramètres entraînables, meilleure epoch, nombre d'epochs, arrêt précoce, durée, scores de validation), `history.csv`, `validation_metrics.json`, `validation_predictions.npz` (probabilités, utilisées par la fusion tardive E09/E10), `checkpoint_best.pt`.
- **Règle des périphériques :** l'entraînement utilise `config.device` (`auto` : CUDA si disponible). L'évaluation, l'inférence et le rechargement suivent une règle unique (`place_model`) : sans périphérique explicite, les données sont envoyées sur le périphérique du modèle ; avec un périphérique explicite, le modèle y est d'abord déplacé. Les checkpoints sont lus sur le CPU puis placés sur le périphérique demandé, ce qui permet de recharger sur CPU un modèle entraîné sur GPU, et inversement.
- **Coût :** `count_parameters` ; `measure_inference_time` (médiane de 3 passages complets après un passage d'échauffement ; synchronisation CUDA ; taille de batch et threads enregistrés).
- **Hyperparamètres :** les valeurs de `TrainingConfig` sont des valeurs par défaut du pipeline ; les valeurs expérimentales sont fixées en Phase 6 (et en Phase 10 pour la VGS), identiques pour toutes les expériences comparées.

## 7. Configuration de Colab et de Google Drive

**Accès au dépôt privé sans exposer de jeton.** Jeton GitHub *fine-grained* limité au dépôt `MultiView-HAR` en lecture seule, stocké dans les secrets Colab (`GITHUB_TOKEN`). Le notebook le transmet à Git par une fonction d'identification qui lit une variable d'environnement du seul processus Git : il n'est ni écrit sur disque, ni placé dans l'URL du dépôt, ni affiché, et il est masqué dans les messages d'erreur. Le notebook vérifie que l'URL du dépôt et `.git/config` ne contiennent aucun identifiant. Le mécanisme a été vérifié localement avec un jeton factice (`git credential fill`).

**Manipulations manuelles (une seule fois).**
1. *GitHub → Settings → Developer settings → Personal access tokens → Fine-grained tokens → Generate new token* : nom explicite, expiration courte (30 à 90 jours), *Resource owner* = compte propriétaire, *Repository access* = *Only select repositories* → `MultiView-HAR`, *Repository permissions* → *Contents : Read-only* (la permission *Metadata : Read-only* est ajoutée automatiquement). Copier le jeton, qui n'est affiché qu'une fois.
2. Dans Colab : *Fichier → Importer un notebook* → `notebooks/09_colab_setup.ipynb` depuis une copie locale du dépôt.
3. Panneau *Secrets* (icône de clé) → *Ajouter un secret* : nom `GITHUB_TOKEN`, valeur = jeton ; activer l'accès pour ce notebook.
4. *Exécution → Modifier le type d'exécution → GPU T4*.
5. *Exécution → Tout exécuter* ; autoriser le montage de Google Drive.
6. Révoquer le jeton sur GitHub à la fin du projet ou s'il a pu être exposé.

**Contenu du notebook 09.** GPU et versions ; montage de Google Drive et dossier `MyDrive/MultiView-HAR/runs` (variable `MULTIVIEW_HAR_RUNS`) ; clonage ou mise à jour du dépôt ; installation du package sans dépendances (`pip install -e . --no-deps`, sans réinstaller PyTorch) et contrôle des versions ; téléchargement vérifié du dataset et régénération du prétraitement, avec comparaison des 15 empreintes SHA-256 au manifeste local ; suite de tests ; *smoke test* en CUDA avec contrôle de reproductibilité ; résumé à reporter dans le journal.

**Arrêt en cas d'échec.** Les commandes du notebook passent par une fonction `run` qui affiche leur sortie et lève une erreur si leur code de retour est non nul ; l'exécution complète (*Tout exécuter*) s'arrête donc à la première commande en échec. Les commandes `!` d'IPython, qui ne s'interrompent pas en cas d'échec, ont été retirées. Le *smoke test* lève également une erreur s'il n'est pas reproductible.

**Résultats obtenus sur Colab (commit `ba21adb`, exécution du 2026-12-02).**

| Contrôle | Résultat |
|---|---|
| Matériel et versions | Tesla T4 (15 360 Mio), Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, CUDA disponible |
| Google Drive | monté ; dossier des runs créé |
| Accès au dépôt privé | clonage réussi ; URL du dépôt sans identifiant ; jeton absent de `.git/config` |
| Tests d'environnement | 8/8 |
| Reproductibilité du prétraitement | 15/15 empreintes SHA-256 identiques au manifeste local |
| Suite de tests | 94 réussis, 1 échec : `test_training_learns_saves_and_is_reproducible` (`RuntimeError: Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor) should be the same`) |
| *Smoke test* CUDA | cinq cas exécutés, pertes en baisse ; deux exécutions de même graine identiques sur GPU ; runs écrits sur Google Drive |

**Analyse de l'échec.** Le test recharge le checkpoint dans un modèle créé sur le CPU, puis appelle `evaluate_split`, qui déterminait le périphérique à partir de `config.device` (`auto`, donc CUDA sur Colab) et y envoyait les données, sans déplacer le modèle. En local, `auto` désignant le CPU, le défaut restait invisible. Il s'agit d'un défaut du pipeline, et non du test : l'évaluation doit suivre le périphérique du modèle. La correction et les tests de non-régression sont décrits en section 8.

**Réexécution complète après correction (commit `947e264`, notebook 09 corrigé, nouvel environnement d'exécution).**

| Contrôle | Résultat |
|---|---|
| Matériel et versions | Tesla T4 (15 360 Mio), pilote NVIDIA 580.82.07, Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, CUDA disponible |
| Google Drive | monté ; runs écrits dans les dossiers `SMOKE-CNN`, `SMOKE-LSTM` et `SMOKE-TWO-VIEW` |
| Accès au dépôt privé | URL du dépôt sans identifiant ; jeton absent de `.git/config` |
| Tests d'environnement | 8/8 |
| Reproductibilité du prétraitement | 15/15 empreintes SHA-256 identiques au manifeste local |
| Suite de tests | **100 réussis**, aucun échec, aucun test ignoré (dont les trois combinaisons CUDA du rechargement entre périphériques) ; 44,8 s |
| *Smoke test* CUDA | cinq cas réussis ; deux exécutions de même graine identiques sur GPU ; aucune interruption du notebook |

Pertes d'entraînement du *smoke test* sur GPU (première → dernière epoch) : CNN `acc` 1,7110 → 1,6240 ; LSTM `gyro` 1,7859 → 1,7723 ; CNN `early_fusion` 1,7869 → 1,7546 ; deux vues `two_views` 1,7040 → 1,6083 ; deux vues `P02` 1,7273 → 1,6338. Ces valeurs coïncident, à la précision affichée (4 décimales), avec celles obtenues en local sur CPU ; l'égalité bit à bit entre CPU et GPU n'a pas été vérifiée et n'est pas attendue en général.

## 8. Résultats des tests et des smoke tests (local, CPU)

- **Tests (après correction) :** 100 tests ; en local, 97 réussis et 3 ignorés faute de GPU (combinaisons CUDA du test de rechargement entre périphériques, exécutées sur Colab). `tests/test_pipeline.py` en compte 21 : graines et générateurs ; métriques sur des cas calculés à la main (macro-F1 = (0,8 + 2/3 + 4)/6) ; métadonnées sans information personnelle ; vues des 15 entrées ; dispositions et alignement ; absence de chargeur de test par défaut ; refus des participants partagés ; ordre des batchs identique entre partitions à graine égale ; détection d'un tableau modifié ; propagation avant et arrière (CNN, LSTM, deux vues) ; poids initiaux identiques à graine égale ; apprentissage d'un problème synthétique séparable (macro-F1 de validation > 0,9), sauvegarde et rechargement du checkpoint, reproductibilité de l'historique ; arrêt précoce et protection du test ; mesure du temps d'inférence ; chargement vérifié des données réelles pour toutes les entrées.
- **Notebook 08 (données réelles) :** 15 tableaux conformes au manifeste ; batchs `(64, 128, C)` et `(64, C, 128)` pour les 15 entrées ; 7 contrôles d'alignement, d'appariement et de fuite satisfaits ; gradients finis et non nuls pour les trois types de modèles.
- **Smoke test d'entraînement** (1 024 fenêtres d'entraînement, 512 de validation, 2 epochs, CPU) : cinq cas exécutés sans erreur, perte d'entraînement en baisse (par exemple 1,711 → 1,624 pour le CNN mono-vue) ; deux exécutions de même graine donnent des historiques identiques ; les mêmes valeurs sont obtenues par la commande `python -m multiview_har.smoke` et par le notebook. Macro-F1 de 0,08 à 0,26 : **valeurs sans portée expérimentale**.
- **Difficultés rencontrées et corrections :** (1) le macro-F1 par participant moyennait d'abord les 6 classes même si un participant n'en présentait que certaines (classes absentes comptées à 0) ; la moyenne porte désormais sur les classes présentes ; (2) le test d'apprentissage synthétique exigeait plus d'epochs (40) pour que le mini-modèle sépare les 6 niveaux ; le critère (macro-F1 > 0,9) a été conservé ; (3) deux runs créés dans la même microseconde obtenaient le même nom de dossier (résolution de l'horloge système), ce qui faisait échouer la création du second : un suffixe `_1`, `_2`, … est désormais ajouté en cas de collision, sans jamais écraser un run existant, et le test crée 20 dossiers consécutifs pour vérifier ce cas ; (4) révélé sur Colab : l'évaluation d'un modèle rechargé sur le CPU envoyait les données sur le GPU désigné par `config.device` ; l'évaluation, l'inférence et le rechargement suivent désormais la règle de `place_model` (section 6).
- **Tests de non-régression des périphériques :** (a) un modèle sur CPU évalué avec une configuration indiquant `cuda` reste évalué sur son périphérique (ce test échoue avec l'ancien code sur toute machine : en local, `Torch not compiled with CUDA enabled`) ; (b) entraînement, rechargement du checkpoint et évaluation pour les quatre combinaisons {CPU, CUDA} × {CPU, CUDA}, avec prédictions identiques et probabilités égales à 10⁻⁴ près, déplacement explicite d'un modèle par `evaluate(..., device=...)`, mesure du temps d'inférence sur le périphérique du modèle ; (c) le test d'origine recharge le checkpoint sur le périphérique d'entraînement et compare les prédictions exactement.

## 9. Limites et décisions pour la Phase 5

**Limites.**
- La validation sur GPU porte sur des mini-modèles et sur une session Colab ; la reproductibilité des entraînements réels sur GPU sera vérifiée sur les runs des Phases 6 à 10 (deux exécutions de même graine).
- Le déterminisme sur GPU est demandé avec avertissements (`warn_only=True`) : une opération sans version déterministe serait signalée sans arrêt ; tout non-déterminisme résiduel sera documenté (protocole, section 7).
- Un run interrompu sur Colab doit être relancé depuis le début (pas de reprise en cours d'entraînement) ; la durée des entraînements sur UCI HAR rend cette limite acceptable.
- Les mini-modèles ne préjugent pas des architectures des Phases 6 à 10.

**Décisions pour la Phase 5 (baseline B01).**
- Utiliser le même découpage et les mêmes ensembles (tableaux prétraités vérifiés), sans le test pour aucun choix.
- Réutiliser `descriptors.py` (Phase 2.5) pour les caractéristiques statistiques, `metrics.py` pour les métriques et `tracking.py` pour l'enregistrement des runs.
- Sélectionner les hyperparamètres de la baseline sur la seule validation, et documenter toute décision dans le journal avant l'évaluation finale.

## 10. Fichiers, reproductibilité, confidentialité et publication

- **Fichiers créés :** `src/multiview_har/` (`reproducibility.py`, `metrics.py`, `tracking.py`, `torch_data.py`, `training.py`, `smoke.py`) ; `tests/test_pipeline.py` ; `notebooks/08_pipeline_checks.ipynb` ; `notebooks/09_colab_setup.ipynb` ; présent rapport.
- **Fichiers modifiés :** `docs/protocol.md` (sections 7, 8, 11 et 12), `docs/experiment_log.md`, `README.md` ; après la vérification sur Colab : `src/multiview_har/training.py` (règle des périphériques), `tests/test_pipeline.py` (non-régression), `notebooks/09_colab_setup.ipynb` (arrêt en cas d'échec).
- **Reproductibilité :** historiques identiques pour deux exécutions de même graine ; mêmes résultats de *smoke test* entre la commande et le notebook ; seules les durées varient d'une exécution à l'autre.
- **Confidentialité :** aucun jeton manipulé ni versionné ; métadonnées des runs sans nom de machine, nom d'utilisateur ni chemin absolu ; dossiers de runs (`results/runs/`) non versionnés.
- **Publication :** dépôt privé, branche `main` uniquement ; le détail de l'audit est consigné dans le journal. Version validée sur GPU : commit `947e264`.
