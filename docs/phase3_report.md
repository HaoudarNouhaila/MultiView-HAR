# Rapport de la Phase 3 — Prétraitement des données

> **Statut :** prétraitement figé ; aucun modèle entraîné. Les résultats proviennent de `notebooks/07_preprocessing.ipynb` et de `src/multiview_har/preprocessing.py`.

## 1. Objectifs et sous-étapes

Transformer les signaux bruts en tenseurs prêts pour l'apprentissage, sans fuite d'information entre ensembles, en appliquant les décisions des Phases 1 et 2 :

| Sous-étape | Contenu |
|---|---|
| 3.1 | Module de prétraitement, estimation des paramètres de standardisation sur les participants d'entraînement, tests |
| 3.2 | Application aux trois ensembles, conversion float32, encodage des labels, sauvegarde reproductible |
| 3.3 | Contrôles : distributions avant et après, précision, conservation de l'orientation, absence de fuite, structures pour les modèles |
| 3.4 | Documentation (protocole, README, journal, présent rapport) |

**Données.** Découpage de la Phase 2.0 : entraînement (16 participants, 5 555 fenêtres), validation (participants 8, 14, 21, 25, 27 ; 1 797 fenêtres), test officiel (9 participants, 2 947 fenêtres). Canaux traités : `total_acc` et `body_gyro` (variables des modèles), `body_acc` (expérience complémentaire du protocole). Le test est chargé uniquement pour lui appliquer les paramètres figés et vérifier sa structure.

## 2. Méthodes et formules

**Standardisation par variable.** Pour chaque canal $c$, sur l'ensemble des mesures des $N$ fenêtres d'entraînement ($T = 128$ mesures par fenêtre) :

$$\mu_c = \frac{1}{NT}\sum_{i=1}^{N}\sum_{t=1}^{T} x_{i,t,c}, \qquad \sigma_c = \sqrt{\frac{1}{NT}\sum_{i,t}(x_{i,t,c} - \mu_c)^2}, \qquad z_{i,t,c} = \frac{x_{i,t,c} - \mu_c}{\sigma_c}.$$

Les mêmes $(\mu_c, \sigma_c)$ sont appliqués à la validation et au test. La transformation est affine, croissante et inversible ($x = \sigma_c z + \mu_c$) : aucune information n'est perdue, l'ordre des valeurs est conservé, et toute mesure de séparabilité invariante par transformation croissante (comme l'AUC) est inchangée.

**Pondération.** Chaque fenêtre a le même poids, comme lors de l'apprentissage ; les mesures partagées par deux fenêtres consécutives sont comptées deux fois. L'effet de ce choix est mesuré par comparaison avec une estimation sur les mesures uniques.

**Calcul et stockage.** Calcul en float64, stockage en float32 (24 bits de mantisse, précision relative ≈ $6 \cdot 10^{-8}$) ; labels $y = $ identifiant officiel $- 1 \in \{0, \dots, 5\}$, en int64 (type attendu par une fonction de perte d'entropie croisée).

**Reproductibilité.** Empreinte SHA-256 du type, de la forme et du contenu de chaque tableau ; empreinte des 24 fichiers bruts avant et après le traitement.

## 3. Justification des choix

| Option | Décision | Justification |
|---|---|---|
| Aucune normalisation | rejetée | Niveaux hétérogènes (0,81 *g* pour $a_x$ contre ≈ 0 rad/s pour le gyroscope) : dans une vue mixte de la VGS, l'effet du regroupement serait confondu avec un effet d'échelle (protocole, section 4). |
| **Standardisation par variable** | **retenue** | Variables comparables, de moyenne nulle et de variance unitaire ; statistiques stables entre participants (variation ≤ 4,7 %, Phase 2.1). |
| Normalisation robuste (médiane, IQR) | rejetée | Rapport écart-type / IQR de 2,7 à 3,6 pour le gyroscope contre ≈ 1 pour l'accéléromètre : échelle relative du gyroscope multipliée par ≈ 3 (Phase 2.1). |
| Centrage de chaque fenêtre | rejeté | Annulerait le niveau moyen de `total_acc`, qui porte l'orientation de la gravité et donc la posture (Phases 1.2d et 2.1). |
| Normalisation par participant | rejetée | Nécessiterait les données du participant de test au moment de la prédiction (adaptation transductive). |
| Écrêtage des valeurs extrêmes du gyroscope | non appliqué | Valeurs rares (< 0,7 % au-delà de 4 écarts-types) et physiquement plausibles (Phase 2.1). |
| Disposition `(N, 128, C)` | retenue | Disposition de chargement de la Phase 1, directement utilisable par un LSTM ; permutation vers `(N, C, 128)` au chargement pour les CNN 1D. |

## 4. Résultats avant et après prétraitement

**Paramètres** (`configs/standardization.json`) :

| Vue | $\mu$ | $\sigma$ |
|---|---|---|
| `total_acc` (*g*) | 0,8073 / 0,0371 / 0,0922 | 0,4209 / 0,3972 / 0,3366 |
| `body_gyro` (rad/s) | −0,0022 / −0,0003 / 0,0002 | 0,4112 / 0,3765 / 0,2388 |
| `body_acc` (*g*) | −0,0006 / −0,0003 / −0,0004 | 0,2017 / 0,1202 / 0,1024 |

- **Sensibilité à la pondération :** sur les mesures uniques, les écarts-types diffèrent de −0,5 % à +2,2 % et les moyennes d'au plus 0,0043 *g* (0,011 $\sigma$) : effet négligeable.
- **Entraînement après standardisation :** moyennes de l'ordre de $10^{-11}$ et écarts-types égaux à 1 pour les neuf canaux.
- **Précision float32 :** écart maximal entre valeurs brutes et transformation inverse des valeurs stockées : $5{,}7 \cdot 10^{-8}$ *g* (accéléromètre), $1{,}9 \cdot 10^{-7}$ rad/s (gyroscope).
- **Validation, contrôle a posteriori** (paramètres déjà figés) : moyennes standardisées de −0,09 à +0,03 et écarts-types de 0,93 à 1,27 pour les six variables des modèles ($a_z$ : 1,24 ; $g_z$ : 1,27). Aucune statistique n'est calculée sur le test.

## 5. Figures

![Avant et après standardisation](../results/figures/phase3/standardization_before_after.png)

Avant standardisation, les variables combinent des niveaux et des dispersions hétérogènes ; après, toutes sont centrées et de variance unitaire. La boîte du gyroscope reste étroite : une grande partie de ses mesures (activités statiques) est concentrée autour de 0, et ses valeurs extrêmes portent l'essentiel de la variance.

![Niveaux d'orientation après standardisation](../results/figures/phase3/posture_levels_after_standardization.png)

Les niveaux moyens des fenêtres restent distincts selon la posture : LAYING (médianes −1,74 / 1,87 / 1,52 pour $a_x, a_y, a_z$) est nettement séparé ; SITTING se distingue de STANDING sur $a_y$ (0,21 contre −0,51) et $a_z$ (0,35 contre −0,23), avec un recouvrement. La relation affine avec les niveaux bruts est vérifiée à $2{,}0 \cdot 10^{-8}$ près.

## 6. Structure et dimensions finales

Fichier `data/processed/uci_har_standardized.npz` (non versionné, 47,6 Mo), 15 tableaux :

| Ensemble | `acc`, `gyro`, `body_acc` | `labels` | `subjects` | Participants |
|---|---|---|---|---|
| train | (5 555, 128, 3) float32 | (5 555,) int64, 0–5 | (5 555,) int64 | 16 |
| validation | (1 797, 128, 3) float32 | (1 797,) | (1 797,) | 5 |
| test | (2 947, 128, 3) float32 | (2 947,) | (2 947,) | 9 |

Effectifs par classe (entraînement / validation / test) : WALKING 936 / 290 / 496 ; WALKING_UPSTAIRS 815 / 258 / 471 ; WALKING_DOWNSTAIRS 756 / 230 / 420 ; SITTING 966 / 320 / 491 ; STANDING 1 017 / 357 / 532 ; LAYING 1 065 / 342 / 537.

**Entrées des expériences** (sélections de canaux, sans recalcul) : mono-vue E01–E04 `(N, 128, 3)` ; fusion précoce E05–E06 `(N, 128, 6)` (`six_variables`, ordre $a_x, a_y, a_z, g_x, g_y, g_z$) ; fusions intermédiaire et tardive E07–E10 et VGS P01–P10 : deux vues `(N, 128, 3)` (`partition_views`) ; disposition `(N, 6, 128)` pour `Conv1d`, à appliquer au chargement.

## 7. Vérifications d'absence de fuite

| Contrôle | Résultat |
|---|---|
| Participants disjoints entre entraînement, validation et test ; validation conforme à la Phase 2.0 | vérifié |
| Aucune moitié de fenêtre (64 mesures, 6 variables) commune à deux ensembles | vérifié |
| Paramètres identiques à un recalcul sur les seuls participants d'entraînement | vérifié |
| Paramètres invariants à une modification massive des données de validation et de test (×100 + 7) | vérifié (test unitaire) |
| Empreinte des 24 fichiers bruts identique avant et après le traitement | vérifié |
| Alignement des vues, labels et participants ; six classes présentes dans chaque ensemble | vérifié |
| Aucune statistique calculée sur le test | respecté |

## 8. Limites

- Paramètres estimés sur 16 participants ; la standardisation globale ne corrige pas les différences d'orientation entre participants, qui restent une source de décalage de domaine (variance de $a_z$ et $g_z$ supérieure d'environ 25 % en validation).
- Le contrôle sur la validation est descriptif ; il n'a servi à aucun ajustement.
- La reproductibilité des empreintes a été vérifiée localement ; elle reste à confirmer sur Colab (Phase 4).

## 9. Décisions transmises à la Phase 4

- Charger les données par `multiview_har.preprocessing.load_processed`, ou les régénérer par `python -m multiview_har.preprocessing`, puis vérifier les empreintes de `results/tables/phase3/processed_arrays.csv`.
- Permuter les axes `(N, 128, C)` → `(N, C, 128)` pour les CNN 1D ; conserver `(N, 128, C)` pour les LSTM (`batch_first=True`).
- Construire les entrées par `six_variables` et `partition_views` ; utiliser les labels 0 à 5 et `CLASS_NAMES` pour les rapports par classe.
- Conserver les identifiants des participants pour les analyses par participant (protocole, sections 8 et 9).
- Ne jamais réestimer les paramètres de standardisation en dehors des 16 participants d'entraînement.

## 10. Reproductibilité

- **Commande :** `python -m multiview_har.preprocessing` (environ 3 s en local).
- **Tests :** `tests/test_preprocessing.py` (13 tests).
- **Notebook :** `notebooks/07_preprocessing.ipynb`.
- **Tables :** `results/tables/phase3/` (paramètres, empreintes, comparaison avant / après, niveaux d'orientation, structure des ensembles).
- **Figures :** `results/figures/phase3/`.
