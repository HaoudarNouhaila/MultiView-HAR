# Rapport de la Phase 5 — Baseline B01

> **Statut :** expériences exécutées (CPU local) ; résultats de **validation** uniquement. Le test sera évalué une seule fois, en Phase 11.

## 1. Spécification (fixée avant tout entraînement)

Protocole, section 6 : 82 caractéristiques par fenêtre en unités physiques (12 statistiques par variable, 6 corrélations entre axes d'un même capteur, moyenne et écart-type des normes de l'accélération et de la vitesse angulaire) ; régression logistique multinomiale L2 ($C \in \{0{,}01 ; 0{,}1 ; 1 ; 10 ; 100\}$, caractéristiques standardisées sur l'entraînement) et Random Forest de 500 arbres (`max_features` ∈ {√p ; 0,3} × `min_samples_leaf` ∈ {1 ; 5 ; 20}, graines 0, 1, 2) ; sélection sur le macro-F1 de validation ; aucun réentraînement sur entraînement + validation. Code : `src/multiview_har/features.py`, `src/multiview_har/baselines.py` ; résultats : `notebooks/10_baselines.ipynb`, `results/tables/phase5/`, `results/figures/phase5/`.

**Méthodes.** Régression logistique : $P(y = k \mid x) = \mathrm{softmax}(Wx + b)_k$, avec minimisation de l'entropie croisée et d'une pénalité $\lVert W \rVert^2 / (2C)$. Random Forest : moyenne des probabilités de 500 arbres entraînés sur des échantillons bootstrap, avec tirage aléatoire des caractéristiques candidates à chaque nœud (critère de Gini). Importance par permutation groupée : baisse du macro-F1 de validation quand toutes les caractéristiques d'un capteur sont permutées ensemble (10 répétitions).

## 2. Résultats (validation, 5 participants)

| Famille | Meilleure configuration | Macro-F1 de validation |
|---|---|---|
| **Régression logistique (B01)** | $C = 0{,}1$ | **0,9069** |
| Random Forest | √p, `min_samples_leaf` = 20 | 0,8434 ± 0,0019 (3 graines) |

- Régression logistique : 0,8821 à 0,9069 selon $C$. Random Forest : 0,8223 à 0,8434 selon la configuration, avec une variabilité entre graines ≤ 0,004.
- **B01 :** accuracy 0,9137 ; macro-précision 0,9215 ; macro-rappel 0,9059. F1 par classe : WALKING 0,83 ; WALKING_UPSTAIRS 0,85 ; WALKING_DOWNSTAIRS 0,88 ; SITTING 0,94 ; STANDING 0,95 ; LAYING 1,00.
- **Confusions :** WALKING → UPSTAIRS (23 %), DOWNSTAIRS → WALKING (10 %) et → UPSTAIRS (11 %), SITTING → STANDING (8 %).
- **Par participant :** 0,92 (8) ; 0,70 (14) ; 0,96 (21) ; 0,91 (25) ; 0,99 (27).
- **Coût (CPU local, Intel Core i5-1135G7, 4 cœurs / 8 threads) :** ajustement 0,21 s ; prédiction 0,0011 ms par fenêtre ; 498 paramètres.

![Matrice de confusion](../results/figures/phase5/b01_confusion_validation.png)

## 3. Analyses exploratoires par capteur

| Caractéristiques | Configuration retenue | Macro-F1 de validation |
|---|---|---|
| accéléromètre + gyroscope (B01) | régression logistique, $C = 0{,}1$ | 0,9069 |
| accéléromètre seul (41) | régression logistique, $C = 0{,}1$ | 0,8690 |
| gyroscope seul (41) | régression logistique, $C = 100$ | 0,8077 |

Importance par permutation : baisse de 0,63 (accéléromètre) contre 0,24 (gyroscope). Par classe, le gyroscope seul distingue mal les postures (LAYING 0,78), l'accéléromètre seul est moins bon que la combinaison pour SITTING (0,84 contre 0,94) et STANDING (0,88 contre 0,95).

![F1 par classe selon les capteurs](../results/figures/phase5/b01_sensor_variants_f1_per_class.png)

## 4. Interprétation

- **Observation.** Le modèle linéaire régularisé dépasse la Random Forest de 0,06 en validation ; une explication plausible est un meilleur transfert à des participants nouveaux (hypothèse).
- **Observation.** La difficulté principale de B01 porte sur les trois types de marche ; SITTING / STANDING, que la Phase 2 désignait comme paire la plus difficile, est ici bien séparé (0,94 et 0,95) : cette hypothèse de la Phase 2 n'est pas confirmée pour B01.
- **Hypothèses précisées (cohérentes avec H1 et H2, à tester par E01 à E10) :** l'accéléromètre est le capteur le plus informatif ; la combinaison améliore surtout les postures assise et debout.

## 5. Limites

Une seule séparation de validation (5 participants) ; aucune différence n'est qualifiée de significative ; régression logistique déterministe (pas de variabilité entre graines) ; caractéristiques fixées a priori ; durées propres au CPU local, non comparables à des durées sur GPU (comparaison sur un même matériel en Phase 11).

## 6. Suite

B01 sert de référence de validation pour les Phases 6 à 10. Pour l'évaluation finale (Phase 11), la configuration retenue sera réajustée sur l'entraînement (ajustement déterministe, vérifiable par l'égalité des prédictions de validation), puis évaluée une seule fois sur le test, et son temps d'inférence sera mesuré sur le même matériel que les autres modèles.
