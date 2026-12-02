# Rapport des Phases 6 à 10 — campagne d'entraînement et résultats de validation

> **Statut :** campagne exécutée et vérifiée (196 entraînements, 6 fusions tardives) ; **résultats de validation uniquement**. Les hypothèses H1 à H6 sont testées sur le test en Phase 11, selon le plan figé avant tout accès au test (protocole, section 9.1) ; H7 est analysée ici, sur la validation, comme le prévoit le protocole (section 5.5).

## 1. Exécution

- **Matériel et code :** Google Colab, Tesla T4 (15 360 Mio), Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0 ; tous les runs au commit `b58a628` (code d'entraînement identique à celui préparé pour la campagne) ; suite de tests sur GPU avant la campagne : 124 réussis.
- **Volume :** 28 expériences entraînées × (4 runs de recherche + 3 runs principaux) = 196 entraînements, et 2 fusions tardives × 3 graines ; durée cumulée d'entraînement 66,9 min sur GPU (5 à 44 s par run).
- **Export :** la dernière cellule du notebook 11 s'est arrêtée (`NameError`, objet `campaign` absent après une reprise de session) ; l'export a été fait avec le notebook 12 (1 198 fichiers légers, 202 runs terminés, 4,4 Mo). La cellule a été corrigée pour ne plus dépendre d'une cellule précédente.

## 2. Vérification de l'archive (`src/multiview_har/campaign_analysis.py`)

Les 10 contrôles sont réussis (`results/tables/phase6_10/verification.csv`) :

| Contrôle | Résultat |
|---|---|
| Exhaustivité | 196 entraînements et 6 fusions tardives terminés (`summary.json` présent) |
| Configurations | réglages fixes, grille, graines (recherche : 100 ; principaux : 0, 1, 2) et étape conformes pour les 196 runs |
| Environnement | Tesla T4 pour tous les runs, aucune modification non commitée |
| Code | un seul commit (`b58a628`) |
| Paramètres entraînables | conformes au registre pour chaque type de modèle |
| Arrêt précoce | meilleure epoch = premier maximum ; patience de 10 respectée ; score du modèle restauré égal à celui de la meilleure epoch (écart ≤ 1,1·10⁻¹⁶) |
| Fichiers de métriques | `summary.json` = `validation_metrics.json` |
| Prédictions de validation | alignées sur la validation locale (labels, participants) ; macro-F1 recalculé à l'identique |
| Sélection | configuration retenue = meilleur score de recherche (première de la grille en cas d'égalité) |
| Fusion tardive | poids, score pondéré et moyenne simple recalculés à l'identique |

Arrêt précoce : les 84 runs principaux se sont arrêtés avant 60 epochs ; 3 runs de recherche sur 112 ont atteint 60 epochs (E04 × 2, E06 × 1), configurations non retenues.

## 3. Résultats de validation (5 participants, moyenne ± écart-type sur 3 graines)

| Expérience | Modèle | Paramètres | Configuration retenue | Macro-F1 de validation |
|---|---|---|---|---|
| B01 | régression logistique, 82 caractéristiques | 498 | C = 0,1 | 0,9069 |
| E01 | CNN, accéléromètre | 59 654 | lr 10⁻³, wd 10⁻⁴ | 0,9222 ± 0,0014 |
| E02 | CNN, gyroscope | 59 654 | lr 3·10⁻⁴, wd 10⁻⁴ | 0,8233 ± 0,0146 |
| E03 | LSTM, accéléromètre | 51 334 | lr 10⁻³, wd 10⁻⁴ | 0,8568 ± 0,0374 |
| E04 | LSTM, gyroscope | 51 334 | lr 10⁻³, wd 10⁻⁴ | 0,5663 ± 0,0299 |
| E05 | CNN, fusion précoce | 60 998 | lr 10⁻³, wd 10⁻⁴ | 0,9132 ± 0,0133 |
| E06 | LSTM, fusion précoce | 52 102 | lr 10⁻³, wd 10⁻² | 0,9026 ± 0,0094 |
| E07 | CNN, fusion intermédiaire | 119 302 | lr 10⁻³, wd 10⁻⁴ | 0,9301 ± 0,0046 |
| E08 | LSTM, fusion intermédiaire | 102 662 | lr 10⁻³, wd 10⁻⁴ | 0,9058 ± 0,0026 |
| E09 | CNN, fusion tardive (E01 + E02) | 119 308 | w = 0,6 ; 0,5 ; 0,6 | 0,9298 ± 0,0019 |
| E10 | LSTM, fusion tardive (E03 + E04) | 102 668 | w = 0,5 (3 graines) | 0,8989 ± 0,0098 |

Tableaux complets : `results/tables/phase6_10/` (`summary.csv`, `runs.csv`, `validation_macro_f1_by_seed.csv`, `validation_macro_f1_per_subject.csv`, `validation_f1_per_class.csv`, `architecture_comparison.csv`, `fusion_comparison.csv`, `vgs_partitions.csv`, `vgs_statistics.csv`). Figures : `results/figures/phase6_10/`.

![Macro-F1 de validation de E01 à E10](../results/figures/phase6_10/validation_macro_f1_experiments.png)

**Observations (validation, sans test statistique) :**
- **Capteurs (H1) :** l'accéléromètre dépasse nettement le gyroscope pour les deux architectures (CNN : 0,922 contre 0,823 ; LSTM : 0,857 contre 0,566). L'écart vient des postures statiques : F1 de SITTING 0,72 (E02) et 0,04 (E04), de LAYING 0,70 et 0,28, alors que les activités de marche restent entre 0,82 et 0,99. Constat cohérent avec la Phase 2 : sans gravité, le gyroscope ne renseigne pas l'orientation.
- **Fusion (H2) :** pour le CNN, la meilleure fusion (E07, 0,930) dépasse le meilleur mono-vue (E01, 0,922) de 0,008, avec deux fois plus de paramètres ; pour le LSTM, les trois fusions (0,899 à 0,906) dépassent E03 (0,857) d'au moins 0,04, l'écart-type de E03 entre graines étant élevé (0,037).
- **Architectures (H3) :** le CNN obtient un macro-F1 moyen supérieur au LSTM pour les 6 paires comparées (écarts de 0,011 à 0,257) et pour la moyenne des 10 partitions de la VGS (0,928 contre 0,890) ; les écarts-types entre graines du LSTM sont en général plus élevés.
- **Stratégies (H4) :** CNN : intermédiaire (0,930) ≈ tardive (0,930) > précoce (0,913) ; LSTM : intermédiaire (0,906) > précoce (0,903) > tardive (0,899). Les écarts entre fusions intermédiaire et tardive sont de l'ordre de l'écart-type entre graines.
- **Référence B01 (0,907) :** dépassée par tous les modèles CNN sauf E02 ; les modèles LSTM sont en dessous de B01, à l'exception de trois partitions de la VGS (P01, P02, P08 : 0,908 à 0,913).
- **Variabilité entre participants :** le participant 14 est le plus difficile pour toutes les expériences (macro-F1 moyen 0,70 sur les 30 expériences, contre 0,88 à 0,98 pour les autres).

![F1 par activité, validation](../results/figures/phase6_10/validation_f1_per_activity.png)

## 4. Étude du regroupement des variables (VGS)

| Partition | Type | $S(P)$ | VGS-CNN | rang | VGS-LSTM | rang |
|---|---|---|---|---|---|---|
| P01 | naturelle | 2,220 | 0,9319 ± 0,0027 | 3 | 0,9124 ± 0,0078 | 2 |
| P02 | mixte, axes alignés | 0,746 | 0,9203 ± 0,0026 | 10 | 0,9128 ± 0,0048 | 1 |
| P03 | mixte | 0,790 | 0,9264 ± 0,0021 | 7 | 0,8830 ± 0,0213 | 7 |
| P04 | mixte | 0,978 | 0,9364 ± 0,0182 | 1 | 0,8775 ± 0,0097 | 8 |
| P05 | mixte | 0,705 | 0,9255 ± 0,0036 | 8 | 0,8968 ± 0,0258 | 5 |
| P06 | mixte, axes alignés | 0,837 | 0,9339 ± 0,0031 | 2 | 0,8884 ± 0,0233 | 6 |
| P07 | mixte | 0,907 | 0,9237 ± 0,0042 | 9 | 0,8525 ± 0,0118 | 10 |
| P08 | mixte | 0,863 | 0,9279 ± 0,0014 | 6 | 0,9079 ± 0,0177 | 3 |
| P09 | mixte | 0,930 | 0,9294 ± 0,0084 | 4 | 0,9028 ± 0,0380 | 4 |
| P10 | mixte, axes alignés | 1,104 | 0,9291 ± 0,0144 | 5 | 0,8619 ± 0,0135 | 9 |

![Partitions et cohésion](../results/figures/phase6_10/vgs_partitions_validation.png)

- **H6, sur la validation (descriptif ; test confirmatoire sur le test en Phase 11) :** VGS-CNN : les moyennes des partitions s'étendent de 0,920 à 0,936, avec un écart-type des 10 moyennes (0,005) inférieur à l'écart-type moyen entre graines (0,006) ; Friedman (blocs = graines) : p = 0,23 par permutation, W de Kendall = 0,43. VGS-LSTM : de 0,853 à 0,913, écart-type des moyennes 0,021 contre 0,017 entre graines ; p = 0,048 par permutation (0,085 par l'approximation du khi-deux), W = 0,56. P01 est 3ᵉ (CNN) et 2ᵉ (LSTM) sur 10.
- **H7, analyse préenregistrée sur la validation :** corrélation de Spearman entre $S(P)$ et le macro-F1 moyen : ρ = 0,61, p exacte = 0,067 (VGS-CNN) ; ρ = −0,21, p = 0,56 (VGS-LSTM). Aucune association n'est significative au seuil de 5 % et les signes diffèrent entre architectures. Sur les 9 partitions mixtes (exploratoire) : ρ = 0,60 (p = 0,097) et −0,53 (p = 0,15). H7 n'est donc pas confirmée : la cohésion statistique ne permet pas, ici, d'identifier les regroupements les plus performants.
- **Exploratoire :** les partitions à axes alignés (P02, P06, P10) ne se distinguent pas des autres partitions mixtes (différence des moyennes −0,0004 pour le CNN, p = 0,93 ; +0,0009 pour le LSTM, p = 0,96 ; permutation exacte sur 84 répartitions).
- **Encodeur partagé :** VGS-CNN-P01 (0,932) et E07 (0,930), VGS-LSTM-P01 (0,912) et E08 (0,906) ont des scores proches, pour une capacité plus grande de la VGS (143 686 et 85 382 paramètres contre 119 302 et 102 662).

## 5. Coûts relevés pendant la campagne (GPU T4, indicatifs)

Durée d'une epoch (entraînement + validation) : 0,50 à 0,56 s (mono-vue et fusion précoce), 0,75 à 0,80 s (fusion intermédiaire), 0,82 à 0,90 s (VGS-CNN), 0,70 à 0,75 s (VGS-LSTM) ; durée moyenne d'un run principal : 10,5 s (E05) à 31,4 s (VGS-LSTM-P05). Inférence pendant la campagne : 0,012 à 0,027 ms par fenêtre (batch de 256), mesurée dans des sessions différentes : la comparaison des coûts (RQ5) repose sur la mesure de la Phase 11, dans une même session.

## 6. Décisions figées pour la Phase 11

Fichier : `results/tables/phase11/frozen_selection.json` (SHA-256 du fichier versionné `5bbb2fd6…6de1`), produit à partir de la validation seule : configuration et checkpoints des 84 runs principaux (meilleure epoch, empreinte des prédictions de validation), poids des fusions tardives, meilleur mono-vue (E01, E03), meilleure fusion (E07, E08), $P_{val}$ (P04 pour VGS-CNN, P02 pour VGS-LSTM), meilleur réseau (VGS-CNN-P04), B01. Plan d'analyse : protocole, section 9.1.

## 7. Limites

- Cinq participants de validation : les écarts de quelques millièmes entre modèles sont inférieurs à la variabilité entre graines et ne sont pas interprétables sans le test apparié de la Phase 11.
- La validation a servi à l'arrêt précoce, à la sélection des hyperparamètres, des poids de fusion et de $P_{val}$ : les scores de validation sont optimistes, en particulier pour les modèles retenus parmi plusieurs (meilleure partition).
- Les différences de capacité entre stratégies (fusion intermédiaire et tardive : deux encodeurs) limitent l'interprétation de H2 et H4 ; elles sont documentées.
- Le LSTM présente une variabilité entre graines plus forte ; trois graines donnent une estimation imprécise de cette variabilité.
