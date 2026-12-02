# Rapport des Phases 11 et 12 — évaluation finale sur le test et analyse scientifique

> **Statut :** test officiel (9 participants) évalué **une seule fois**, le 2026-12-03, selon le plan figé avant tout accès au test (protocole, section 9.1, adaptation matérielle et écart au protocole compris). Les conclusions « confirmées » sont celles des tests préenregistrés, après correction de Holm (α = 0,05) ; tout le reste est descriptif.

## 1. Déroulement de l'évaluation

- **Entrées :** checkpoints des 84 runs principaux téléchargés depuis Google Drive (archive intègre, 196 checkpoints présents) ; décisions figées `results/tables/phase11/frozen_selection.json` (SHA-256 `5bbb2fd6…6de1`, identique à la version publiée avant le test) ; aucun réentraînement.
- **Matériel :** CPU local (Intel Core i5-1135G7, 4 threads), PyTorch 2.14.1 CPU, commit `ea2942b` (`results/tables/phase11/evaluation_environment.json`).
- **Premier lancement arrêté avant le test :** l'écart des probabilités de validation dépassait le seuil préenregistré de 10⁻⁴ pour 10 runs à base de LSTM (jusqu'à 3,0·10⁻³), alors que les classes prédites étaient toutes reproduites. Le seuil, inadapté aux réseaux récurrents, a été retiré par un amendement publié avant le second lancement (journal, 2026-12-03).
- **Contrôles du lancement retenu, tous réussis (90/90)** (`checkpoint_checks.csv`) :
  - 84 runs et 6 fusions tardives : aucune fenêtre de validation ne change de classe entre CPU et GPU ;
  - macro-F1 de validation identique à celui de la campagne pour chaque run ;
  - écart maximal des probabilités : 8,3·10⁻⁷ pour les CNN, 3,0·10⁻³ pour les LSTM ;
  - B01 réajusté : macro-F1 de validation 0,9069, identique à la Phase 5.
- **Coûts :** inférence de tous les modèles sur ce même CPU, dans la même session. **La mesure de l'inférence sur GPU est reportée** : le quota d'utilisation gratuite de Colab est atteint (`notebooks/14_gpu_inference_costs_colab.ipynb`, facultatif).

## 2. Résultats sur le test

Macro-F1 de test, moyenne ± écart-type sur les 3 graines (2 947 fenêtres), à côté du score de validation (`results/tables/phase11/test_summary.csv`) :

| Expérience | Modèle | Test | Validation |
|---|---|---|---|
| B01 | régression logistique, 82 caractéristiques | 0,9267 | 0,9069 |
| E01 | CNN, accéléromètre | 0,9190 ± 0,0084 | 0,9222 |
| E02 | CNN, gyroscope | 0,8011 ± 0,0034 | 0,8233 |
| E03 | LSTM, accéléromètre | 0,8614 ± 0,0378 | 0,8568 |
| E04 | LSTM, gyroscope | 0,5671 ± 0,0195 | 0,5663 |
| E05 | CNN, fusion précoce | 0,9133 ± 0,0162 | 0,9132 |
| E06 | LSTM, fusion précoce | 0,9084 ± 0,0067 | 0,9026 |
| E07 | CNN, fusion intermédiaire | 0,9271 ± 0,0133 | 0,9301 |
| E08 | LSTM, fusion intermédiaire | 0,8854 ± 0,0143 | 0,9058 |
| E09 | CNN, fusion tardive | 0,9393 ± 0,0052 | 0,9298 |
| E10 | LSTM, fusion tardive | 0,8873 ± 0,0115 | 0,8989 |
| VGS-CNN-P01 | partition naturelle | 0,9435 ± 0,0066 | 0,9319 |
| **VGS-CNN-P04** | $P_{val}$ du CNN, meilleur réseau en validation | **0,9544 ± 0,0090** | 0,9364 |
| VGS-LSTM-P01 | partition naturelle | 0,8837 ± 0,0141 | 0,9124 |
| VGS-LSTM-P02 | $P_{val}$ du LSTM | 0,8937 ± 0,0152 | 0,9128 |

VGS-CNN : 0,9195 (P10) à 0,9544 (P04) ; VGS-LSTM : 0,8575 (P04) à 0,8955 (P08). Fusion tardive avec la moyenne simple (descriptif) : 0,9456 (E09) et 0,8873 (E10).

![Macro-F1 de test](../results/figures/phase11_12/test_macro_f1_experiments.png)

## 3. Tests préenregistrés

Comparaisons appariées par participant de test : macro-F1 de chaque participant moyenné sur les 3 graines ; test de Wilcoxon exact bilatéral ; correction de Holm dans chaque famille (`results/tables/phase12/comparisons.csv`). « Différence » = moyenne sur les 9 participants (A − B), avec son intervalle bootstrap à 95 %.

| Famille | A vs B | Différence [IC 95 %] | A meilleur | p | p Holm | Conclusion |
|---|---|---|---|---|---|---|
| H1 | E01 vs E02 | +0,112 [0,070 ; 0,152] | 8/9 | 0,0078 | 0,0078 | **significatif** |
| H1 | E03 vs E04 | +0,278 [0,228 ; 0,327] | 9/9 | 0,0039 | 0,0078 | **significatif** |
| H2 | E07 vs E01 | +0,013 [−0,005 ; 0,035] | 5/9 | 0,359 | 0,359 | non significatif |
| H2 | E08 vs E03 | +0,028 [0,003 ; 0,051] | 7/9 | 0,055 | 0,109 | non significatif |
| H3 | E01 vs E03 | +0,065 [0,034 ; 0,089] | 8/9 | 0,012 | 0,047 | **significatif** |
| H3 | E02 vs E04 | +0,231 [0,207 ; 0,255] | 9/9 | 0,0039 | 0,023 | **significatif** |
| H3 | E05 vs E06 | +0,007 [−0,004 ; 0,017] | 6/9 | 0,301 | 0,301 | non significatif |
| H3 | E07 vs E08 | +0,049 [0,020 ; 0,083] | 8/9 | 0,020 | 0,059 | non significatif |
| H3 | E09 vs E10 | +0,059 [0,019 ; 0,105] | 7/9 | 0,020 | 0,059 | non significatif |
| H3 | VGS-CNN-P01 vs VGS-LSTM-P01 | +0,070 [0,027 ; 0,120] | 8/9 | 0,0078 | 0,039 | **significatif** |
| H4 | E07 vs E05 | +0,018 [0,001 ; 0,038] | 7/9 | 0,098 | 0,293 | non significatif |
| H4 | E07 vs E09 | −0,012 [−0,025 ; 0,000] | 1/9 | 0,098 | 0,293 | non significatif |
| H4 | E08 vs E06 | −0,024 [−0,043 ; −0,010] | 1/9 | 0,012 | 0,047 | **significatif (E06 meilleur)** |
| H4 | E08 vs E10 | −0,002 [−0,035 ; 0,030] | 5/9 | 0,910 | 0,910 | non significatif |
| H6 secondaire | VGS-CNN-P04 vs P01 | +0,008 [−0,011 ; 0,035] | 5/9 | 0,910 | 1,000 | non significatif |
| H6 secondaire | VGS-LSTM-P02 vs P01 | +0,010 [−0,034 ; 0,056] | 4/9 | 0,820 | 1,000 | non significatif |
| Secondaire | VGS-CNN-P04 vs B01 | +0,025 [−0,003 ; 0,056] | 7/9 | 0,301 | — | non significatif |

**H6 (principal), test de Friedman sur le test (blocs = 3 graines, 10 partitions, 100 000 permutations) :**
- VGS-CNN : Q = 19,65, p = 0,0023 (p Holm = 0,0046), W de Kendall = 0,73 → **significatif** ;
- VGS-LSTM : Q = 10,64, p = 0,31 (p Holm = 0,31), W = 0,39 → non significatif.

**H7 (préenregistrée sur la validation, Phase 10) :** ρ de Spearman entre $S(P)$ et le macro-F1 moyen = 0,61 (p = 0,067) pour VGS-CNN, −0,21 (p = 0,56) pour VGS-LSTM. Sur le test (secondaire) : 0,08 (p = 0,84) et −0,41 (p = 0,25).

## 4. Questions de recherche et hypothèses

| | Question | Réponse |
|---|---|---|
| RQ1 / H1 | Capteur le plus discriminant | **Accéléromètre, confirmé** pour les deux architectures (écart de +0,11 pour le CNN et de +0,28 pour le LSTM ; 8/9 et 9/9 participants). Sans la gravité, le gyroscope ne renseigne pas l'orientation : F1 de test de SITTING 0,06 et de LAYING 0,24 pour E04, contre 0,79 à 0,99 avec l'accéléromètre. |
| RQ2 / H2 | Apport de la fusion | **Non confirmé.** La meilleure fusion choisie sur la validation ne dépasse pas significativement le meilleur mono-vue (CNN +0,013, p Holm = 0,36 ; LSTM +0,028, p Holm = 0,11). Descriptivement, les meilleurs scores de test sont multi-vue (VGS-CNN-P04 0,954, VGS-CNN-P01 0,944, E09 0,939, contre 0,919 pour E01), avec deux fois plus de paramètres ou de modèles. |
| RQ3 / H3 | CNN ou LSTM | **Différence confirmée pour 3 paires sur 6, toutes en faveur du CNN** (mono-vue accéléromètre, mono-vue gyroscope, VGS-P01). Le CNN a la moyenne la plus élevée dans les 6 paires. Ses scores varient aussi moins entre participants (écart-type 0,06 à 0,11, contre 0,08 à 0,15 pour le LSTM). |
| RQ4 / H4 | Stratégie de fusion | **Non confirmée.** Pour le CNN, aucune stratégie ne se distingue significativement ; la fusion tardive a la moyenne la plus élevée (0,939). Pour le LSTM, la fusion précoce dépasse significativement la fusion intermédiaire (−0,024 pour E08, 8/9 participants) : H4 est contredite pour cette architecture. |
| RQ5 / H5 | Compromis performance / coût | Voir section 5 (descriptif). |
| RQ6 / H6 | Influence de la répartition des variables | **Confirmée pour VGS-CNN** : les écarts entre partitions (0,920 à 0,954) dépassent la variabilité entre graines (Friedman, p Holm = 0,005). **Non confirmée pour VGS-LSTM** (p = 0,31). $P_{val}$ ne dépasse pas significativement P01. P01 est 3ᵉ sur 10 pour le CNN mais 7ᵉ pour le LSTM : l'énoncé secondaire (P01 parmi les meilleures partitions) est contredit pour le LSTM. |
| RQ7 / H7 | Regroupement guidé par la statistique | **Non confirmée.** La cohésion statistique $S(P)$ n'est associée aux performances ni sur la validation (analyse préenregistrée) ni sur le test, et le signe de la corrélation change selon l'architecture. Le regroupement le plus cohésif (P01 = $P_{stat}$) n'est pas le plus performant. |

**Analyses exploratoires (sans correction, présentées comme telles) :**
- Partitions à axes alignés contre autres partitions mixtes : pas de différence (CNN −0,008, p = 0,35 ; LSTM +0,011, p = 0,31).
- Friedman avec les 9 participants comme blocs : p = 0,046 (CNN) et 0,019 (LSTM), W = 0,21 et 0,23.

![Partitions, validation et test](../results/figures/phase11_12/vgs_validation_vs_test.png)

## 5. Coûts (RQ5, H5, descriptif)

Inférence par fenêtre sur le même CPU (4 threads, batch de 256 ; B01 calcul des caractéristiques compris) ; entraînement : durées de la campagne sur le même GPU T4 (`results/tables/phase11/costs.csv`).

| Modèle | Paramètres | Epoch GPU (s) | Inférence CPU (ms / fenêtre) | Test |
|---|---|---|---|---|
| B01 | 498 | — (CPU, 0,21 s d'ajustement) | 0,135 | 0,927 |
| E01 / E03 (mono, acc) | 59 654 / 51 334 | 0,53 / 0,51 | 0,115 / 0,136 | 0,919 / 0,861 |
| E05 / E06 (précoce) | 60 998 / 52 102 | 0,56 / 0,50 | 0,114 / 0,131 | 0,913 / 0,908 |
| E07 / E08 (intermédiaire) | 119 302 / 102 662 | 0,80 / 0,75 | 0,212 / 0,270 | 0,927 / 0,885 |
| E09 / E10 (tardive) | 119 308 / 102 668 | — | 0,228 / 0,278 | 0,939 / 0,887 |
| VGS-CNN / VGS-LSTM | 143 686 / 85 382 | 0,82–0,90 / 0,70–0,75 | 0,216–0,238 / 0,222–0,251 | 0,920–0,954 / 0,858–0,896 |

- **H5 (a) :** sur le CPU, le LSTM est plus lent à l'inférence que le CNN pour chaque stratégie, malgré moins de paramètres (par exemple 0,270 contre 0,212 ms en fusion intermédiaire). Sur le GPU, en revanche, une epoch d'entraînement du LSTM n'est pas plus longue (0,51 contre 0,53 s en mono-vue). H5 (a) est vérifiée pour l'inférence sur CPU, pas pour l'entraînement sur GPU.
- **H5 (b) :** les modèles multi-vue les plus performants coûtent environ deux fois plus cher que le mono-vue en paramètres et en temps d'inférence (VGS-CNN-P04 : +0,035 de macro-F1 par rapport à E01, pour 1,9 fois le temps d'inférence).
- **B01 :** il obtient 0,927 avec 498 paramètres et 0,135 ms par fenêtre. Le meilleur réseau le dépasse de +0,025 en moyenne par participant, sans différence significative (p = 0,30), pour 1,6 fois le temps d'inférence et 289 fois plus de paramètres. Sur les postures statiques, B01 obtient les meilleurs F1 de test (SITTING 0,895 ; STANDING 0,907) ; tous les CNN multi-vue le dépassent sur les trois activités de marche (0,93 à 1,00, contre 0,91 à 0,93 pour B01).
- **Mesure sur GPU reportée :** le temps d'inférence sur GPU n'a pas été mesuré dans une session contrôlée (limite d'utilisation de Colab) ; seuls les temps indicatifs de la campagne sont disponibles (0,012 à 0,027 ms par fenêtre).

![Performance et coût](../results/figures/phase11_12/cost_vs_performance.png)

## 6. Variabilité

- **Entre participants (dominante) :** l'écart-type du macro-F1 par participant va de 0,06 à 0,15 selon le modèle. Les participants 9 et 10 sont les plus difficiles (macro-F1 moyen de 0,72 et 0,70 sur l'ensemble des modèles, contre 0,87 à 0,98 pour les autres), comme le participant 14 en validation (`results/tables/phase12/variability.csv`).
- **Entre graines :** l'écart-type sur les 3 graines va de 0,003 à 0,038 ; il est le plus élevé pour les LSTM (E03 0,038, VGS-LSTM-P04 0,030).
- **Validation et test :** les écarts entre validation et test vont de −0,033 à +0,034. Le classement des partitions LSTM n'est pas stable entre les deux ensembles (P02 : 1ʳᵉ en validation, 4ᵉ en test ; P10 : 9ᵉ puis 3ᵉ). Pour le CNN, P04 est première sur les deux.

![Macro-F1 par participant](../results/figures/phase11_12/test_macro_f1_per_participant.png)

## 7. Limites

- **Puissance :** 9 participants de test (plus petite p-valeur atteignable 0,0039), 3 graines, 10 partitions pour la corrélation de rang. Un résultat non significatif n'établit pas l'absence d'effet : les effets de l'ordre de 0,01 à 0,02 ne sont pas détectables ici.
- **Sélection sur une petite validation :** 5 participants ont servi à l'arrêt précoce, aux hyperparamètres, aux poids de fusion et à $P_{val}$. Les poids de fusion tardive choisis sur la validation font moins bien sur le test que la moyenne simple pour E09 (0,939 contre 0,946, descriptif).
- **Capacité :** les modèles multi-vue ont jusqu'à 2,4 fois plus de paramètres que les mono-vue ; l'effet de la fusion n'est pas séparé de celui de la capacité.
- **Validité externe :** un seul jeu de données de laboratoire (30 participants, un smartphone porté à la taille), des signaux déjà filtrés et segmentés ; les conclusions de la VGS sont propres à ces six variables.
- **Écarts au protocole, documentés avant le test :** évaluation sur CPU au lieu du GPU, critère de reproduction porté sur les classes prédites ; mesure de l'inférence sur GPU reportée.
- **Hyperparamètres :** grille de 4 configurations seulement, identique pour toutes les expériences ; un réglage plus fin pourrait modifier l'écart entre CNN et LSTM.

## 8. Conclusion

Les résultats confirmés sont les suivants :
- l'accéléromètre est nettement plus informatif que le gyroscope ;
- le CNN 1D est supérieur ou égal au LSTM, avec une différence significative pour 3 configurations sur 6 ;
- pour VGS-CNN, la répartition des variables entre les vues influence la performance au-delà de la variabilité entre graines ;
- pour le LSTM, la fusion précoce dépasse la fusion intermédiaire.

L'apport de la fusion, la supériorité de la fusion intermédiaire et l'intérêt d'un regroupement guidé par la cohésion statistique ne sont pas confirmés. La meilleure performance de test est obtenue par VGS-CNN-P04 (0,954 ± 0,009), sélectionné sur la validation. Une baseline à 82 caractéristiques statistiques (0,927) reste cependant non significativement différente des meilleurs réseaux, pour un coût bien plus faible.
