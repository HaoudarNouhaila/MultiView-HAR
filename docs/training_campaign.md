# Campagne d'entraînement des Phases 6 à 10

> **Statut :** campagne préparée et vérifiée (tests, exécution à blanc locale) ; **expériences non exécutées**. Les Phases 6 à 10 ne seront considérées comme terminées qu'après l'exécution de `notebooks/11_training_campaign_colab.ipynb` sur GPU et l'analyse de ses résultats.

## 1. Inventaire

| Phase | Expériences | Stratégie | Entrée | Entraînements |
|---|---|---|---|---|
| 6 | E01, E02 (CNN) ; E03, E04 (LSTM) | mono-vue | accéléromètre ; gyroscope | 4 × 7 = 28 |
| 7 | E05 (CNN), E06 (LSTM) | fusion précoce | 6 variables | 2 × 7 = 14 |
| 8 | E07 (CNN), E08 (LSTM) | fusion intermédiaire | deux vues | 2 × 7 = 14 |
| 9 | E09 (E01 + E02), E10 (E03 + E04) | fusion tardive | probabilités de validation | aucun (3 combinaisons chacune) |
| 10 | VGS-CNN-P01…P10, VGS-LSTM-P01…P10 | regroupement des variables | 10 partitions | 20 × 7 = 140 |
| | | | **Total** | **196 entraînements** |

Chaque expérience entraînée : 4 runs de recherche (graine 100) + 3 runs principaux (graines 0, 1, 2). Architectures, réglages et justifications : protocole, sections 5.2, 5.4, 6 et 7 ; code : `src/multiview_har/models.py`, `experiments.py`, `campaign.py`.

## 2. Déroulement et équité

1. **Recherche :** 4 configurations (taux d'apprentissage ∈ {10⁻³ ; 3·10⁻⁴} × décroissance des poids ∈ {10⁻⁴ ; 10⁻²}), réglages fixes identiques (AdamW, batch de 64, ≤ 60 epochs, patience 10, écrêtage du gradient à 1,0).
2. **Sélection :** meilleur macro-F1 de validation (égalité : première configuration), enregistrée dans `selection.json` avant les runs principaux.
3. **Runs principaux :** configuration retenue avec les graines 0, 1 et 2. À graine égale, une même architecture reçoit les mêmes poids initiaux et les mêmes batchs quelle que soit la partition (appariement par graine, protocole section 5.5).
4. **Fusion tardive :** après E01–E04, poids de l'accéléromètre choisi sur la validation dans {0 ; 0,05 ; … ; 1}, moyenne simple également rapportée.

Le même budget de recherche s'applique à toutes les expériences entraînées, partitions de la VGS comprises (option (a) du protocole). Le test n'est jamais chargé.

## 3. Reprise, suivi et coût

- **Dossiers sur Google Drive** (`MyDrive/MultiView-HAR/campaign/`) : `<expérience>/search/<configuration>_seed100/`, `<expérience>/selection.json`, `<expérience>/main/seed<s>/` ; chaque run contient sa configuration, son environnement, ses courbes, ses métriques et probabilités de validation, son checkpoint et, pour les runs principaux, un temps d'inférence indicatif.
- **Fin d'un run :** `summary.json`, écrit en dernier. Un run terminé n'est jamais recalculé ; un dossier incomplet (session interrompue) est supprimé et le run relancé depuis son début, ce qui reproduit le run non interrompu (entraînement déterministe).
- **Suivi :** `progress.csv` (avancement par expérience), `status.csv` (état de chaque run), `summary.csv` (résultats de validation par expérience) ; une ligne affichée après chaque run, avec le temps restant estimé.
- **Coût :** calibration d'une epoch par type de modèle sur le GPU de la session, puis durées réelles des runs terminés ; estimation attendue (nombre moyen d'epochs observé) et borne supérieure (60 epochs).
- **Comparabilité des coûts :** B01 est chronométrée sur le CPU local, les réseaux sur GPU ; ces durées ne sont pas comparées entre elles. La comparaison des coûts (RQ5) se fera en Phase 11, avec l'inférence de tous les modèles mesurée sur un même matériel.

## 4. Vérifications réalisées avant l'exécution

- Tests : 119 réussis en local, 3 ignorés faute de GPU (dont 15 tests de la campagne et des architectures : registre conforme au protocole, dimensions, nombre de paramètres identique entre partitions, ordre d'exécution, sélection, absence de recalcul, reprise d'un run interrompu avec résultat identique, limite du nombre de runs, calibration, estimation, fusion tardive et refus de prédictions désalignées).
- Exécution à blanc sur un sous-ensemble des données réelles (CPU ; 1 configuration, 1 graine, 1 epoch ; **sans portée expérimentale**) : 56 entraînements en 135 s, 30 expériences sur 30 complètes, fusions tardives calculées.

## 5. Exécution sur Colab

1. Importer `notebooks/11_training_campaign_colab.ipynb` (*Fichier → Importer un notebook*), autoriser le secret `GITHUB_TOKEN` pour ce notebook, choisir un GPU T4.
2. *Exécution → Tout exécuter* ; autoriser Google Drive. Le notebook clone ou met à jour le dépôt, exécute la suite de tests, régénère et vérifie les données, calibre, affiche l'estimation, puis lance la campagne.
3. En cas de déconnexion ou de fin de session : relancer *Tout exécuter* ; la campagne reprend.
4. À la fin, le notebook produit `campaign_results.zip` (résultats légers, sans checkpoint), téléchargé et copié sur Google Drive. Le placer dans `results/runs/` du dépôt local (dossier non versionné) pour l'analyse des Phases 6 à 10.
