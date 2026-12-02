# Campagne d'entraînement des Phases 6 à 10

> **Statut :** campagne **exécutée** sur Colab (Tesla T4, commit `b58a628`) : 196 entraînements et 6 fusions tardives terminés, archive vérifiée. Résultats de validation et vérifications : `docs/phase6_10_report.md`. Évaluation finale sur le test : Phase 11, sur CPU local (`multiview_har.final_evaluation`, plan figé dans le protocole, section 9.1, adaptation matérielle comprise).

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

1. Importer `notebooks/11_training_campaign_colab.ipynb` (*Fichier → Importer un notebook*), autoriser le secret `GITHUB_TOKEN` pour ce notebook (nécessaire tant que le dépôt est privé), choisir un GPU T4.
2. *Exécution → Tout exécuter* ; autoriser Google Drive. Le notebook clone ou met à jour le dépôt, exécute la suite de tests, régénère et vérifie les données, calibre, affiche l'estimation, puis lance la campagne.
3. En cas de déconnexion ou de fin de session : relancer *Tout exécuter* ; la campagne reprend.
4. À la fin, le notebook produit `campaign_results.zip` (résultats légers, sans checkpoint), téléchargé et copié sur Google Drive. Le placer dans `results/runs/` du dépôt local (dossier non versionné) pour l'analyse des Phases 6 à 10.

## 6. Analyse des résultats partiels pendant la campagne

1. **Export sur Colab :** dans une seconde session Colab (CPU suffisant), exécuter `notebooks/12_export_partial_results_colab.ipynb`. Le notebook lit le dossier de la campagne sur Google Drive sans le modifier, n'utilise ni le dépôt ni le jeton, et produit `campaign_results_partial.zip` (fichiers légers, sans checkpoint). Variante : télécharger le dossier `campaign` depuis l'interface web de Google Drive (archive zip) ou utiliser un dossier synchronisé par Google Drive pour ordinateur.
2. **Analyse locale :** placer l'archive dans `results/runs/` (non versionné), puis :

   ```powershell
   .\.venv\Scripts\python.exe -m multiview_har.campaign_report results/runs/campaign_results_partial.zip
   ```

3. **Sorties** (`results/runs/campaign_report/`, non versionné) : `status.csv`, `progress.csv`, `summary.csv` recalculés à partir des fichiers des runs ; `search.csv` (macro-F1 de validation des 4 configurations) ; `f1_per_class.csv` ; `validation_macro_f1.png` (graines et moyenne par expérience, B01 en référence) ; `report.md`.

**Règles d'interprétation.** Le rapport porte la mention **PARTIAL** tant que des runs restent à exécuter ; un run n'est compté comme terminé que si son `summary.json` est présent. Seule la validation est lue (la campagne ne produit aucune prédiction sur le test). Une expérience avec moins de 3 graines est incomplète ; aucun test statistique n'est calculé sur des résultats partiels et les hypothèses ne sont analysées qu'à la fin de la campagne. Les runs arrêtés à 60 epochs sans arrêt précoce sont listés (sous-apprentissage possible). Fonctionnement vérifié par `tests/test_campaign_report.py` (export du notebook 12, run en cours ignoré, analyse identique depuis une archive ou un dossier, protection contre l'écrasement d'un dossier existant).
