# Protocole scientifique — version initiale (Phase 0)

> **Statut :** version initiale rédigée **avant toute exploration des données**, complétée le 2026-12-01 par l'étude du regroupement des variables (RQ6, RQ7). Aucun résultat n'est supposé.
> Ce document est complété au fil des phases. Il doit être **figé avant la campagne principale (Phase 11)**. Toute modification ultérieure est datée et justifiée dans `experiment_log.md`.
> Les éléments marqués « à décider » le seront dans la phase indiquée, toujours sans utiliser le test.
> Vocabulaire : on parle de **découpage** pour la séparation des données (train / validation / test) et de **partition** ou **regroupement** pour la répartition des variables entre les vues.

## 1. Problématique

Comment exploiter au mieux deux sources inertielles hétérogènes et synchronisées (accéléromètre et gyroscope d'un smartphone porté à la taille) pour reconnaître l'activité de **participants jamais vus à l'entraînement**, à partir de fenêtres de 2,56 s ? À quel niveau du modèle faut-il combiner ces sources, et à quel coût ?

Plus largement : la manière dont les variables sont **réparties entre les vues** à l'entrée d'un modèle multi-vue influence-t-elle ses performances ? Et peut-on choisir cette répartition à partir des seules relations statistiques entre les variables, sans entraîner de modèle ?

Formalisation : les six variables sont notées $a_x, a_y, a_z$ (`total_acc`) et $g_x, g_y, g_z$ (`body_gyro`). Chaque exemple *i* est décrit par $X_i^{acc} \in \mathbb{R}^{128 \times 3}$, $X_i^{gyro} \in \mathbb{R}^{128 \times 3}$, une activité $y_i \in \{0, \dots, 5\}$ et un participant $s_i \in \{1, \dots, 30\}$. On cherche $f(X^{acc}, X^{gyro}) \rightarrow \hat{y}$ maximisant le Macro-F1 sur des participants absents de l'entraînement.

## 2. Questions de recherche

- **RQ1** — Quel capteur fournit les informations les plus discriminantes pour reconnaître les activités humaines ?
- **RQ2** — La fusion de l'accéléromètre et du gyroscope améliore-t-elle les performances par rapport aux approches mono-vue ?
- **RQ3** — Quelle architecture est la plus adaptée aux séries temporelles étudiées : CNN 1D ou LSTM ?
- **RQ4** — Quelle stratégie de fusion est la plus efficace : Early, Intermediate ou Late Fusion ?
- **RQ5** — Quels sont les compromis entre performances prédictives, complexité et coût computationnel ?
- **RQ6** — Comment la répartition initiale des variables entre les vues influence-t-elle les performances de classification ?
- **RQ7** — Les relations statistiques entre les variables permettent-elles d'identifier des regroupements plus performants ?

## 3. Hypothèses

Chaque hypothèse précise : l'énoncé testé, la justification a priori, les expériences qui la testent et ce qui la contredirait. Une hypothèse contredite est un résultat aussi valable qu'une hypothèse confirmée.

### H1 (RQ1) — Capteur le plus discriminant

- **Énoncé :** à architecture identique, la vue accéléromètre (`total_acc`) obtient un Macro-F1 plus élevé que la vue gyroscope (`body_gyro`).
- **Justification a priori :** `total_acc` contient la projection de la gravité, donc l'orientation du téléphone, information potentiellement utile pour séparer les postures statiques (SITTING, STANDING, LAYING). Le gyroscope, insensible à la gravité, mesure une vitesse angulaire proche de 0 au repos, quelle que soit la posture.
- **Expériences :** E01 vs E02 (CNN 1D), E03 vs E04 (LSTM) ; F1 par activité, en distinguant activités statiques et dynamiques.
- **Contredite si :** le gyroscope égale ou dépasse l'accéléromètre au-delà de la variabilité observée entre graines.

### H2 (RQ2) — Apport de la fusion

- **Énoncé :** pour chaque architecture, au moins une stratégie de fusion obtient un Macro-F1 plus élevé que le meilleur modèle mono-vue de la même architecture.
- **Justification a priori :** principe de complémentarité — l'accéléromètre renseigne l'orientation et l'intensité du mouvement, le gyroscope la dynamique de rotation.
- **Expériences :** E05, E07, E09 comparés à E01 et E02 (CNN 1D) ; E06, E08, E10 comparés à E03 et E04 (LSTM).
- **Contredite si :** aucune fusion ne dépasse le meilleur mono-vue au-delà de la variabilité entre graines (vues redondantes ou fusion mal exploitée).
- **Contrôle :** le nombre de paramètres de chaque modèle est documenté. Si un gain apparaît, on vérifie qu'il ne s'explique pas uniquement par une capacité plus grande (comparaison complémentaire à capacité comparable si nécessaire).

### H3 (RQ3) — CNN 1D ou LSTM

- **Énoncé (bilatéral, sans direction supposée) :** le Macro-F1 diffère entre CNN 1D et LSTM à protocole et budget d'optimisation comparables.
- **Arguments a priori :** le CNN 1D capte des motifs locaux (impacts des pas, cycles courts) et se parallélise bien ; le LSTM modélise des dépendances séquentielles sur toute la fenêtre, mais 128 pas forment une séquence courte et l'entraînement des réseaux récurrents peut être plus délicat.
- **Expériences :** E01 vs E03, E02 vs E04, E05 vs E06, E07 vs E08, E09 vs E10 ; VGS-CNN vs VGS-LSTM (section 5).
- **Remarque :** « aucune différence observable » est une conclusion possible et valide.

### H4 (RQ4) — Stratégie de fusion

- **Énoncé :** la fusion intermédiaire obtient le Macro-F1 le plus élevé parmi les trois stratégies.
- **Justification a priori :** des encodeurs séparés s'adaptent à l'hétérogénéité des vues (unités, échelles, dynamiques), tout en permettant d'apprendre des interactions entre leurs représentations.
- **Arguments contraires :** l'Early Fusion peut capter des interactions fines entre canaux dès les premières couches ; la Late Fusion est plus simple et potentiellement moins sujette au sur-apprentissage.
- **Expériences :** E05 vs E07 vs E09 (CNN 1D) ; E06 vs E08 vs E10 (LSTM).

### H5 (RQ5) — Compromis performance / coût

- **Énoncé (a) :** à nombre de paramètres comparable, le LSTM a un temps d'entraînement par epoch et un temps d'inférence plus élevés que le CNN 1D (traitement séquentiel des 128 pas de temps).
- **Énoncé (b) :** les gains de Macro-F1 apportés par la fusion, s'ils existent, s'accompagnent d'un surcoût en paramètres et en temps d'inférence (la Late Fusion exécute deux modèles complets).
- **Mesures :** voir section 8.

### H6 (RQ6) — Influence de la répartition des variables

- **Énoncé principal (bilatéral) :** à architecture, hyperparamètres et nombre de paramètres identiques, le Macro-F1 varie selon la partition des six variables en deux vues ; les écarts entre partitions dépassent la variabilité entre graines.
- **Énoncé secondaire (directionnel) :** le regroupement naturel par capteur (P01) figure parmi les partitions les plus performantes.
- **Justification a priori :** les variables d'un même capteur partagent unité, échelle, bruit et phénomène physique (rotation du vecteur gravité entre les axes de l'accéléromètre ; rotation du corps pour les axes du gyroscope). Un encodeur spécifique peut exploiter cette cohérence.
- **Arguments contraires :** une vue mixte donne à chaque encodeur spécifique à la fois une information d'orientation (accéléromètre) et de rotation (gyroscope), ce qui permet des interactions entre capteurs dès les premières couches.
- **Expériences :** VGS-CNN-P01 à P10 et VGS-LSTM-P01 à P10 (section 5).
- **Contredite si :** les écarts entre partitions restent dans la variabilité entre graines (énoncé principal) ; P01 se classe dans la moitié inférieure des partitions (énoncé secondaire).

### H7 (RQ7) — Regroupement guidé par les relations statistiques

- **Énoncé principal :** le score de cohésion statistique d'une partition (section 5.3), calculé sur les seules données d'entraînement et sans entraîner de modèle, est associé à son Macro-F1 de validation. Mesure : corrélation de rang de Spearman entre le score et le Macro-F1 moyen (sur les graines), sur les 10 partitions.
- **Énoncé secondaire :** la partition sélectionnée par le critère statistique (P_stat) obtient un Macro-F1 au moins égal à celui du regroupement naturel (P01).
- **Justification a priori :** regrouper des variables fortement dépendantes donne à chaque encodeur spécifique un sous-espace cohérent.
- **Argument contraire :** regrouper des variables peu dépendantes donne à chaque vue des informations complémentaires. Le signe de la corrélation de rang indiquera laquelle des deux logiques est observée.
- **Contredite si :** aucune association monotone nette entre score et performance n'est observée.
- **Limite connue :** avec 10 partitions, seule une association forte peut être mise en évidence.

### Analyse exploratoire proposée — groupes cinématiquement couplés

- **Physique :** pour un vecteur fixe dans le repère terrestre (la gravité), sa projection dans le repère du téléphone évolue selon $\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$. Une rotation autour de l'axe x modifie donc la gravité mesurée sur les axes y et z (et de même par permutation des axes).
- **Conséquence :** les partitions P02, P06 et P10 (échange d'axes de même indice) regroupent une vitesse angulaire avec les deux axes d'accélération qu'elle fait varier — par exemple $\{a_y, a_z, g_x\}$.
- **Question :** ces 3 partitions se distinguent-elles des 6 autres partitions mixtes ? Analyse **exploratoire** (3 contre 6 partitions, puissance très faible), présentée comme telle.
- **Prérequis :** les axes de l'accéléromètre et du gyroscope sont exprimés dans le même repère du téléphone. **Vérifié en Phase 2.3 (2026-12-02)** : parmi les 48 permutations signées des axes du gyroscope, (−x, −y, −z) est la plus compatible avec $\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$ (16 participants d'entraînement ; r = 0,302 après filtrage à 0,5 Hz ; meilleure pour 13 participants sur 16). L'ordre des axes est donc identique pour les deux capteurs ; seule la convention de signe de la vitesse angulaire est inversée, ce qui ne modifie pas le couplage exploité par P02, P06 et P10 (`notebooks/04_sensor_frame_consistency.ipynb`).

## 4. Données et découpage train / validation / test

- **Source :** UCI HAR, fichiers Inertial Signals. Vue 1 : `total_acc` (N, 128, 3). Vue 2 : `body_gyro` (N, 128, 3). Early Fusion : concaténation sur l'axe des canaux (N, 128, 6).
- **Test :** test officiel (participants disjoints du train officiel), conservé intact et évalué **une seule fois**, en fin de campagne.
- **Validation :** 5 participants du train officiel (8, 14, 21, 25, 27 ; 1 797 fenêtres), disjoints des 16 participants d'entraînement (5 555 fenêtres). Règle de sélection, fixée en Phase 2.0 (2026-12-02) avant toute statistique de l'analyse exploratoire : parmi les $\binom{21}{5} = 20\,349$ ensembles possibles, conserver la moitié la plus représentative (distance en variation totale entre les distributions de classes de la validation et de l'entraînement inférieure ou égale à la médiane, 0,0224), puis tirer un ensemble au hasard avec la graine 0 ; distance obtenue : 0,0198. Implémentation : `src/multiview_har/splits.py`.
- **Interdit :** toute séparation aléatoire des fenêtres (des fenêtres successives partagent 50 % de leurs échantillons, ce qui provoquerait une fuite de données).
- **Statistiques ajustées sur le train uniquement :** paramètres de normalisation, matrice de corrélation servant au regroupement guidé (section 5.3), et toute autre statistique utilisée pour une décision de modélisation.
- **Normalisation (décidée en Phase 3, 2026-12-02) :** standardisation par variable $z = (x - \mu_c)/\sigma_c$, avec $\mu_c$ et $\sigma_c$ (écart-type de population) calculés sur toutes les mesures des fenêtres des 16 participants d'entraînement, puis appliqués sans modification à la validation et au test ; aucun centrage par fenêtre ; paramètres versionnés dans `configs/standardization.json`. Données stockées en float32, disposition `(N, 128, C)` ; labels encodés de 0 à 5 (identifiant officiel − 1) ; implémentation `src/multiview_har/preprocessing.py`. Point d'attention pour la VGS : sans standardisation par canal, une vue mixte mélange des grandeurs d'unités et d'échelles différentes (g et rad/s), et l'effet du regroupement serait confondu avec un effet d'échelle. Le prétraitement retenu est appliqué de façon identique à toutes les expériences. Éléments de la Phase 2.1 ayant motivé cette décision : la standardisation par variable avec les statistiques des 16 participants d'entraînement paraît plus adaptée qu'une normalisation par l'IQR (rapport écart-type / IQR de 2,7 à 3,6 pour le gyroscope, proche de 1 pour l'accéléromètre) ; un centrage par fenêtre effacerait l'information d'orientation.

## 5. Étude du regroupement des variables (Variable Grouping Study, VGS)

### 5.1 Espace des regroupements

On répartit les six variables en deux vues de trois variables. Il existe $\binom{6}{3} = 20$ façons de choisir les trois variables de la première vue, mais choisir un groupe fixe aussi son complément, et l'ordre des deux vues n'a pas d'importance (les deux encodeurs spécifiques ont la même architecture, section 5.2). Le nombre de partitions distinctes est donc $20 / 2 = 10$ (énumération vérifiée par script le 2026-12-01).

| ID | Vue 1 | Vue 2 | Type |
|---|---|---|---|
| P01 | $a_x, a_y, a_z$ | $g_x, g_y, g_z$ | naturel (par capteur) |
| P02 | $a_y, a_z, g_x$ | $a_x, g_y, g_z$ | mixte, échange $a_x \leftrightarrow g_x$ (axes alignés) |
| P03 | $a_y, a_z, g_y$ | $a_x, g_x, g_z$ | mixte, échange $a_x \leftrightarrow g_y$ |
| P04 | $a_y, a_z, g_z$ | $a_x, g_x, g_y$ | mixte, échange $a_x \leftrightarrow g_z$ |
| P05 | $a_x, a_z, g_x$ | $a_y, g_y, g_z$ | mixte, échange $a_y \leftrightarrow g_x$ |
| P06 | $a_x, a_z, g_y$ | $a_y, g_x, g_z$ | mixte, échange $a_y \leftrightarrow g_y$ (axes alignés) |
| P07 | $a_x, a_z, g_z$ | $a_y, g_x, g_y$ | mixte, échange $a_y \leftrightarrow g_z$ |
| P08 | $a_x, a_y, g_x$ | $a_z, g_y, g_z$ | mixte, échange $a_z \leftrightarrow g_x$ |
| P09 | $a_x, a_y, g_y$ | $a_z, g_x, g_z$ | mixte, échange $a_z \leftrightarrow g_y$ |
| P10 | $a_x, a_y, g_z$ | $a_z, g_x, g_y$ | mixte, échange $a_z \leftrightarrow g_z$ (axes alignés) |

- **Structure :** 1 partition naturelle et 9 partitions mixtes. Chaque partition mixte s'obtient en échangeant un axe de l'accéléromètre avec un axe du gyroscope (3 × 3 = 9 échanges possibles) ; elle contient une vue « 2 acc + 1 gyro » et une vue « 1 acc + 2 gyro ».
- **Convention :** la vue 1 est celle qui contient au moins deux axes de l'accéléromètre.
- **Exhaustivité :** l'espace est assez petit pour être étudié en entier, ce qui évite tout échantillonnage des regroupements.

### 5.2 Architecture VGS

```
Vue 1 (B, 128, 3) → [Encodeur spécifique E1] → H1 (B, T', d) ─┐
                                                              ├─ concaténation des canaux → (B, T', 2d)
Vue 2 (B, 128, 3) → [Encodeur spécifique E2] → H2 (B, T', d) ─┘
        → [Encodeur partagé S] → h (B, d_s) → [Classifieur C] → logits (B, 6)
```

- **Encodeurs spécifiques E1, E2 :** même architecture, poids distincts. Ils produisent des représentations **temporelles** (séquences de longueur T').
- **Encodeur partagé S :** commun aux deux vues, il traite les représentations concaténées et modélise les interactions temporelles entre les vues, puis résume la séquence en un vecteur.
- **Classifieur C :** couche(s) fully connected produisant 6 logits.
- **Variantes :** VGS-CNN (E1, E2 et S convolutifs) et VGS-LSTM (E1, E2 et S récurrents), en cohérence avec RQ3.
- **Propriété clé :** chaque vue contient toujours 3 variables, donc le **nombre de paramètres est strictement identique pour les 10 partitions**. Toute différence de performance vient du regroupement (ou de l'aléa d'entraînement), pas de la capacité.
- **Différence avec E07/E08 :** dans la fusion intermédiaire, chaque encodeur produit un vecteur et un classifieur commun les combine ; ici, la fusion a lieu au niveau des séquences et elle est suivie d'un encodeur partagé. La comparaison VGS-CNN-P01 vs E07 (et VGS-LSTM-P01 vs E08) renseigne sur l'apport de l'encodeur partagé (capacités différentes, documentées).
- **Choix méthodologique du projet :** « encodeur partagé » désigne un encodeur commun appliqué aux représentations temporelles concaténées des deux vues. Variante non retenue : un même encodeur (poids partagés) appliqué séparément à chaque vue.
- **Détails (fixés le 2026-12-02, avant tout entraînement ; `src/multiview_har/models.py`) :** VGS-CNN : E1, E2 = encodeurs CNN de la section 6 (sortie temporelle `(B, 64, 16)`), concaténation `(B, 128, 16)`, S = Conv1d(128 → 64, noyau 3) + BatchNorm + ReLU + moyenne temporelle ($d_s$ = 64) ; VGS-LSTM : E1, E2 = LSTM à une couche (sortie `(B, 128, 64)`), concaténation `(B, 128, 128)`, S = LSTM à une couche (64) + dernier pas de temps. Paramètres entraînables : 143 686 (VGS-CNN) et 85 382 (VGS-LSTM), identiques pour les 10 partitions (vérifié par un test).

### 5.3 Regroupement guidé par les relations statistiques

- **Données :** les 16 participants d'entraînement uniquement (découpage fixé en Phase 2.0, section 4), jamais la validation ni le test.
- **Mesure principale :** matrice des corrélations de Pearson en valeur absolue $|\rho_{ij}|$ entre les 6 variables, calculée sur l'ensemble des échantillons temporels des fenêtres d'entraînement.
- **Score de cohésion d'une partition** $P = (V_1, V_2)$ : somme des dépendances à l'intérieur de chaque vue (3 paires par vue, 6 paires au total) :

$$S(P) = \sum_{\{i,j\} \subset V_1} |\rho_{ij}| + \sum_{\{i,j\} \subset V_2} |\rho_{ij}|$$

- **Sélection :** $P_{stat} = \arg\max_P S(P)$, par recherche exhaustive sur les 10 partitions. $P_{stat}$ peut coïncider avec P01 : c'est un résultat possible et valide. **Résultat (Phase 2.4, 2026-12-02) :** $P_{stat}$ = P01 ($S$ = 2,220 contre 0,705 à 1,104 pour les partitions mixtes ; P01 retenue dans 100 % de 2 000 tirages bootstrap par participant et pour toutes les variantes ci-dessous).
- **Exemple avec des valeurs fictives :** si toutes les paires d'un même capteur avaient $|\rho| = 0{,}5$ et toutes les paires entre capteurs $|\rho| = 0{,}1$, alors $S(P01) = 6 \times 0{,}5 = 3{,}0$, tandis que pour P02 : $\{a_y, a_z, g_x\}$ donne $0{,}5 + 0{,}1 + 0{,}1 = 0{,}7$ et $\{a_x, g_y, g_z\}$ donne $0{,}1 + 0{,}1 + 0{,}5 = 0{,}7$, soit $S(P02) = 1{,}4$.
- **Variantes exploratoires (liste définitive, fixée en Phase 2.4 le 2026-12-02, avant tout entraînement) :** $|\rho|$ de Spearman ; information mutuelle (estimateur des k = 3 plus proches voisins, moyenne de 3 sous-échantillons de 20 000 mesures uniques, graines 0 à 2) ; $|\rho|$ de Pearson intra-fenêtre (signaux centrés par fenêtre) ; $|\rho|$ de Pearson inter-fenêtres (moyennes des fenêtres). Indice complémentaire de redondance entre vues : première corrélation canonique entre les deux vues. Implémentation : `src/multiview_har/dependence.py`, `src/multiview_har/partitions.py` ; résultats : `notebooks/05_variable_dependencies.ipynb`.
- **Contrainte 3 / 3 :** conservée pour rester comparable aux 10 partitions (même nombre de paramètres). Un regroupement non contraint (par exemple par classification hiérarchique, pouvant produire des groupes 2 / 4) est une extension possible, hors périmètre principal.

### 5.4 Protocole d'entraînement de la VGS

- Pour les 10 partitions : même prétraitement, même architecture, mêmes hyperparamètres, même budget d'entraînement, mêmes graines. Seul le regroupement change.
- **Politique d'hyperparamètres** : les régler sur une seule partition (par exemple P01) avantagerait cette partition. Options : (a) même petit budget de recherche pour chaque partition (équitable mais coûteux) ; (b) hyperparamètres fixés une seule fois, sans regarder les résultats VGS d'une partition particulière (moins coûteux ; biais possible en faveur de P01, dont la direction sera documentée). **Décision (2026-12-02, avant tout entraînement) : option (a)** — chaque partition bénéficie de la même recherche que les expériences E01 à E08 (section 7), pour un coût mesuré par la campagne (section 8) ; c'est l'option qui évite tout avantage a priori à une partition.
- **Budget :** 10 partitions × 3 graines × 2 architectures = 60 entraînements principaux, plus la recherche de l'option (a) : 10 × 2 × 4 = 80 entraînements à une graine, soit 140 entraînements pour la VGS. Aucune réduction n'est prévue ; toute modification serait justifiée dans le journal, avant toute évaluation sur le test.

### 5.5 Analyse de la VGS

- **Par partition :** moyenne et écart-type du Macro-F1 sur les graines, en validation puis, en fin de campagne, sur le test.
- **H6 (principal) :** comparaison de la variabilité entre partitions et de la variabilité entre graines. Choix du test à arrêter avant d'examiner le test : si les mêmes graines sont utilisées pour toutes les partitions, les runs sont appariés par graine (architecture identique, donc mêmes poids initiaux et même ordre des batches pour une graine donnée) ; un test pour mesures appariées comme celui de Friedman (blocs = graines) serait alors a priori plus adapté que Kruskal–Wallis, qui suppose des échantillons indépendants.
- **H6 (secondaire) :** rang de P01 parmi les 10 partitions. Si le regroupement n'avait aucun effet, chaque rang serait également probable : P01 serait premier avec une probabilité de 1/10 = 0,1. Le rang seul ne peut donc pas établir une différence au seuil de 5 %.
- **H7 :** corrélation de Spearman entre $S(P)$ et le Macro-F1 moyen de validation (n = 10). Complément exploratoire : même corrélation sur les 9 partitions mixtes, dont le classement par $S(P)$ est instable selon le bootstrap par participant (Phase 2.4). $P_{stat}$ coïncidant avec P01, l'énoncé secondaire de H7 est sans objet et les comparaisons confirmatoires sur le test portent sur P01 et $P_{val}$.
- **Évaluation finale sur le test :** les 10 partitions sont rapportées à titre descriptif ; les comparaisons confirmatoires portent uniquement sur P01, $P_{stat}$ et $P_{val}$ (meilleure partition **en validation**). Aucune sélection n'est faite sur le test.
- **Références :** l'Early Fusion (E05, E06), qui traite les 6 variables ensemble, sert de référence « sans regroupement ».
- **Analyses exploratoires :** partitions à axes alignés (P02, P06, P10) contre les 6 autres partitions mixtes ; F1 par activité selon la partition.

## 6. Expériences

| ID | Phase | Architecture | Entrée | Fusion |
|---|---|---|---|---|
| B01 | 5 | Régression logistique et Random Forest sur 82 caractéristiques statistiques ; B01 = famille de meilleur macro-F1 de validation | `total_acc` + `body_gyro` | — |
| E01 | 6 | CNN 1D | accéléromètre | mono-vue |
| E02 | 6 | CNN 1D | gyroscope | mono-vue |
| E03 | 6 | LSTM | accéléromètre | mono-vue |
| E04 | 6 | LSTM | gyroscope | mono-vue |
| E05 | 7 | CNN 1D | acc + gyro (N, 128, 6) | Early |
| E06 | 7 | LSTM | acc + gyro (N, 128, 6) | Early |
| E07 | 8 | CNN 1D | deux encodeurs + classifieur commun | Intermediate |
| E08 | 8 | LSTM | deux encodeurs + classifieur commun | Intermediate |
| E09 | 9 | CNN 1D | probabilités de E01 et E02 | Late |
| E10 | 9 | LSTM | probabilités de E03 et E04 | Late |
| VGS-CNN-P01…P10 | 10 | CNN 1D : encodeurs spécifiques + encodeur partagé + classifieur | partitions P01 à P10 | regroupement des variables |
| VGS-LSTM-P01…P10 | 10 | LSTM : encodeurs spécifiques + encodeur partagé + classifieur | partitions P01 à P10 | regroupement des variables |

**Architectures des Phases 6 à 10 (fixées le 2026-12-02, avant tout entraînement ; `src/multiview_har/models.py`).**
- **Encodeur CNN :** 3 blocs [Conv1d (noyau 7, 64 canaux) → BatchNorm → ReLU → MaxPool(2)], sortie temporelle `(B, 64, 16)` ; champ réceptif de 50 mesures (1 s), de l'ordre d'un cycle de marche (Phase 2.2) ; résumé vectoriel par moyenne temporelle.
- **Encodeur LSTM :** 2 couches unidirectionnelles de 64 unités (dropout 0,2 entre couches) ; résumé = état du dernier pas de temps.
- **Classifieur :** Dropout(0,3) → couche linéaire vers 6 classes.
- **Modèles :** mono-vue E01–E04 = encodeur (3 canaux) + classifieur ; fusion précoce E05–E06 = encodeur (6 canaux) + classifieur ; fusion intermédiaire E07–E08 = un encodeur par vue, concaténation des deux résumés, classifieur commun ; fusion tardive E09–E10 = moyenne pondérée des probabilités des modèles mono-vue de même graine (E01 + E02, E03 + E04) ; VGS : section 5.2.
- **Paramètres entraînables :** CNN mono-vue 59 654, fusion précoce 60 998, fusion intermédiaire 119 302 ; LSTM mono-vue 51 334, fusion précoce 52 102, fusion intermédiaire 102 662 (différences de capacité documentées, contrôle de H2).

**Spécification de B01 (fixée le 2026-12-02, Phase 5.0, avant tout entraînement).**
- **Caractéristiques (82 par fenêtre, en unités physiques**, obtenues par transformation inverse de la standardisation de la Phase 3) : pour chacune des 6 variables, moyenne, écart-type, minimum, maximum, médiane, IQR, asymétrie, kurtosis en excès, $\log_{10}$ de la puissance entre 0,3 et 3 Hz et entre 3 et 20 Hz (périodogramme de Hann), fréquence dominante entre 0,3 et 20 Hz, moyenne des variations absolues successives (72) ; corrélations intra-fenêtre entre axes d'un même capteur (6) ; moyenne et écart-type de $\lVert a \rVert$ et de $\lVert \omega \rVert$ (4). Chaque caractéristique est calculée fenêtre par fenêtre ; les 561 caractéristiques du dataset ne sont pas utilisées.
- **Modèles :** régression logistique multinomiale (pénalité L2, caractéristiques standardisées sur l'entraînement), $C \in \{0{,}01 ; 0{,}1 ; 1 ; 10 ; 100\}$ ; Random Forest de 500 arbres, `max_features` ∈ {√p ; 0,3} × `min_samples_leaf` ∈ {1 ; 5 ; 20}, graines 0, 1 et 2.
- **Sélection :** configuration de meilleur macro-F1 de validation dans chaque famille (moyenne sur les graines pour la Random Forest) ; B01 = famille de meilleur macro-F1 de validation ; les deux familles sont rapportées. Entraînement sur les 16 participants d'entraînement uniquement, sans réentraînement sur entraînement + validation ; évaluation sur le test en Phase 11 seulement.
- **Analyses exploratoires :** importance par permutation des caractéristiques de chaque capteur sur la validation ; variantes mono-capteur (caractéristiques de l'accéléromètre seul, du gyroscope seul) sélectionnées selon la même procédure.
- **Coût :** temps d'ajustement et d'inférence mesurés sur le CPU local, matériel et nombre de threads enregistrés ; ces durées ne sont pas comparables aux durées mesurées sur GPU (comparaison sur un même matériel en Phase 11).

Expériences complémentaires envisagées : vue `body_acc` à la place de `total_acc` ; robustesse à l'absence d'un capteur (méthodologie à définir avant toute mise en œuvre).

## 7. Entraînement et sélection

- **Optimisation (fixée le 2026-12-02, avant tout entraînement ; `src/multiview_har/experiments.py`) :** AdamW, batch de 64, au plus 60 epochs, patience de 10 epochs, écrêtage de la norme du gradient à 1,0 ; identique pour toutes les expériences entraînées (E01–E08, VGS).
- **Recherche d'hyperparamètres (même budget pour chaque expérience entraînée, partitions de la VGS comprises) :** taux d'apprentissage ∈ {10⁻³ ; 3·10⁻⁴} × décroissance des poids ∈ {10⁻⁴ ; 10⁻²}, soit 4 configurations, chacune entraînée une fois avec la graine 100 (ces runs constituent la campagne pilote : vérification des modèles et mesure des durées) ; sélection sur le macro-F1 de validation (égalité : première configuration de la grille). Runs principaux : configuration retenue × graines 0, 1 et 2, distinctes de la graine de recherche afin que les scores rapportés ne soient pas ceux qui ont servi à la sélection. Inventaire : 28 expériences entraînées × (4 + 3) = 196 entraînements, et 2 fusions tardives × 3 graines.
- **Fusion tardive :** poids $w$ du modèle accéléromètre dans {0 ; 0,05 ; … ; 1}, choisi sur le macro-F1 de validation pour chaque graine (égalité : poids le plus proche de 0,5) ; la moyenne simple ($w$ = 0,5) est également rapportée.
- **Sélection :** hyperparamètres, epoch d'arrêt (early stopping), poids de Late Fusion et partition $P_{val}$ choisis **exclusivement sur la validation**.
- **Équité :** mêmes découpages pour toutes les expériences ; budgets d'optimisation comparables (même nombre maximal d'epochs, même patience, même effort de recherche d'hyperparamètres).
- **Late Fusion :** moyenne simple, puis moyenne pondérée dont le poids est choisi sur la validation. Biais connu : cette même validation a servi à l'early stopping des modèles mono-vue, ce qui peut rendre l'estimation de validation légèrement optimiste ; ce biais est documenté.
- **Graines :** campagne pilote (une graine) pour vérifier les modèles et mesurer les durées, puis trois graines pour la campagne principale. Toutes les graines sont documentées.
- **Déterminisme :** options déterministes de PyTorch activées lorsque c'est possible ; tout non-déterminisme résiduel sur GPU est documenté.
- **Implémentation (Phase 4, `src/multiview_har/training.py`) :** pour chaque run, la graine fixe les poids initiaux (modèle créé après `set_seed`) et, par un générateur dédié, l'ordre des mini-batchs d'entraînement : à graine égale, deux architectures identiques reçoivent les mêmes poids initiaux et les mêmes batchs, quelle que soit la partition. Arrêt précoce sur le macro-F1 de validation (amélioration stricte, patience configurable), restauration des poids de la meilleure epoch ; optimiseur Adam ou AdamW, taux d'apprentissage, décroissance des poids, taille de batch, nombre maximal d'epochs et patience fixés en Phase 6 et identiques pour toutes les expériences comparées. Le chargeur de test n'est construit que sur demande explicite, pour l'évaluation finale.

## 8. Métriques et mesures

- **Métrique principale :** Macro-F1.
- **Métriques secondaires :** Accuracy, Macro-Precision, Macro-Recall, F1 par activité, matrice de confusion, Micro-F1. En classification multi-classe à label unique, le Micro-F1 est égal à l'accuracy ; il est rapporté par complétude.
- **Coût :** nombre de paramètres entraînables, temps d'entraînement, temps d'inférence.
- **Conditions de mesure des temps :** le temps d'inférence de tous les modèles est mesuré dans une même session, sur le même matériel, avec la même taille de batch et un nombre de threads fixé. Le nom du GPU est enregistré à chaque run.
- **Matériel et comparabilité :** B01 est ajustée et chronométrée sur le CPU local, les réseaux sur GPU (Colab) : ces durées ne sont jamais comparées directement. Les durées d'entraînement et le temps d'inférence relevés pendant la campagne (GPU, batch de 256) sont indicatifs ; la comparaison des coûts (RQ5) repose sur une mesure de l'inférence de tous les modèles, B01 comprise, sur un même CPU et, pour les réseaux, sur un même GPU, réalisée en Phase 11.
- **Agrégation :** moyenne et écart-type sur les graines ; performances par participant de test.
- **Implémentation (Phase 4) :** `src/multiview_har/metrics.py` (macro-F1, accuracy, macro-précision, macro-rappel, micro-F1, F1 par classe, matrice de confusion ; macro-F1 par participant calculé sur les classes présentes chez ce participant) ; `training.count_parameters` et `training.measure_inference_time` (médiane de 3 passages complets après un passage d'échauffement, taille de batch et nombre de threads enregistrés).

## 9. Analyse statistique

- Avec trois graines et neuf participants de test, la puissance statistique est limitée. Aucune différence n'est qualifiée de « significative » sans test approprié.
- La méthode de comparaison (par exemple une comparaison appariée par participant de test) sera choisie **avant** d'examiner les résultats sur le test. Pour la VGS, voir section 5.5.
- La VGS multiplie les comparaisons (10 partitions × 2 architectures) : les analyses confirmatoires sont limitées à celles annoncées en 5.5, les autres sont présentées comme exploratoires.

### 9.1 Plan de l'évaluation finale et de l'analyse statistique (figé le 2026-12-02, avant tout accès au test)

Rédigé après la campagne des Phases 6 à 10 et avant toute prédiction sur le test. Les choix qui dépendent de la validation sont enregistrés dans `results/tables/phase11/frozen_selection.json`, produit par `src/multiview_har/campaign_analysis.py` à partir des seuls résultats de validation.

- **Modèles évalués, une seule fois :** les 84 runs principaux (28 expériences entraînées × graines 0, 1 et 2), chacun avec le checkpoint de sa meilleure epoch de validation, sans réentraînement ; E09 et E10 avec le poids $w$ de chaque graine fixé sur la validation (la moyenne simple est également rapportée) ; B01 = régression logistique ($C$ = 0,1) réajustée sur les 16 participants d'entraînement (procédure déterministe), dont le macro-F1 de validation de la Phase 5 (0,9069) doit être retrouvé avant toute prédiction sur le test.
- **Contrôles préalables, arrêt en cas d'échec :** correspondance entre le fichier figé et les runs (configuration retenue, meilleure epoch, empreinte SHA-256 des prédictions de validation, poids de fusion) ; chaque checkpoint rechargé reproduit les classes prédites sur la validation lors de la campagne. Tous les contrôles portent sur la validation et précèdent la première prédiction sur le test.
- **Choix figés sur la validation (moyenne des 3 graines) :** meilleur mono-vue E01 (CNN) et E03 (LSTM) ; meilleure fusion E07 (CNN) et E08 (LSTM) ; $P_{val}$ = P04 (VGS-CNN) et P02 (VGS-LSTM) ; $P_{stat}$ = P01 ; meilleur réseau VGS-CNN-P04.
- **Mesures :** macro-F1 (principal), accuracy, macro-précision, macro-rappel, F1 par activité et matrice de confusion, pour chaque run sur les 2 947 fenêtres du test ; macro-F1 par participant de test (9).
- **Agrégation et unité d'analyse :** performance d'une expérience = moyenne ± écart-type, sur les 3 graines, du macro-F1 de test. Les comparaisons sont appariées par **participant de test** : pour chaque expérience, macro-F1 de chaque participant moyenné sur les 3 graines (9 valeurs).
- **Test apparié :** test des rangs signés de Wilcoxon, exact et bilatéral, sur les 9 différences par participant (différences nulles écartées). Estimation associée : différence moyenne, intervalle bootstrap à 95 % (10 000 rééchantillonnages des participants, graine 0) et nombre de participants en faveur de chaque modèle. Avec 9 participants, la plus petite p-valeur atteignable est 2/512 ≈ 0,0039.
- **Familles de comparaisons confirmatoires, correction de Holm dans chaque famille (α = 0,05) :** une différence n'est dite significative que si sa p-valeur corrigée est inférieure à 0,05.
  - H1 : E01 vs E02 ; E03 vs E04 (2 comparaisons).
  - H2 : E07 vs E01 ; E08 vs E03 — meilleure fusion contre meilleur mono-vue, choisis sur la validation (2).
  - H3 : E01 vs E03 ; E02 vs E04 ; E05 vs E06 ; E07 vs E08 ; E09 vs E10 ; VGS-CNN-P01 vs VGS-LSTM-P01 (6).
  - H4 : E07 vs E05 ; E07 vs E09 ; E08 vs E06 ; E08 vs E10 (4).
  - H6 (principal) : test de Friedman sur le macro-F1 de test des 10 partitions, blocs = graines (n = 3), p-valeur par permutation (100 000 permutations intra-bloc, graine 0 ; p du khi-deux rapportée), W de Kendall ; une analyse par architecture (2, Holm). Le même test sur la validation est rapporté en Phase 10 à titre descriptif. H6 (secondaire) : $P_{val}$ vs P01 par architecture (Wilcoxon, 2, Holm) ; rang de P01 (descriptif).
  - H7 : corrélation de Spearman entre $S(P)$ et le macro-F1 moyen de **validation** (n = 10, p-valeur exacte), analyse préenregistrée de la section 5.5, réalisée en Phase 10 ; la même corrélation avec le macro-F1 de test est rapportée à titre secondaire.
  - H5 : analyse descriptive des coûts, sans test.
  - Comparaison secondaire, hors familles : meilleur réseau (VGS-CNN-P04) vs B01 (Wilcoxon).
  - Exploratoire, sans correction et présenté comme tel : partitions à axes alignés contre les autres partitions mixtes ; Friedman avec les participants comme blocs ; F1 par activité (statiques / dynamiques) ; variabilité entre participants et entre graines.
- **Coûts (RQ5, H5), dans une même session Colab :** inférence de chaque expérience entraînée (checkpoint de la graine 0) sur le même GPU et sur le même CPU (nombre de threads fixé et enregistré), batch de 256, fenêtres du test, médiane de 3 passages après un passage d'échauffement ; B01 sur le même CPU, calcul des 82 caractéristiques compris (les réseaux reçoivent la fenêtre déjà standardisée, opération négligeable non chronométrée) ; fusion tardive = somme des deux modèles. Entraînement : durées de la campagne (même GPU T4) pour les réseaux ; B01 : CPU local (Phase 5), non comparé directement.
- **Unicité de l'évaluation :** le dossier de résultats de la Phase 11 ne peut être écrit qu'une fois (marqueur de fin) ; aucune réévaluation sélective ; toute anomalie est documentée dans le journal.

**Adaptation matérielle (2026-12-02, avant tout accès au test).** Le quota GPU gratuit de Colab étant épuisé, l'évaluation est réalisée sur CPU. Aucun entraînement n'est relancé.
- **Inchangé :** modèles et checkpoints de la campagne (meilleure epoch de validation), décisions figées (`frozen_selection.json`, SHA-256 `5bbb2fd6…6de1`), métriques, unité d'analyse, tests, familles de comparaisons, correction de Holm, unicité de l'évaluation.
- **Matériel :** CPU local (Intel Core i5-1135G7, Windows 11, PyTorch 2.14.1 en version CPU, 4 threads), celui de la Phase 5. Les checkpoints sont téléchargés depuis Google Drive ; leur correspondance avec la campagne est contrôlée par les empreintes SHA-256 des prédictions de validation et par les métadonnées de chaque checkpoint (meilleure epoch, macro-F1 de validation).
- **Contrôle de reproduction adapté au changement de matériel :** les calculs en float32 diffèrent légèrement entre CPU et GPU (ordre des sommations, noyaux cuDNN). Pour chaque run, les prédictions de validation recalculées sur CPU doivent vérifier : écart maximal des probabilités ≤ 10⁻⁴ ; classe prédite identique pour chaque fenêtre, sauf pour les fenêtres numériquement ambiguës, dont l'écart entre les deux plus fortes probabilités enregistrées pendant la campagne est ≤ 10⁻⁴. Le nombre de ces fenêtres et le macro-F1 de validation recalculé sont rapportés pour chaque run. Tout autre écart arrête l'évaluation avant le test.
- **Écart au protocole, constaté et corrigé le 2026-12-03, avant tout accès au test :** à la première exécution, le contrôle s'est arrêté avant le test. Les classes prédites et le macro-F1 de validation étaient reproduits à l'identique pour les 84 runs : aucune fenêtre modifiée sur 150 948 prédictions. En revanche, l'écart des probabilités dépassait 10⁻⁴ pour 10 runs à base de LSTM (jusqu'à 3,0·10⁻³), contre au plus 8,3·10⁻⁷ pour les CNN : les différences d'arrondi s'accumulent sur les 128 pas récurrents (LSTM de cuDNN sur GPU, implémentation CPU). Le seuil sur les probabilités, inadapté aux réseaux récurrents, est retiré. Le critère retenu porte sur les décisions, seules utilisées par les métriques : classes prédites identiques, sauf fenêtres numériquement ambiguës (règle inchangée), l'écart des probabilités restant rapporté pour chaque run. Le même critère s'applique aux fusions tardives E09 et E10, recalculées sur la validation avec les poids figés à partir des probabilités recalculées sur CPU. Décision prise sur des diagnostics de validation uniquement ; modèles, décisions figées et plan statistique inchangés.
- **Coûts, séparés de l'évaluation du test :** l'inférence de tous les réseaux et de B01 est mesurée sur ce même CPU, dans la même session (batch de 256, 4 threads, médiane de 3 passages après un passage d'échauffement). Cette mesure, sur un matériel commun, fonde la comparaison des coûts d'inférence (RQ5, H5).
- **Mesure sur GPU reportée :** l'inférence sur GPU est reportée à une session ultérieure facultative (`notebooks/14_gpu_inference_costs_colab.ipynb`). Elle n'utilise que les fenêtres d'entrée, sans labels ni métriques, et ne modifie aucun résultat. En attendant, les temps d'inférence sur GPU relevés pendant la campagne restent indicatifs.
- **Coûts d'entraînement :** durées de la campagne (même GPU T4), inchangé.
- **Conséquence attendue :** les prédictions sur CPU ne peuvent différer de celles du GPU que pour des fenêtres numériquement ambiguës ; cet écart est quantifié sur la validation avant toute prédiction sur le test.

## 10. Menaces à la validité

- **Validité interne :** confusion entre effet de la fusion et effet de la capacité ; budgets d'optimisation inégaux ; fuite de données entre découpages ; pour la VGS, hyperparamètres favorisant une partition et confusion entre effet du regroupement et effet d'échelle (normalisation).
- **Validité externe :** protocole en laboratoire, un seul emplacement et un seul modèle de smartphone, 30 participants ; signaux déjà filtrés et segmentés ; conclusions de la VGS propres à ces six variables.
- **Validité des conclusions :** peu de participants de test, peu de graines, 10 partitions seulement pour la corrélation de rang, comparaisons multiples, effet plafond possible si les performances sont proches de leur maximum.

## 11. Traçabilité

Chaque run enregistre : identifiant d'expérience (et partition pour la VGS), configuration complète, graine, commit Git, environnement (versions des bibliothèques, matériel, GPU), courbes d'apprentissage, checkpoint et métriques. Chaque décision est consignée dans `experiment_log.md`.

**Implémentation (Phase 4).** Chaque run écrit dans `<racine>/<expérience>/<expérience>_<entrée>_seed<graine>_<horodatage UTC>/` : `config.json`, `environment.json` (versions, matériel, GPU, commit et présence de modifications non commitées), `summary.json` (paramètres entraînables, meilleure epoch, durée), `history.csv` (courbes d'apprentissage), `validation_metrics.json`, `validation_predictions.npz` (probabilités, utilisées par la fusion tardive) et `checkpoint_best.pt`. La racine est `results/runs/` (non versionné) ou, sur Colab, un dossier de Google Drive désigné par la variable d'environnement `MULTIVIEW_HAR_RUNS`. Les métadonnées ne contiennent ni nom de machine, ni nom d'utilisateur, ni chemin absolu. Préparation de Colab : `notebooks/09_colab_setup.ipynb`.

## 12. Historique des modifications

- **2026-12-02 (Phase 2.0) :** découpage train / validation par participants avancé de la Phase 3 au début de la Phase 2, afin que toutes les statistiques de l'analyse exploratoire, dont le score de cohésion (section 5.3), soient calculées sans les participants de validation. Sections modifiées : 4 (validation) et 5.3 (données).
- **2026-12-02 (Phase 2.3) :** résultat de la vérification du repère commun aux deux capteurs ajouté à la section 3 (analyse exploratoire des groupes cinématiquement couplés).
- **2026-12-02 (Phase 2.4) :** liste définitive des mesures de dépendance et résultat $P_{stat}$ = P01 (section 5.3) ; conséquences pour l'analyse de H7 (section 5.5). Énoncés des hypothèses inchangés.
- **2026-12-02 (Phase 2.6) :** éléments de l'analyse exploratoire utiles à la décision de normalisation ajoutés à la section 4, sans décision (réservée à la Phase 3).
- **2026-12-02 (Phase 3) :** normalisation, type de stockage, disposition des tenseurs et encodage des labels fixés (section 4).
- **2026-12-02 (Phase 4) :** implémentation de l'entraînement, des métriques et de la traçabilité des runs décrite (sections 7, 8 et 11), sans modification des choix scientifiques.
- **2026-12-02 (Phase 5.0) :** spécification de B01 fixée avant tout entraînement (section 6).
- **2026-12-02 (préparation des Phases 6 à 10, avant tout entraînement) :** architectures (sections 5.2 et 6), optimisation, recherche d'hyperparamètres, graines et fusion tardive (section 7), politique d'hyperparamètres de la VGS — option (a) — et budget (section 5.4), comparabilité des coûts entre CPU et GPU (section 8). Énoncés des hypothèses inchangés.
- **2026-12-02 (après la campagne des Phases 6 à 10, avant tout accès au test) :** plan de l'évaluation finale et de l'analyse statistique ajouté (section 9.1) : modèles évalués, contrôles préalables, choix figés sur la validation (`results/tables/phase11/frozen_selection.json`), test apparié par participant, familles de comparaisons et correction de Holm, mesure des coûts. Choix du test de H6 précisé (section 5.5 : Friedman, blocs = graines, sur le test). Énoncés des hypothèses inchangés.
- **2026-12-02 (avant tout accès au test) :** évaluation finale réalisée sur CPU local (quota GPU de Colab épuisé) ; contrôle de reproduction des prédictions de validation adapté au changement de matériel ; coûts d'inférence mesurés sur un même CPU pour tous les modèles, mesure sur GPU reportée à une session facultative (section 9.1, « Adaptation matérielle »). Modèles, décisions figées et plan statistique inchangés.
- **2026-12-03 (avant tout accès au test) :** contrôle de reproduction sur CPU — seuil sur l'écart des probabilités retiré (inadapté aux LSTM, classes et macro-F1 de validation reproduits à l'identique pour les 84 runs) ; critère sur les classes prédites conservé et étendu aux fusions tardives (section 9.1, « Écart au protocole »).
