# Rapport de la Phase 2 — Analyse exploratoire des données

> **Statut :** rapport descriptif. Les résultats proviennent des notebooks `02` à `06`, exécutés sur les 16 participants d'entraînement. Aucun modèle n'a été entraîné ; aucune hypothèse du protocole n'est testée ici. Les éléments marqués « hypothèse » restent à vérifier par les expériences des Phases 5 à 11.

## Sommaire

1. Objectifs et périmètre
2. Découpage entraînement / validation (2.0)
3. Distributions, échelles et effet participant (2.1)
4. Analyse fréquentielle et échelles de temps (2.2)
5. Cohérence des repères de l'accéléromètre et du gyroscope (2.3)
6. Dépendances entre variables et score de cohésion (2.4)
7. Complémentarité discriminante des vues (2.5)
8. Apports pour les questions de recherche
9. Limites
10. Implications pour les phases suivantes
11. Reproductibilité et traçabilité

---

## 1. Objectifs et périmètre

La Phase 2 caractérise les propriétés des signaux qui conditionnent les choix de modélisation : distributions et échelles des six variables, effet du participant, contenu fréquentiel, cohérence physique entre capteurs, structure de dépendance entre variables et complémentarité des deux vues. Elle fixe en outre, avant tout entraînement, la liste des mesures de dépendance utilisées par l'étude du regroupement des variables (protocole, section 5.3).

**Données.** Fichiers *Inertial Signals* du dataset UCI HAR : `total_acc` ($a_x, a_y, a_z$, en *g*) et `body_gyro` ($g_x, g_y, g_z$, en rad/s), fenêtres de 128 mesures à 50 Hz. `body_acc` n'est utilisé que pour deux vérifications (sections 4.3 et 5).

**Règles appliquées.** Le jeu de test n'est jamais chargé. Les 5 participants de validation sont exclus de toutes les statistiques. Les conclusions distinguent observations, hypothèses et conclusions.

## 2. Découpage entraînement / validation (Phase 2.0)

**Méthode.** Les 21 participants du train officiel sont répartis en 16 participants d'entraînement et 5 de validation. Les $\binom{21}{5} = 20\,349$ ensembles possibles de 5 participants sont énumérés ; pour chacun, la distance en variation totale entre la distribution des classes de ses fenêtres $p$ et celle des autres participants $q$ vaut

$$TV(p, q) = \frac{1}{2} \sum_{k=1}^{6} |p_k - q_k| .$$

Les ensembles de distance inférieure ou égale à la médiane (10 175 ensembles) sont conservés, puis l'un d'eux est tiré uniformément avec la graine 0. La règle combine représentativité et absence de choix manuel ; elle a été fixée avant toute statistique de l'analyse exploratoire (`src/multiview_har/splits.py`).

**Résultat.** Validation : participants 8, 14, 21, 25, 27 (1 797 fenêtres) ; entraînement : 16 participants (5 555 fenêtres) ; $TV = 0{,}0198$ (min 0,0022 ; médiane 0,0224 ; max 0,0891 sur l'ensemble des candidats). Les six activités sont présentes en validation ; aucun participant n'est commun avec le test.

## 3. Distributions, échelles et effet participant (Phase 2.1)

### 3.1 Méthodes

- **Échantillons uniques.** Deux fenêtres consécutives d'un même enregistrement partagent 64 mesures. Les chaînes de fenêtres chevauchantes (458 chaînes de 2 à 29 fenêtres, médiane 12) permettent de reconstruire les segments continus et de compter chaque mesure une seule fois : 384 832 mesures uniques (128,3 min) contre 711 040 mesures dans les fenêtres.
- **Moments.** Asymétrie $\gamma_1 = \mathbb{E}[(x-\mu)^3]/\sigma^3$ ; kurtosis en excès $\gamma_2 = \mathbb{E}[(x-\mu)^4]/\sigma^4 - 3$ ; médiane et écart interquartile (IQR) ; part des mesures telles que $|z| > 4$ avec $z = (x-\mu)/\sigma$.
- **Décomposition emboîtée de la variance** (loi de la variance totale appliquée récursivement ; activité $A$, participant $S$, fenêtre $W$) :

$$\mathrm{Var}(X) = \mathrm{Var}(\mathbb{E}[X|A]) + \mathbb{E}[\mathrm{Var}(\mathbb{E}[X|A,S] \mid A)] + \mathbb{E}[\mathrm{Var}(\mathbb{E}[X|W] \mid A,S)] + \mathbb{E}[\mathrm{Var}(X|W)] .$$

- **Stabilité des statistiques de normalisation** : recalcul de $\mu$ et $\sigma$ en retirant un participant à la fois (*leave-one-subject-out*).
- **Orientation de la gravité** en statique : direction $u = \bar{a} / \lVert \bar{a} \rVert$ du vecteur moyen de `total_acc` sur une fenêtre ; angle entre directions $\theta = \arccos(u \cdot v)$.

### 3.2 Résultats

| Variable | $\mu$ | $\sigma$ | $\gamma_1$ | $\gamma_2$ | part $\lvert z \rvert > 4$ | $\max \lvert z \rvert$ | $\sigma$ / IQR |
|---|---|---|---|---|---|---|---|
| $a_x$ (*g*) | 0,811 | 0,420 | −0,68 | 0,18 | 0 | 3,3 | 1,19 |
| $a_y$ (*g*) | 0,033 | 0,396 | 0,90 | 0,13 | 0 | 3,9 | 1,01 |
| $a_z$ (*g*) | 0,089 | 0,335 | 0,45 | 0,69 | 0 | 4,6 | 1,00 |
| $g_x$ (rad/s) | −0,002 | 0,420 | −0,28 | 6,36 | 0,59 % | 11,3 | 3,56 |
| $g_y$ (rad/s) | 0,000 | 0,381 | 0,37 | 9,06 | 0,69 % | 15,7 | 3,62 |
| $g_z$ (rad/s) | 0,001 | 0,243 | −0,41 | 4,36 | 0,49 % | 8,7 | 2,74 |

| Part de la variance (%) | activité | participant \| activité | fenêtre \| participant | intra-fenêtre |
|---|---|---|---|---|
| $a_x$ | 73,8 | 2,0 | 1,5 | 22,7 |
| $a_y$ | 69,8 | 13,6 | 7,8 | 8,8 |
| $a_z$ | 43,6 | 28,8 | 19,0 | 8,6 |
| $g_x$ | 0,4 | 1,0 | 19,3 | 79,3 |
| $g_y$ | 0,0 | 0,1 | 2,2 | 97,7 |
| $g_z$ | 0,2 | 0,2 | 5,1 | 94,5 |

- Le retrait d'un participant modifie $\mu$ d'au plus 0,012 *g* (accéléromètre) et 0,0033 rad/s (gyroscope), et $\sigma$ d'au plus 4,7 %.
- Dispersion de la direction moyenne d'une posture entre participants (médiane / maximum) : STANDING 6,1° / 12,9° ; SITTING 10,0° / 25,8° ; LAYING 17,7° / 55,2°.
- Pour un même participant, l'angle entre les directions assise et debout varie de 9,2° à 42,7° (médiane 21,6°) ; la dispersion des fenêtres autour de leur direction moyenne vaut 4,0° (STANDING), 11,6° (SITTING) et 8,0° (LAYING).

![Histogrammes](../results/figures/phase2/variable_histograms.png)
![Décomposition de la variance](../results/figures/phase2/variance_decomposition.png)
![Directions de la gravité](../results/figures/phase2/posture_gravity_directions.png)

### 3.3 Interprétation

- **Observation.** L'accéléromètre varie surtout entre activités (niveau, c'est-à-dire orientation de la gravité) ; le gyroscope varie surtout à l'intérieur des fenêtres (dynamique). Les écarts-types des deux capteurs sont du même ordre dans leurs unités ; la différence majeure porte sur le niveau (0,81 *g* contre ≈ 0) et la forme des distributions (gyroscope à queues lourdes).
- **Hypothèse.** Les deux capteurs portent des informations de nature différente, ce qui est favorable à leur fusion (H2).
- **Hypothèse.** L'orientation du téléphone propre à chaque participant (effet participant de 13,6 % et 28,8 % sur $a_y$ et $a_z$) constitue la principale source de décalage de domaine pour des participants nouveaux, en particulier pour SITTING / STANDING.

## 4. Analyse fréquentielle et échelles de temps (Phase 2.2)

### 4.1 Méthodes

- **Transformée de Fourier discrète** $X_k = \sum_{t} x_t\, e^{-2i\pi k t / N}$, à la fréquence $f_k = k f_s / N$ ; le théorème de Parseval répartit la variance du signal entre les fréquences.
- **Estimateur de Welch** sur les segments continus : sous-segments de 256 mesures (5,12 s, $\Delta f = 0{,}195$ Hz), recouvrement de 50 %, fenêtre de Hann (réduction de la fuite spectrale), moyenne retirée de chaque sous-segment.
- **Autocorrélation** de la norme $\lVert a_t \rVert$ (indépendante de l'orientation) : $r(\tau) = \sum_t (x_t - \bar{x})(x_{t+\tau} - \bar{x}) / \sum_t (x_t - \bar{x})^2$ ; période du pas = pic maximal entre 0,3 et 0,9 s ; période du cycle de marche = pic maximal entre 0,8 et 1,6 s.

### 4.2 Résultats

- Hors composante constante, la puissance des activités statiques est inférieure de 2 à 3 ordres de grandeur à celle des activités dynamiques ($a_x$ : 0,00012 *g*² contre 0,056 à 0,147 *g*²).
- En dynamique, 68 % à 75 % de la puissance de $a_x$ se situe entre 1 et 3 Hz, avec une fréquence dominante de 1,76 Hz pour les trois activités ; les fréquences dominantes du gyroscope sont plus basses (0,78 à 0,98 Hz pour $g_x$).
- En escalier, 23 % à 27 % de la puissance de $g_x$ se situe sous 0,3 Hz, contre 2 % en marche à plat.

| Activité | période du pas (s) | période du cycle (s) | période du pas par participant (s) |
|---|---|---|---|
| WALKING | 0,58 | 1,15 | 0,51 à 0,62 |
| WALKING_UPSTAIRS | 0,60 | 1,19 | 0,52 à 0,78 |
| WALKING_DOWNSTAIRS | 0,56 | 1,10 | 0,46 à 0,70 |

Le rapport médian cycle / pas vaut 2,0. Pour la marche à plat, l'autocorrélation moyenne présente un pic au cycle (1,14 s ; 0,50) supérieur au pic du pas (0,58 s ; 0,47), signe d'une asymétrie entre pas gauche et pas droit.

### 4.3 Vérification des filtres documentés

- Au plus 0,027 % de la puissance se situe au-delà de 20 Hz, pour toutes les variables et activités : cohérent avec le passe-bas documenté.
- La composante de gravité ($g = $ `total_acc` − `body_acc`) concentre 94,3 % de sa puissance sous 0,3 Hz (98,2 % sous 0,5 Hz), contre 1,3 % pour `body_acc` (sous-segments de 512 mesures, $\Delta f = 0{,}098$ Hz) : cohérent avec la séparation documentée à 0,3 Hz.

![Densité spectrale](../results/figures/phase2/power_spectral_density.png)
![Autocorrélation](../results/figures/phase2/acceleration_norm_autocorrelation.png)
![Filtre de gravité](../results/figures/phase2/gravity_filter_check.png)

### 4.4 Interprétation

- **Observation.** L'accélération se répète à chaque pas (≈ 1,76 Hz), les rotations dominantes à chaque cycle de deux pas (≈ 0,8 à 1 Hz), ce qui est cohérent avec l'alternance gauche-droite du bassin.
- **Conclusion.** Les deux filtres documentés sont vérifiés sur les données d'entraînement.
- **Hypothèse.** Les motifs utiles s'étendent d'environ 28 mesures (un pas) à 57 mesures (un cycle) : ordre de grandeur pour le champ réceptif d'un CNN 1D et pour la mémoire d'un LSTM (H3). La composante lente de $g_x$ en escalier pourrait traduire des rotations autour de l'axe vertical (paliers), ce qui n'est pas vérifiable sans annotation du parcours.

## 5. Cohérence des repères de l'accéléromètre et du gyroscope (Phase 2.3)

### 5.1 Méthode

Pour un vecteur fixe dans le repère terrestre, comme la gravité $\mathbf{G}$, ses coordonnées dans le repère du téléphone $\mathbf{g} = R^\top \mathbf{G}$ vérifient, avec $\dot{R} = R\,[\boldsymbol{\omega}]_\times$ :

$$\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g} .$$

Les 48 permutations signées $M$ des axes du gyroscope ($3! \times 2^3$) sont comparées en confrontant la dérivée observée de la gravité (différences centrées sur `total_acc` − `body_acc`) à la prédiction $-(M\boldsymbol{\omega}) \times \mathbf{g}$, la vitesse angulaire étant centrée par segment. Les deux membres sont filtrés par le même passe-bas idéal (0,3 ; 0,5 et 1 Hz), car la gravité n'est connue qu'en basse fréquence ; 50 mesures sont retirées aux extrémités. Le critère est la corrélation de Pearson, globale et par participant, sur 266 segments d'activités dynamiques (59,2 min).

### 5.2 Résultats

- La correspondance $(-x, -y, -z)$ est la meilleure pour les trois coupures ($r = 0{,}244$ ; $0{,}302$ ; $0{,}393$). À 0,5 Hz, elle est la meilleure pour 13 participants sur 16, et sa corrélation est positive pour les 16 (médiane 0,320 ; minimum 0,084 ; test du signe exact, $p = 3{,}1 \cdot 10^{-5}$).
- L'identité $(+x, +y, +z)$ est classée 48ᵉ sur 48 ($r = -0{,}302$) ; la deuxième correspondance est $(+x, -y, -z)$ ($r = 0{,}181$).
- La corrélation est maximale pour un décalage de 0 à 0,1 s ; la pente de régression vaut 0,167 (forme temporelle retrouvée, amplitude non reproduite). Sur le plus long segment dynamique (23 s), la composante $y$ atteint $r = 0{,}758$.

![Correspondances d'axes](../results/figures/phase2/sensor_axes_mappings.png)
![Exemple](../results/figures/phase2/sensor_axes_example.png)

### 5.3 Interprétation

- **Conclusion.** Les deux capteurs partagent le même ordre d'axes ; la vitesse angulaire suit une convention de signe opposée à la règle de la main droite dans le repère de l'accéléromètre (non documentée). Le prérequis de l'analyse des partitions à axes alignés (P02, P06, P10) est vérifié : un échange $a_i \leftrightarrow g_i$ regroupe bien une vitesse angulaire avec les deux axes d'accélération qu'elle fait varier.
- **Limites.** Comparaison restreinte aux variations lentes ; corrélations modestes ; signe de $\omega_x$ moins bien identifié, la gravité étant proche de l'axe x pendant la marche.

## 6. Dépendances entre variables et score de cohésion (Phase 2.4)

### 6.1 Méthodes

- **Pearson** $\rho_{ij} = \mathrm{Cov}(X_i, X_j) / (\sigma_i \sigma_j)$, mesure principale du protocole, sur les 711 040 mesures des fenêtres d'entraînement ; **Spearman** (Pearson des rangs).
- **Information mutuelle** $I(X_i; X_j) = \iint p(x, y) \ln \frac{p(x, y)}{p(x)\,p(y)}\,dx\,dy$, estimée par les $k = 3$ plus proches voisins sur 3 sous-échantillons de 20 000 mesures uniques (écart maximal entre estimations : 0,028 nats), comparée à la référence gaussienne $-\frac{1}{2} \ln(1 - \rho^2)$.
- **Loi de la covariance totale** : $\mathrm{Cov}(X_i, X_j) = \mathbb{E}[\mathrm{Cov}(X_i, X_j \mid W)] + \mathrm{Cov}(\mathbb{E}[X_i \mid W], \mathbb{E}[X_j \mid W])$ (intra-fenêtre et inter-fenêtres), identité vérifiée numériquement.
- **Score de cohésion** d'une partition $P = (V_1, V_2)$ : $S(P) = \sum_{\{i,j\} \subset V_1} d_{ij} + \sum_{\{i,j\} \subset V_2} d_{ij} = T - B(P)$, où $T$ est la dépendance totale des 15 paires et $B(P)$ celle des 9 paires réparties entre les vues ; $P_{stat} = \arg\max_P S(P)$.
- **Bootstrap par participant** : 2 000 tirages avec remise des 16 participants (graine 0), l'unité indépendante étant le participant.
- **Corrélations canoniques** entre les deux vues : valeurs singulières de $C_{11}^{-1/2} C_{12} C_{22}^{-1/2}$.

### 6.2 Résultats

- Pearson entre axes de l'accéléromètre : −0,72 ($a_x$–$a_y$), −0,56 ($a_x$–$a_z$), 0,58 ($a_y$–$a_z$) ; entre fenêtres : −0,80, −0,63, 0,62 ; à l'intérieur des fenêtres : −0,31, −0,19, 0,19. Entre axes du gyroscope : $|\rho| \le 0{,}22$. Entre capteurs : $|\rho| \le 0{,}08$.
- Information mutuelle : 1,05 à 1,17 nats entre axes de l'accéléromètre (référence gaussienne ≤ 0,36) ; 0,40 à 0,41 nats entre axes du gyroscope (≤ 0,03) ; 0,15 à 0,31 nats entre capteurs (≈ 0).

| Partition | P01 | P10 | P04 | P09 | P07 | P08 | P06 | P03 | P02 | P05 |
|---|---|---|---|---|---|---|---|---|---|---|
| $S(P)$, Pearson | **2,220** | 1,104 | 0,978 | 0,930 | 0,907 | 0,863 | 0,837 | 0,790 | 0,746 | 0,705 |

- $P_{stat}$ = P01 pour les cinq mesures (Pearson, Spearman, intra-fenêtre, inter-fenêtres, information mutuelle) et dans 100 % des tirages bootstrap ; intervalle à 95 % de $S(\text{P01})$ : [1,85 ; 2,58], disjoint de celui de P10 : [0,95 ; 1,24].
- Le classement des partitions mixtes est instable (rang de P02 : 5 à 10 ; P06 : 4 à 9 ; P10 : 2 à 3) et dépend de la mesure ($\tau$ de Kendall entre classements de 0,07 à 0,82). Les partitions à axes alignés n'occupent pas de position commune (P10 : 2ᵉ ; P06 : 7ᵉ ; P02 : 9ᵉ).
- Première corrélation canonique entre vues : 0,083 pour P01, contre 0,62 à 0,75 pour les partitions mixtes (intra-fenêtre : 0,182 contre 0,26 à 0,36).

![Matrices de dépendance](../results/figures/phase2/dependence_matrices.png)
![Scores de cohésion](../results/figures/phase2/cohesion_scores.png)

### 6.3 Interprétation et décision

- **Conclusion.** Le regroupement naturel par capteur est à la fois le plus cohésif et le moins redondant entre vues ; ce résultat est stable entre sous-ensembles de participants.
- **Observation.** Les variables sont fortement dépendantes de façon non linéaire, y compris entre capteurs. **Hypothèse :** modulation commune par l'activité (amplitudes simultanément grandes en mouvement et quasi nulles au repos).
- **Décision (protocole, sections 5.3, 5.5 et 12).** Liste des mesures figée avant tout entraînement : Pearson (principale) ; variantes Spearman, information mutuelle, Pearson intra- et inter-fenêtres ; indice de redondance $\rho_1$. $P_{stat}$ coïncidant avec P01, l'énoncé secondaire de H7 devient sans objet ; les comparaisons confirmatoires sur le test portent sur P01 et $P_{val}$ ; une corrélation exploratoire sur les 9 partitions mixtes est ajoutée.

## 7. Complémentarité discriminante des vues (Phase 2.5)

### 7.1 Méthode

Vingt-quatre descripteurs par fenêtre (moyenne, écart-type, $\log_{10}$ de la puissance entre 0,3 et 3 Hz et entre 3 et 20 Hz, pour chaque variable). Pour chacune des 15 paires d'activités et chaque vue : meilleur descripteur selon la séparabilité $\max(\mathrm{AUC}, 1 - \mathrm{AUC})$, où l'AUC est la probabilité qu'une fenêtre de la seconde activité ait une valeur plus grande qu'une fenêtre de la première. Séparabilité **groupée** (16 participants confondus) et **intra-participant** (médiane des AUC par participant) ; redondance = $|\rho_s|$ de Spearman entre les meilleurs descripteurs des deux vues ; comparaison par participant par un test du signe exact (exploratoire).

### 7.2 Résultats

| Paires d'activités | accéléromètre : groupé / intra | gyroscope : groupé / intra | redondance |
|---|---|---|---|
| statique / dynamique (9 paires) | ≥ 0,9995 | ≥ 0,9995 | 0,66 à 0,92 |
| SITTING–STANDING | 0,921 / 1,000 | 0,769 / 0,797 | 0,37 |
| SITTING–LAYING, STANDING–LAYING | 1,000 / 1,000 | 0,62–0,68 / 0,64–0,77 | 0,19 à 0,26 |
| WALKING–UPSTAIRS | 0,874 / 0,970 | 0,763 / 0,924 | 0,24 |
| WALKING–DOWNSTAIRS | 0,968 / 0,999 | 0,722 / 0,839 | 0,61 |
| UPSTAIRS–DOWNSTAIRS | 0,920 / 0,992 | 0,834 / 0,950 | 0,68 |

L'accéléromètre fait mieux que le gyroscope pour 16 participants sur 16 (WALKING–DOWNSTAIRS, SITTING–LAYING, STANDING–LAYING ; $p = 3{,}1 \cdot 10^{-5}$), 14 sur 16 (UPSTAIRS–DOWNSTAIRS ; $p = 0{,}0042$), 13 sur 16 (SITTING–STANDING ; $p = 0{,}021$) et 12 sur 16 (WALKING–UPSTAIRS ; $p = 0{,}077$). Avec une correction de Bonferroni sur les 6 paires testables (seuil 0,0083), quatre différences restent nettes.

![Séparabilité par paire](../results/figures/phase2/view_separability_by_pair.png)

### 7.3 Interprétation

- **Observation.** Avec des descripteurs simples, l'accéléromètre est au moins aussi discriminant que le gyroscope pour les 15 paires, avec un avantage marqué pour les postures.
- **Observation.** La séparabilité intra-participant dépasse systématiquement la séparabilité groupée (SITTING–STANDING : 0,92 contre 1,00) : la variabilité entre participants est la principale source de difficulté.
- **Hypothèse.** Le gyroscope, informatif et peu redondant avec l'accéléromètre pour WALKING–UPSTAIRS et SITTING–STANDING, pourrait apporter un gain de fusion surtout sur ces paires.

## 8. Apports pour les questions de recherche

Constats descriptifs et hypothèses précisées ; les énoncés du protocole sont inchangés et seront testés par les expériences.

| Question | Apport de la Phase 2 |
|---|---|
| RQ1 | Avantage descriptif de l'accéléromètre, marqué sur les postures (orientation de la gravité) : H1 plausible. |
| RQ2 | Vues linéairement peu redondantes ($\rho_1 = 0{,}083$ pour P01), d'informations de nature différente (niveau / dynamique) et d'échelles de temps différentes (pas / cycle) ; dépendance non linéaire partielle entre capteurs. Gain de fusion le plus plausible pour WALKING–UPSTAIRS et SITTING–STANDING. |
| RQ3 | Motifs périodiques de 28 à 57 mesures : ordre de grandeur pour le champ réceptif du CNN 1D et la mémoire du LSTM. |
| RQ4 | Hétérogénéité des vues (formes de distribution, spectres, niveaux) : argument a priori en faveur de la fusion intermédiaire (H4). |
| RQ5 | Aucun apport direct (aucun coût mesuré). |
| RQ6 | Standardisation indispensable pour les vues mixtes (niveaux de 0,81 *g* et ≈ 0) ; les partitions mixtes créent de la redondance entre vues ; partitions à axes alignés physiquement valides, sans position particulière selon $S(P)$. |
| RQ7 | $P_{stat}$ = P01, de façon robuste ; classement des partitions mixtes instable ; la corrélation de rang de H7 sera dominée par la position de P01. |

## 9. Limites

- 16 participants, un seul modèle de téléphone, un seul emplacement, protocole en laboratoire ; signaux déjà filtrés et segmentés par les auteurs du dataset.
- Analyses exploratoires avec comparaisons multiples ; tests au niveau des participants, de puissance limitée.
- Gravité estimée par filtrage (sections 4.3 et 5) ; information mutuelle estimée sur des sous-échantillons ; mesures de dépendance par paires.
- Descripteurs simples considérés un par un, choisis sur les données de la comparaison ; aucune évaluation sur des participants inconnus.
- Le notebook `01` (Phase 1) a porté sur les 21 participants du train officiel, futurs participants de validation compris ; les décisions qu'il a inspirées sont génériques et physiquement motivées.

## 10. Implications pour les phases suivantes

**Phase 3 (décisions à y prendre) :** standardisation par variable avec la moyenne et l'écart-type des 16 participants d'entraînement, plutôt qu'une normalisation par l'IQR ; pas de centrage par fenêtre (perte de l'information d'orientation) ; pas d'écrêtage par défaut des valeurs extrêmes du gyroscope ; respect de la convention de signe du gyroscope pour toute transformation physique des signaux (augmentation par rotation, par exemple) ; utilisation du découpage figé (`VALIDATION_SUBJECTS`).

**Phases 6 à 10 :** dimensionner les architectures pour des motifs de 28 à 57 mesures ; analyser le F1 par classe en distinguant postures et activités dynamiques ; pour la VGS, rapporter la corrélation de Spearman de H7 sur les 10 partitions et, à titre exploratoire, sur les 9 partitions mixtes.

## 11. Reproductibilité et traçabilité

- **Notebooks :** `notebooks/02_distributions_and_subjects.ipynb` à `notebooks/06_view_complementarity.ipynb`, exécutables de haut en bas avec le kernel du projet ; sorties enregistrées identiques à une réexécution complète, figures identiques octet par octet.
- **Code testé :** `src/multiview_har/` (`splits`, `windows`, `stats`, `spectral`, `kinematics`, `partitions`, `dependence`, `descriptors`) ; 66 tests réussis.
- **Résultats :** 19 tables (`results/tables/phase2/`) et 11 figures (`results/figures/phase2/`).
- **Décisions :** `docs/protocol.md` (sections 3, 4, 5.3, 5.5 et 12) et `docs/experiment_log.md` (entrées Phase 2.0 à 2.6).
