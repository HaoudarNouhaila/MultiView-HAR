# MultiView-HAR

**Multi-view deep learning on inertial time series for human activity recognition (UCI HAR).**

The project studies how two synchronized inertial sensors of a waist-mounted smartphone — an accelerometer and a gyroscope — should be combined to recognize the activity of people never seen during training. It compares 1D CNN and LSTM encoders, three fusion strategies (early, intermediate, late) and a **Variable Grouping Study (VGS)**: the 10 possible ways of splitting the six inertial variables into two views of three, including a grouping chosen from statistical dependencies alone.

> **Status (2026-12-02).** Phases 1 to 10 are complete: data analysis, preprocessing, PyTorch pipeline, baseline **B01** and the GPU campaign of the deep-learning experiments (196 trainings and 6 late fusions, all verified). All results below are **validation** results. The plan of the final evaluation is frozen (protocol, section 9.1); **the official test set has not been evaluated yet** (Phase 11), so no hypothesis H1–H6 is considered tested.

| Phase | Content | Status |
|---|---|---|
| 1–4 | Data audit, exploratory analysis, preprocessing, PyTorch pipeline (validated on CPU and on a Colab T4 GPU) | done |
| 5 | Baseline B01 (statistical features + logistic regression / random forest) | done — validation results below |
| 6–10 | CNN / LSTM mono-view models, early, intermediate and late fusion, Variable Grouping Study | done — validation results below |
| 11 | Single evaluation on the official test set, statistical comparisons | plan frozen; evaluation pending |
| 12–13 | Analysis of the research questions, final documentation | not started |

## Research problem

How should two heterogeneous, synchronized inertial sources be combined to recognize the activity of **unseen participants** from 2.56-second windows? At which level of the model should they be combined, and at what cost? More generally, does the way the variables are **distributed between the views** of a multi-view model influence its performance, and can this distribution be chosen from the statistical relations between variables, without training any model?

Each example *i* is a pair of views $X_i^{acc}, X_i^{gyro} \in \mathbb{R}^{128 \times 3}$, an activity label $y_i$ (6 classes) and a participant identifier $s_i$. The goal is a classifier $f(X^{acc}, X^{gyro}) \rightarrow \hat{y}$ that maximizes the **macro-F1** on participants absent from training.

| | Research question |
|---|---|
| RQ1 | Which sensor carries the most discriminative information? |
| RQ2 | Does fusing accelerometer and gyroscope improve over single-view models? |
| RQ3 | Which architecture suits these time series better: 1D CNN or LSTM? |
| RQ4 | Which fusion strategy is the most effective: early, intermediate or late? |
| RQ5 | What are the trade-offs between predictive performance, complexity and computational cost? |
| RQ6 | How does the distribution of the variables between views influence classification performance? |
| RQ7 | Can statistical relations between variables identify better-performing groupings? |

Each question has a pre-registered hypothesis (H1–H7) with the experiments that test it and what would contradict it: [docs/protocol.md](docs/protocol.md), section 3.

## Data and evaluation protocol

- **Dataset:** [UCI Human Activity Recognition Using Smartphones](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones) — 30 participants, 6 activities (walking, walking upstairs, walking downstairs, sitting, standing, laying), 50 Hz signals already filtered and segmented by the dataset authors into windows of 128 samples (2.56 s) with 50 % overlap; 7,352 training and 2,947 test windows.
- **Inputs:** only the *Inertial Signals* files, not the 561 pre-computed features.

  | View | Variables | Unit | Shape |
  |---|---|---|---|
  | Accelerometer | `total_acc_x`, `total_acc_y`, `total_acc_z` ($a_x, a_y, a_z$) | g | (N, 128, 3) |
  | Gyroscope | `body_gyro_x`, `body_gyro_y`, `body_gyro_z` ($g_x, g_y, g_z$) | rad/s | (N, 128, 3) |

- **Subject-wise split:** the 21 participants of the official training set are divided into 16 training and 5 validation participants (8, 14, 21, 25, 27), with a selection rule fixed before any analysis ([`splits.py`](src/multiview_har/splits.py)). The 9 official test participants are never used for any choice. Windows are never split at random: with 50 % overlap, consecutive windows share half of their samples.
- **No leakage:** every statistic that drives a modeling decision (standardization, dependence measures, cohesion scores) is computed on the 16 training participants only; standardization is a per-variable z-score fitted on them ([`configs/standardization.json`](configs/standardization.json)).
- **Selection and metric:** models, hyperparameters, epochs and fusion weights are selected on the validation macro-F1. No difference is called significant without an appropriate statistical test; the comparison method (for instance paired by test participant) is fixed before the test results are examined.

```mermaid
flowchart TB
    A["UCI HAR Inertial Signals<br/>10,299 windows of 128 samples"] --> B["Subject-wise split<br/>16 train · 5 validation · 9 test"]
    B --> E["B01 baseline<br/>82 statistical features<br/>logistic regression / random forest"]
    B --> C["Per-variable z-score<br/>fitted on the 16 training participants"]
    C --> F["CNN / LSTM models<br/>mono-view · early · intermediate · late · VGS"]
    E --> G["Selection on the<br/>validation macro-F1"]
    F --> G
    G --> H["Official test set<br/>evaluated once (Phase 11)"]
```

## Models

### Encoders

| | 1D CNN — input `(B, C, 128)` | LSTM — input `(B, 128, C)` |
|---|---|---|
| Encoder | 3 × [Conv1d (kernel 7, 64 channels) → BatchNorm → ReLU → MaxPool(2)] → `(B, 64, 16)` | 2-layer LSTM, 64 units, dropout 0.2 → `(B, 128, 64)` |
| Vector summary | average over time → `(B, 64)` | last time step → `(B, 64)` |
| Classifier | Dropout 0.3 → Linear(·, 6) | Dropout 0.3 → Linear(·, 6) |

One output step of the CNN encoder sees 50 samples (1 s), about one gait cycle (1.10–1.19 s measured in Phase 2). Code: [`models.py`](src/multiview_har/models.py).

### Fusion strategies (Phases 6–9)

```mermaid
flowchart TB
    subgraph MONO["Mono-view · E01, E02 (CNN) · E03, E04 (LSTM)"]
        direction LR
        m_in["acc or gyro<br/>128 × 3"] --> m_enc["encoder"] --> m_head["classifier"]
    end
    subgraph EARLY["Early fusion · E05 (CNN) · E06 (LSTM)"]
        direction LR
        e_acc["acc<br/>128 × 3"] --> e_cat["concatenate channels<br/>128 × 6"]
        e_gyr["gyro<br/>128 × 3"] --> e_cat
        e_cat --> e_enc["encoder"] --> e_head["classifier"]
    end
    subgraph INTER["Intermediate fusion · E07 (CNN) · E08 (LSTM)"]
        direction LR
        i_acc["acc"] --> i_ea["encoder A"] --> i_cat["concatenate vectors<br/>64 + 64"]
        i_gyr["gyro"] --> i_eg["encoder G"] --> i_cat
        i_cat --> i_head["classifier"]
    end
    subgraph LATE["Late fusion · E09 (E01 + E02) · E10 (E03 + E04)"]
        direction LR
        l_acc["acc"] --> l_ma["mono-view model"] --> l_avg["w · p_acc<br/>+ (1 − w) · p_gyro<br/>w chosen on validation"]
        l_gyr["gyro"] --> l_mg["mono-view model"] --> l_avg
    end
    MONO ~~~ EARLY ~~~ INTER ~~~ LATE
```

### Variable Grouping Study (Phase 10)

The six variables can be split into two views of three in $\binom{6}{3} / 2 = 10$ ways: the natural grouping by sensor (P01) and nine mixed partitions, each obtained by swapping one accelerometer axis with one gyroscope axis. All partitions are trained with the **same** architecture, so the number of parameters is identical for the 10 partitions (verified by a test): any difference comes from the grouping or from training randomness, not from capacity.

```mermaid
flowchart TB
    X["6 variables: a_x, a_y, a_z, g_x, g_y, g_z"] --> P(["partition P01 … P10<br/>two views of 3 variables"])
    P --> V1["view 1 · 128 × 3"]
    P --> V2["view 2 · 128 × 3"]
    V1 --> E1["specific encoder E1<br/>sequence T' × 64"]
    V2 --> E2["specific encoder E2<br/>sequence T' × 64"]
    E1 --> CAT["concatenate channels · T' × 128"]
    E2 --> CAT
    CAT --> S["shared encoder S · vector of 64"]
    S --> C["classifier · 6 logits"]
```

- **VGS-CNN:** E1, E2 = CNN encoders (`T' = 16`); S = Conv1d (128 → 64, kernel 3) → BatchNorm → ReLU → average over time.
- **VGS-LSTM:** E1, E2 = 1-layer LSTMs (`T' = 128`); S = 1-layer LSTM (64 units) → last time step.

**Statistically guided grouping (RQ7).** The cohesion score of a partition $P = (V_1, V_2)$ sums the absolute Pearson correlations of the variable pairs inside each view, computed on the 16 training participants before any training:

```math
S(P) = \sum_{\{i,j\} \subset V_1} |\rho_{ij}| + \sum_{\{i,j\} \subset V_2} |\rho_{ij}|
```

Values obtained in Phase 2.4 ([notebook 05](notebooks/05_variable_dependencies.ipynb)):

| Partition | View 1 | View 2 | Type | $S(P)$ | 95 % participant-bootstrap interval |
|---|---|---|---|---|---|
| P01 | $a_x, a_y, a_z$ | $g_x, g_y, g_z$ | natural (by sensor) | 2.220 | [1.847, 2.576] |
| P02 | $a_y, a_z, g_x$ | $a_x, g_y, g_z$ | mixed, aligned axes | 0.746 | [0.564, 0.940] |
| P03 | $a_y, a_z, g_y$ | $a_x, g_x, g_z$ | mixed | 0.790 | [0.607, 0.953] |
| P04 | $a_y, a_z, g_z$ | $a_x, g_x, g_y$ | mixed | 0.978 | [0.793, 1.156] |
| P05 | $a_x, a_z, g_x$ | $a_y, g_y, g_z$ | mixed | 0.705 | [0.532, 0.871] |
| P06 | $a_x, a_z, g_y$ | $a_y, g_x, g_z$ | mixed, aligned axes | 0.837 | [0.615, 1.016] |
| P07 | $a_x, a_z, g_z$ | $a_y, g_x, g_y$ | mixed | 0.907 | [0.669, 1.091] |
| P08 | $a_x, a_y, g_x$ | $a_z, g_y, g_z$ | mixed | 0.863 | [0.754, 0.960] |
| P09 | $a_x, a_y, g_y$ | $a_z, g_x, g_z$ | mixed | 0.930 | [0.828, 1.025] |
| P10 | $a_x, a_y, g_z$ | $a_z, g_x, g_y$ | mixed, aligned axes | 1.104 | [0.948, 1.240] |

The most cohesive partition is the natural one (P01), in 100 % of 2,000 participant-bootstrap draws; the ranking of the nine mixed partitions is unstable. The pre-registered analysis (protocol, section 5.5) compares the variability between partitions with the variability between seeds (H6) and correlates $S(P)$ with the mean validation macro-F1 of the 10 partitions (Spearman, H7). The "aligned axes" partitions group one angular velocity with the two acceleration axes it rotates ($\dot{\mathbf{g}} = -\boldsymbol{\omega} \times \mathbf{g}$, checked on the data in Phase 2.3); they are compared with the other mixed partitions as an exploratory analysis.

### Training protocol and experiment inventory

The same procedure applies to every trained experiment, VGS partitions included: AdamW, batch size 64, at most 60 epochs, early stopping on the validation macro-F1 (patience 10), gradient clipping at 1.0; a search over 4 configurations (learning rate ∈ {1e-3, 3e-4} × weight decay ∈ {1e-4, 1e-2}, seed 100), then 3 runs of the selected configuration (seeds 0, 1, 2). For a given seed, all VGS partitions of one architecture start from the same initial weights and see the same batches (paired design). Late fusion is not trained: its weight w ∈ {0, 0.05, …, 1} is chosen on the validation set.

| Phase | Experiments | Trainable parameters | Trainings |
|---|---|---|---|
| 6 — mono-view | E01 / E02 (CNN, acc / gyro), E03 / E04 (LSTM, acc / gyro) | 59,654 (CNN), 51,334 (LSTM) | 28 |
| 7 — early fusion | E05 (CNN), E06 (LSTM) | 60,998, 52,102 | 14 |
| 8 — intermediate fusion | E07 (CNN), E08 (LSTM) | 119,302, 102,662 | 14 |
| 9 — late fusion | E09 (E01 + E02), E10 (E03 + E04) | sum of the two components | none |
| 10 — VGS | VGS-CNN-P01…P10, VGS-LSTM-P01…P10 | 143,686 (CNN), 85,382 (LSTM) | 140 |
| | | **Total** | **196** |

Details: [docs/training_campaign.md](docs/training_campaign.md); registry: [`experiments.py`](src/multiview_har/experiments.py); campaign engine (ordering, resumption, progress, cost estimate): [`campaign.py`](src/multiview_har/campaign.py).

## Results so far

### Exploratory analysis (Phase 2, training participants only)

Descriptive findings that motivated the hypotheses; they do not replace the experiments ([report](docs/phase2_report.md), in French).

- The accelerometer is informative mainly through its **level** (gravity orientation: 44–74 % of its variance explained by the activity), the gyroscope through its **within-window dynamics** (79–98 % of its variance).
- Step period ≈ 0.56–0.60 s and gait cycle ≈ 1.10–1.19 s; the documented filters (20 Hz low-pass, gravity separation at 0.3 Hz) are confirmed on the signals.
- Accelerometer and gyroscope axes share the same order, with an inverted rotation sign convention (best of 48 signed axis permutations for 13 of 16 participants).
- Variability **between participants** is the main difficulty, notably for sitting vs standing.

### Baseline B01 (Phase 5, validation set)

82 statistical features per window, computed in physical units (12 per variable — moments, quantiles, band powers, dominant frequency — plus within-sensor correlations and signal norms); logistic regression (5 values of C) and random forest (6 configurations × 3 seeds, 500 trees), selected on the validation macro-F1 ([report](docs/phase5_report.md), [notebook 10](notebooks/10_baselines.ipynb)).

| Model | Features | Validation macro-F1 |
|---|---|---|
| **B01 — logistic regression, C = 0.1** | accelerometer + gyroscope (82) | **0.9069** |
| Random forest, max_features = √p, min_samples_leaf = 20 | accelerometer + gyroscope (82) | 0.8434 ± 0.0019 (3 seeds) |
| Logistic regression, C = 0.1 *(exploratory)* | accelerometer only (41) | 0.8690 |
| Logistic regression, C = 100 *(exploratory)* | gyroscope only (41) | 0.8077 |

- B01: accuracy 0.9137; F1 per activity 0.83 (walking), 0.85 (upstairs), 0.88 (downstairs), 0.94 (sitting), 0.95 (standing), 1.00 (laying); macro-F1 per validation participant from 0.70 (participant 14) to 0.99.
- Grouped permutation importance: shuffling the accelerometer features lowers the macro-F1 by 0.63, the gyroscope features by 0.24.
- Cost (local CPU, Intel Core i5-1135G7): fit 0.21 s, prediction 0.0011 ms per window, 498 parameters. These CPU timings are not compared with GPU timings of the neural networks; costs are compared on common hardware in Phase 11.

<p align="center">
  <img src="results/figures/phase5/b01_confusion_validation.png" alt="Row-normalized validation confusion matrix of B01" width="48%">
  <img src="results/figures/phase5/b01_sensor_variants_f1_per_class.png" alt="Validation F1 per activity for the three feature sets" width="50%">
</p>

The main confusions are between the three walking activities; static postures are well separated. These observations are **consistent with** H1 (accelerometer more discriminative) and H2 (benefit of fusion) but do not test them: the hypotheses are tested by the deep-learning experiments, and with 5 validation participants no significance is claimed.

### Deep-learning experiments (Phases 6–10, validation set)

196 trainings on a Tesla T4 (commit `b58a628`), all checked: configurations, seeds, selected hyperparameters, early stopping, metrics and late-fusion weights recomputed from the run files ([report](docs/phase6_10_report.md), in French). Validation macro-F1, mean ± standard deviation over 3 seeds (5 validation participants):

| | Accelerometer | Gyroscope | Early fusion | Intermediate fusion | Late fusion | VGS, P01 | VGS, best partition |
|---|---|---|---|---|---|---|---|
| **CNN** | 0.922 ± 0.001 (E01) | 0.823 ± 0.015 (E02) | 0.913 ± 0.013 (E05) | 0.930 ± 0.005 (E07) | 0.930 ± 0.002 (E09) | 0.932 ± 0.003 | 0.936 ± 0.018 (P04) |
| **LSTM** | 0.857 ± 0.037 (E03) | 0.566 ± 0.030 (E04) | 0.903 ± 0.009 (E06) | 0.906 ± 0.003 (E08) | 0.899 ± 0.010 (E10) | 0.912 ± 0.008 | 0.913 ± 0.005 (P02) |

B01: 0.907. Observations on the validation set, not yet tested statistically:

- The accelerometer is far more informative than the gyroscope, whose errors concentrate on static postures (F1 of *sitting* 0.04 and of *laying* 0.28 for the gyroscope LSTM): without gravity, the gyroscope does not encode orientation.
- The CNN scores higher than the LSTM in every pairing; across the VGS partitions, its scores also vary less between seeds (mean standard deviation 0.006 vs 0.017). All CNN models except the gyroscope-only one exceed B01.
- Fusion gains are small for the CNN (+0.008 for the best fusion over the accelerometer alone) and larger for the LSTM (+0.04 to +0.05).
- **Variable Grouping Study:** the 10 partition means lie within 0.016 for the CNN (their standard deviation, 0.005, is below the mean spread between seeds, 0.006) and within 0.06 for the LSTM; the natural grouping P01 ranks 3rd (CNN) and 2nd (LSTM).
- **H7, pre-registered on the validation set:** the Spearman correlation between the cohesion score S(P) and the mean validation macro-F1 is ρ = 0.61 (exact p = 0.067) for VGS-CNN and ρ = −0.21 (p = 0.56) for VGS-LSTM. There is no significant association, and the sign differs between architectures: in this study, statistical cohesion does not identify the best-performing groupings.
- Participant 14 is the hardest validation participant for every model (mean macro-F1 0.70, against 0.88 to 0.98 for the others).

<p align="center">
  <img src="results/figures/phase6_10/validation_macro_f1_experiments.png" alt="Validation macro-F1 of E01 to E10 per seed, with B01 as reference" width="49%">
  <img src="results/figures/phase6_10/vgs_partitions_validation.png" alt="Validation macro-F1 of the 10 partitions and relation with the cohesion score" width="49%">
</p>

**Final evaluation (Phase 11).** All choices — checkpoints, late-fusion weights, best mono-view and fusion models, best partition $P_{val}$ (P04 for VGS-CNN, P02 for VGS-LSTM) — were frozen on the validation set ([`frozen_selection.json`](results/tables/phase11/frozen_selection.json)) together with the statistical plan before any access to the test set: paired exact Wilcoxon tests over the 9 test participants, Holm correction within each hypothesis family, Friedman test for H6. Because the free Colab GPU quota was exhausted, the evaluation runs on a local CPU with the same checkpoints and decisions; this adaptation was documented before any access to the test set (protocol, section 9.1): each checkpoint must reproduce its validation predictions on the CPU, and inference costs of all models are measured on that same CPU. The GPU inference measurement is deferred to an optional session. Test results will be added once the evaluation has run.

## Reproducing the experiments

Tested environments: Windows 11, Python 3.12, CPU (development, tests, B01); Google Colab, Python 3.13, Tesla T4 (training).

```bash
git clone https://github.com/HaoudarNouhaila/MultiView-HAR.git
cd MultiView-HAR
python -m venv .venv
# activate: .venv\Scripts\activate (Windows) or source .venv/bin/activate (Linux, macOS)
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
python -c "from multiview_har.data import download_uci_har; download_uci_har()"  # official archive, SHA-256 checked
python -m multiview_har.preprocessing   # standardized arrays, checked against results/tables/phase3/processed_arrays.csv
python -m pytest                        # CUDA tests are skipped without a GPU
```

- **Exploratory analysis and baseline:** notebooks `02`–`07` and `10` regenerate the figures and tables of `results/`, e.g. `python -m jupyter nbconvert --to notebook --execute --inplace notebooks/10_baselines.ipynb`.
- **GPU campaign (Google Colab):** open [`notebooks/11_training_campaign_colab.ipynb`](notebooks/11_training_campaign_colab.ipynb) on a T4 runtime and run all cells. Results and checkpoints are saved to Google Drive; completed runs are never recomputed and an interrupted session resumes where it stopped. Do **not** install `requirements.txt` on Colab (it would replace the CUDA build of PyTorch).
- **Partial results during the campaign:** in a second Colab session, [`notebooks/12_export_partial_results_colab.ipynb`](notebooks/12_export_partial_results_colab.ipynb) zips the light result files from Google Drive (no checkpoint, no repository access needed). Locally:

  ```bash
  python -m multiview_har.campaign_report results/runs/campaign_results_partial.zip
  ```

  It rebuilds the progress, status and summary tables, the search results, the validation F1 per activity and a figure of the validation macro-F1 per experiment with B01 as reference, in `results/runs/campaign_report/`. The report is labelled **PARTIAL** while runs are pending, reads validation results only and runs no statistical test. A Google Drive folder download (zip) or a synchronized Drive folder is accepted as well.
- **Verification and analysis of the complete campaign (validation):** `python -m multiview_har.campaign_analysis results/runs/campaign_results_partial.zip` checks every run and writes `results/tables/phase6_10/`, `results/figures/phase6_10/` and the frozen decisions of Phase 11.
- **Final evaluation (Phase 11, local CPU):** download the `campaign` folder from Google Drive (zip), then `python -m multiview_har.final_evaluation --campaign results/runs/<downloaded zip>` reloads the main-run checkpoints, checks them on the validation set, evaluates the test set once and measures inference costs; `python -m multiview_har.final_analysis results/runs/phase11.zip` runs the pre-registered statistical analysis. Optional GPU inference timings: [`notebooks/14_gpu_inference_costs_colab.ipynb`](notebooks/14_gpu_inference_costs_colab.ipynb) (no label, no metric).

## Repository structure

```
MultiView-HAR/
├── configs/standardization.json   # standardization parameters (fitted on the 16 training participants)
├── data/                          # raw and processed data (not versioned, downloaded by the code)
├── docs/                          # protocol, chronological log, phase reports (French)
├── notebooks/                     # 01–10 data analysis, preprocessing, pipeline checks, baseline; 11, 12, 14 Colab
├── results/
│   ├── figures/, tables/          # versioned results (Phases 2, 3, 5, 6–10; frozen decisions of Phase 11)
│   └── runs/                      # per-run outputs and campaign exports (not versioned)
├── src/multiview_har/             # package: data, splits, preprocessing, features, models, training, campaign
├── tests/                         # pytest suite (data integrity, leakage checks, models, campaign)
├── LICENSE                        # MIT License (original code)
├── pyproject.toml
├── requirements.txt               # pinned to the Colab versions
└── requirements-dev.txt           # local tools (JupyterLab, pytest)
```

## Documentation

Detailed documentation is written in French.

| Document | Content |
|---|---|
| [docs/protocol.md](docs/protocol.md) | Problem, hypotheses H1–H7, split, VGS design, experiments, statistical analysis, threats to validity |
| [docs/experiment_log.md](docs/experiment_log.md) | Chronological log of decisions and results |
| [docs/phase2_report.md](docs/phase2_report.md) | Exploratory analysis |
| [docs/phase3_report.md](docs/phase3_report.md) | Preprocessing and leakage checks |
| [docs/phase4_report.md](docs/phase4_report.md) | PyTorch pipeline, CPU / GPU validation |
| [docs/phase5_report.md](docs/phase5_report.md) | Baseline B01 |
| [docs/training_campaign.md](docs/training_campaign.md) | Inventory and execution of the GPU campaign |
| [docs/phase6_10_report.md](docs/phase6_10_report.md) | Campaign verification and validation results of Phases 6–10 |

## Limitations

- 30 participants of a single laboratory protocol, one smartphone model worn at the waist: results do not transfer as such to other devices, placements or populations.
- 5 validation participants: validation scores vary strongly between participants (0.70 to 0.99 for B01), so small differences between models are not interpretable without the planned participant-level statistical analysis.
- The same validation set serves for early stopping, hyperparameter selection and late-fusion weights; the official test set gives the unbiased estimate, once, at the end of the campaign.

## Data license and citation

The dataset is **not redistributed** here: `download_uci_har()` downloads it from the UCI Machine Learning Repository and verifies its SHA-256 checksums. The UCI page distributes the dataset under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license; the README shipped with the dataset states that it is distributed as-is, that commercial use is prohibited and that publications using it must cite [1]. This project is non-commercial research and cites both references:

1. D. Anguita, A. Ghio, L. Oneto, X. Parra and J. L. Reyes-Ortiz. *A Public Domain Dataset for Human Activity Recognition Using Smartphones.* 21st European Symposium on Artificial Neural Networks, Computational Intelligence and Machine Learning (ESANN 2013), Bruges, Belgium, 24–26 April 2013.
2. J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto and X. Parra. *Human Activity Recognition Using Smartphones* [Dataset]. UCI Machine Learning Repository, 2013. https://doi.org/10.24432/C54S4K

## Dependencies

| Package | Version | License |
|---|---|---|
| NumPy | 2.4.6 | BSD-3-Clause |
| pandas | 2.2.3 | BSD-3-Clause |
| scikit-learn | 1.6.1 | BSD-3-Clause |
| Matplotlib | 3.10.0 | Matplotlib License (PSF-based) |
| PyTorch | 2.14.1 | BSD-3-Clause (bundled components under their own licenses) |
| JupyterLab, ipykernel (development) | 4.6.6, 7.4.0 | BSD-3-Clause |
| pytest (development) | 9.2.0 | MIT |


