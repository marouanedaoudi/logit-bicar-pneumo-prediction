<div align="center">

# Predicting Pneumonia in Patients with Severe Acidaemia

**Variable selection and comparison of six statistical learning models on the BICAR-ICU trial**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-4051B5)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Marouane Daoudi · Chams-Eddine Bouaziz · Lucas Dupuy<br>
MSc Statistics & Data Science (SSD), Université de Montpellier

📄 **[Read the poster (PDF)](poster.pdf)**

</div>

---

## Table of contents

- [Overview](#overview)
- [Data](#data)
- [Methods](#methods)
- [Results](#results)
- [Conclusion](#conclusion)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Acknowledgements](#acknowledgements)
- [License](#license)

## Overview

In intensive care, hospital-acquired pneumonia prolongs length of stay and worsens prognosis.
The randomised controlled trial **BICAR-ICU** compared sodium bicarbonate with no treatment in
patients with severe metabolic acidaemia (pH ≤ 7.20).

> **Research question.** Can patient characteristics at admission, together with the treatment arm,
> predict the onset of pneumonia within 28 days?
>
> **Hypothesis.** The admission profile predicts pneumonia better than chance; the effect of
> sodium bicarbonate is tested along the way.

## Data

| | |
|---|---|
| Patients in the trial | **400** |
| Patients analysed | **399** (1 excluded: PaO₂/FiO₂ ratio recorded as 0) |
| Pneumonia within 28 days | **106 (26.6 %)** vs 293 without (73.4 %) |
| Predictors | **35 variables measured at admission** (37 model terms after encoding) |

The predictors cover six groups: treatment arm (1), demographics (3), admission (6),
medical history (12), biology (7) and SOFA organ-failure scores (6).
Follow-up measurements (day 1 to day 28) are **excluded** from the predictors, as they would leak
the outcome.

A full data-quality audit (missing values, physiologically impossible or inconsistent values) is
documented in [`audit_donnees.md`](audit_donnees.md).

> [!IMPORTANT]
> **The BICAR-ICU trial data are confidential and are not shared in this repository**, at the request of our supervisors.

### Exploratory analysis — FAMD

A Factor Analysis of Mixed Data (FAMD) describes patient profiles at admission before any modelling.

<p align="center">
  <img src="figures/01_afdm_cercle_correlations.png" width="48%" alt="FAMD correlation circle">
  <img src="figures/02_afdm_biplot.png" width="48%" alt="FAMD biplot">
</p>

## Methods

Six models are compared, all predicting pneumonia from the admission variables:

| Family | Model | Terms used |
|---|---|---|
| Logistic regression | Full logistic regression | 37 |
| | Stepwise AIC logistic regression (forward and backward) | 9 |
| | Ridge logistic regression on the AIC-selected terms | 9 |
| | LASSO logistic regression (selection by penalty) | 11 |
| Partial least squares | PLS discriminant analysis (PLS-DA, 1 component) | 37 |
| Ensemble | Random forest (100 trees) | 37 |

**A single evaluation protocol for every model.**

- **Stratified 5-fold cross-validation**: each patient is predicted by a model that never saw them
  (*out-of-fold* predictions). AIC selection and penalty tuning are re-run inside each fold.
- **Metrics**: ROC curve, AUC, accuracy, precision, recall and F1 score at a 0.5 threshold,
  with **95 % bootstrap confidence intervals** (1,000 resamples of patients).
- **Model comparison**: AUC differences tested with a **paired bootstrap** on the same patients.

<p align="center">
  <img src="figures/04_parcours_selection_aic.png" width="80%" alt="Stepwise AIC selection path">
  <br><em>Stepwise selection path: forward (left) and backward (right) both converge to the same 9-term model (AIC = 431.88).</em>
</p>

<p align="center">
  <img src="figures/05_validation_penalisation_ridge_lasso.png" width="80%" alt="Ridge and LASSO penalty tuning">
  <br><em>Penalty tuning (λ = 1/C) by inner 5-fold cross-validation on the log loss; λ = 10 is retained for all three models.</em>
</p>

## Results

### 1. Nine predictors selected — sodium bicarbonate is never one of them

Forward and backward AIC selection retain **the same 9 terms**. The LASSO keeps these and adds two
terms whose odds ratios are close to 1.

| Predictor (at admission) | Adjusted OR [95 % CI] | Random forest rank |
|---|---|:---:|
| Chronic respiratory insufficiency | 4.0 [1.1 – 15] | 11 |
| Invasive mechanical ventilation | 3.6 [1.6 – 8.3] | 2 |
| Alcohol abuse | 2.0 [1.2 – 3.4] | 16 |
| Acute kidney injury (AKIN ≥ 2) | 1.8 [1.1 – 2.8] | 4 |
| Sepsis | 1.6 [0.99 – 2.7] | 31 |
| Respiratory SOFA (+1 point) | 1.5 [1.0 – 2.4] | 14 |
| Haematological SOFA (+1 point) | 1.3 [0.95 – 1.9] | 3 |
| Serum lactate (+1 mmol/L) | 1.2 [1.1 – 1.3] | **1** |
| Chronic hypertension | 0.60 [0.37 – 0.97] | 10 |
| *Sodium bicarbonate (treatment arm)* | *0.75 [0.43 – 1.3] — not selected* | *26* |

<p align="center">
  <img src="figures/10_or_comparatif_forward_classique_ridge_lasso.png" width="100%" alt="Adjusted odds ratios: forward AIC, Ridge and LASSO">
  <br><em>Adjusted odds ratios of the forward AIC, Ridge and LASSO models (log scale).</em>
</p>

<p align="center">
  <img src="figures/15_foret_importance_permutation.png" width="70%" alt="Random forest permutation importance">
  <br><em>Random forest: permutation importance (AUC loss when a variable is shuffled).</em>
</p>

### 2. Six models, one modest performance

<p align="center">
  <img src="figures/16_roc_comparatif_forward.png" width="48%" alt="ROC curves, forward AIC">
  <img src="figures/17_roc_comparatif_backward.png" width="48%" alt="ROC curves, backward AIC">
  <br><em>Out-of-fold ROC curves (left: forward AIC models; right: backward AIC models).</em>
</p>

| Model | Terms | AUC | Accuracy | Precision | Recall | F1 |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Full logistic | 37 | 0.601 | 0.699 | 0.375 | **0.198** | **0.259** |
| Forward AIC logistic | 9 | **0.603** | 0.702 | 0.356 | 0.151 | 0.212 |
| Ridge (forward AIC terms) | 9 | 0.602 | 0.727 | 0.448 | 0.123 | 0.193 |
| LASSO | 11 | 0.569 | **0.737** | **0.667** | 0.019 | 0.037 |
| PLS-DA | 37 | 0.599 | 0.717 | 0.410 | 0.151 | 0.221 |
| Random forest | 37 | 0.576 | 0.727 | 0.200 | 0.009 | 0.018 |

<sub>Out-of-fold predictions, classification threshold 0.5. 95 % bootstrap confidence intervals are shown in the figure below and in [`figures/18_tableau_metriques_validation_croisee.png`](figures/18_tableau_metriques_validation_croisee.png).</sub>

<p align="center">
  <img src="figures/19_graphe_metriques_validation_croisee.png" width="100%" alt="Cross-validated metrics with 95% confidence intervals">
  <br><em>Out-of-fold metrics with 95 % bootstrap CIs. Dotted lines: no-information baseline (prevalence, chance AUC = 0.5).</em>
</p>

**Key takeaways**

- Out-of-fold AUCs range from **0.57 to 0.60**. No model is significantly better than the
  9-term logistic regression (AUC differences < 0.04, not significant).
- Accuracy is misleading here: always predicting "no pneumonia" already gives **0.73**.
  The LASSO reaches 0.74 accuracy but detects only **2 %** of pneumonia cases.
- At the 0.5 threshold, recall stays **≤ 20 %** for every model.

## Conclusion

1. **Statistical** — Admission data predict pneumonia only slightly better than chance
   (AUC ≈ 0.60). A parsimonious 9-variable logistic regression performs as well as any more
   complex model.
2. **Clinical** — **Serum lactate** and **invasive mechanical ventilation** are the most robust
   predictors: retained by both AIC and LASSO, and ranked 1st and 2nd by the random forest.
   Sodium bicarbonate shows **no detectable effect** on pneumonia.
3. **Limitation** — Early deaths are counted as "no pneumonia". A survival model with competing
   risks would account for this.

## Repository structure

```
logit-bicar-pneumo-prediction/
├── poster.pdf                        # Project poster
├── data_preparation.py               # Merges the trial source files into a single analysis table
├── df_final.csv                      # Merged analysis table produced by data_preparation.py
├── data_analysis.py                  # Full pipeline: FAMD, logistic, AIC, Ridge, LASSO, PLS-DA, RF, CV
├── Schema_data_analysis.txt          # Block-by-block reading guide for data_analysis.py (FR)
├── audit_donnees.md                  # Data-quality audit (FR)
├── Methodes_BICAR_ICU.docx           # Methods write-up (FR)
├── Methodes_analyse_BICAR_ICU.docx   # Statistical analysis write-up (FR)
├── figures/                          # Figures generated by data_analysis.py (labels in French)
└── LICENSE
```

## Getting started

> [!NOTE]
> The trial data are not shared (see [Data](#data)), so the pipeline can only be run with authorised access to the BICAR-ICU source files.

**Requirements:** Python 3.10+ and the following libraries:

```bash
pip install pandas numpy matplotlib statsmodels scikit-learn packaging
```

**Pipeline**

1. Place the BICAR-ICU source files (`INCLUSION.csv`, `RANDOMIZATION.csv`, `ADMISSION.csv`,
   `BASELINE_CLIN.csv`, `VITAL_STATUS.csv`, `BIOLOGY.csv`, `SOFA.csv`, `KIDNEY_FAILURE.csv`,
   `NOSOCOMIAL.csv`) in a local `dataset/` folder at the root of the project.
   This folder is ignored by Git and must never be committed.
2. Merge them into a single analysis table:
   ```bash
   python data_preparation.py
   ```
3. Run the analysis. It prints the results to the terminal and saves numbered figures to `figures/`:
   ```bash
   python data_analysis.py
   ```

## Acknowledgements

We thank **Maïlis Amico** and **Élodie Brunel-Piccinini** for supervising this project.

## License

Released under the [MIT License](LICENSE).
