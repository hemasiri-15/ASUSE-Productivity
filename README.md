
# Explaining and Predicting Establishment-Level Labour Productivity in India's Unincorporated Sector

### A survey-aware machine-learning study using ASUSE 2023–24

**Predictive modelling · Survey-weighted evaluation · Explainable machine learning · Economic analysis · Reproducible research**

> This repository studies establishment-level labour productivity in India's unincorporated non-agricultural sector. It combines a documented survey-data engineering workflow with predictive modelling, survey-weighted evaluation, model interpretation, subgroup diagnostics, robustness checks and a frozen historical test-set record.
### Demonstration
- **Project demonstration video:** [Watch / Open the Project Demo](https://drive.google.com/drive/folders/1qQdqVPBbxVrnVAdJ3jCZ1AT3zzPYjL8G?usp=sharing)
- **Notebook 1 — Data engineering and dataset construction:** - [Open in Google Colab](https://colab.research.google.com/drive/1VnOe-m52gsfXlSbrYPh1Z32gPHTZbCh3?usp=sharing)
- **Notebook 2 — Experiments and model evaluation:** - [Open in Google Colab](https://colab.research.google.com/drive/19v6xEsPhWcAO7lxSsj7bnAsmZNBA_6Cf?usp=sharing)
---

## Contents

- [Project at a glance](#project-at-a-glance)
- [Why this problem matters](#why-this-problem-matters)
- [Research question and objectives](#research-question-and-objectives)
- [Dataset and access](#dataset-and-access)
- [Target variable](#target-variable)
- [End-to-end pipeline](#end-to-end-pipeline)
- [Feature engineering](#feature-engineering)
- [Models and algorithms](#models-and-algorithms)
- [Evaluation and validation](#evaluation-and-validation)
- [Historical model configuration and results](#historical-model-configuration-and-results)
- [Interpretability and robustness](#interpretability-and-robustness)
- [What differentiates this project](#what-differentiates-this-project)
- [Related work and research positioning](#related-work-and-research-positioning)
- [Experimental strategy and model verification](#experimental-strategy-and-model-verification)
- [Milestones](#milestones)
- [Repository and collaboration links](#repository-and-collaboration-links)
- [Reproducing the workflow](#reproducing-the-workflow)
- [Reproducibility and test-set policy](#reproducibility-and-test-set-policy)
- [Limitations](#limitations)
- [References](#references)

---

## Project at a glance

| Item | Description |
|---|---|
| **Research domain** | Data science, applied machine learning and productivity analysis |
| **Geographic focus** | India |
| **Unit of analysis** | Establishment |
| **Data source** | Annual Survey of Unincorporated Sector Enterprises (ASUSE) 2023–24 |
| **Primary outcome** | Transformed establishment-level labour productivity based on GVA and workers |
| **Feature configuration** | 41 documented predictors: 11 categorical and 30 numerical |
| **Main model recorded** | `HistGradientBoostingRegressor` |
| **Evaluation** | RMSE, MAE, R² and Median Absolute Error; weighted and unweighted reporting |
| **Survey-aware analysis** | Survey-weighted metrics and PSU-cluster bootstrap uncertainty assessment |
| **Interpretation** | Permutation importance, feature-group ablation and SHAP-based analysis where supported |
| **Core workflow** | Two computational notebooks plus research manuscript and supporting artifacts |

### What the project delivers

1. A reproducible workflow for inspecting, filtering, joining and constructing an establishment-level analytical dataset from ASUSE records.
2. A documented labour-productivity target and a structured set of establishment, workforce, financial, capital and ICT predictors.
3. A comparison of baseline and machine-learning approaches, with a historically recorded HistGradientBoosting model configuration.
4. Evaluation that reports both survey-weighted and unweighted predictive metrics.
5. Diagnostic and robustness procedures covering feature groups, subgroups, residuals, sensitivity and cluster-based uncertainty.
6. A research record that separates verified, historical, development, synthetic, pending and unverified results.

---

## Why this problem matters

India's unincorporated non-agricultural sector includes establishments engaged in manufacturing, trade and other services. These establishments differ substantially in their workforce, operating conditions, access to capital, financial characteristics and adoption of information and communication technology (ICT).

Understanding the characteristics associated with establishment-level labour productivity is therefore an important data-science problem. The challenge is not simply to fit a regression model: the underlying data originate from a complex survey, productivity is highly heterogeneous, and an apparently strong model can still be misleading if the target is constructed incorrectly, predictors leak target information, or evaluation ignores the survey structure.

This project treats those issues as part of the modelling problem rather than as afterthoughts.

## Research question and objectives

**Central research question:**

> How well can establishment-level labour productivity in India's unincorporated sector be predicted from observed establishment, workforce, financial, capital and ICT characteristics, and which feature groups contribute most to those predictions?

The supporting objectives are to:

- construct a documented analytical dataset from ASUSE 2023–24;
- define and validate an establishment-level labour-productivity target;
- examine productivity distributions and establishment characteristics;
- compare baseline and nonlinear machine-learning models;
- incorporate survey weights in evaluation and selected analytical procedures;
- investigate the contribution of establishment, workforce, financial, capital and ICT predictors;
- examine predictive performance across selected rural/urban, activity and geographic groups;
- assess robustness using sensitivity analysis, ablation, residual diagnostics and PSU-cluster bootstrap procedures; and
- preserve reproducible notebooks, experiment records, results and research documentation.

The project is **predictive and descriptive**. Predictive associations and feature importance are not interpreted as causal effects.

---

## Dataset and access

### Source

The project uses the **Annual Survey of Unincorporated Sector Enterprises (ASUSE) 2023–24**, produced by the Ministry of Statistics and Programme Implementation (MoSPI), Government of India.

- [ASUSE 2023–24 microdata catalogue](https://microdata.gov.in/NADA/index.php/catalog/238)
- [ASUSE 2023–24 related technical materials](https://microdata.gov.in/NADA/index.php/catalog/238/related-materials)
- [MoSPI ASUSE 2023–24 full report](https://mospi.gov.in/sites/default/files/publication_reports/ASUSE_2023_24_Full_Report-L.pdf)
- [MoSPI ASUSE 2023–24 factsheet](https://mospi.gov.in/sites/default/files/publication_reports/Factsheet_of_ASUSE_2023_24.pdf)

ASUSE 2023–24 covers unincorporated non-agricultural establishments in manufacturing, trade and other services. The official release reports **498,024 surveyed establishments from 16,842 surveyed first-stage units (FSUs)**. The survey uses a multistage stratified sampling design; the establishment is the ultimate-stage unit, while villages or urban blocks serve as first-stage units, subject to the survey's detailed design.

### Data access and responsible handling

The microdata are not bundled in this repository. Obtain the source files through the official catalogue and follow the applicable access, licence and dissemination conditions. Do not commit restricted or personally identifiable source data to GitHub.

Place approved source files in the local raw-data directory described by `data/README.md` (or the corresponding notebook instructions). The exact file layout and source-level item mapping should be taken from the official ASUSE data layout and documentation, not inferred from this README.

### Historical data-construction checkpoints

The existing project record documents the following processing counts:

| Processing stage | Historical recorded count |
|---|---:|
| Raw Level 1 records | 537,199 |
| After survey filters | 524,105 |
| After status filters | 523,775 |
| Primary eligible analytical sample | 504,304 |
| Constructed PSUs in primary sample | 16,584 |

**Important data-audit note:** these are historical counts from the project's processing workflow, not official ASUSE survey totals. They do not match the official release's headline count of 498,024 establishments and 16,842 FSUs. The difference must be reconciled against the exact source files, filters, record definitions and PSU construction before the counts are presented as final sample statistics in a paper. This README intentionally preserves that distinction instead of presenting the two sets of counts as interchangeable.

---

## Target variable

The study models establishment-level labour productivity using Gross Value Added (GVA) and establishment workforce information.

The historically documented target construction is:

\[
Y = \operatorname{asinh}\left(\frac{\text{GVA}}{\text{Reference Period Normaliser}\times\text{Workers}}\right)
\]

The inverse hyperbolic sine (`asinh`) transformation accommodates a highly skewed productivity distribution and values spanning different magnitudes. The reference-period normaliser is included in the documented construction so that the numerator and denominator are aligned to the intended reference period.

**Interpretation caution:** the model target is the transformed, normalised GVA-per-worker quantity shown above. It should not be casually described as raw rupee GVA per worker. Exact item mappings, treatment of workforce values, reference-period normalisation and eligibility rules must be checked in Notebook 1 and the official survey documentation. Metrics in the historical results table are reported on the modelled target scale unless a separate inverse-transformed evaluation is explicitly provided.

---

## End-to-end pipeline

The research is organised around two main notebooks. Notebook 1 produces and audits the analytical data; Notebook 2 runs the experiments and evaluates the predictive models.

```text
Official ASUSE 2023–24 source files + survey documentation
                         |
                         v
          1. Source inventory and schema inspection
                         |
                         v
       2. Data-quality checks and record eligibility
                         |
                         v
            3. Survey-level joins and mappings
                         |
                         v
       4. Target construction and PSU/weight handling
                         |
                         v
   5. Feature engineering, missingness and leakage audit
                         |
                         v
           6. Analytical dataset checkpoints
                         |
                         v
            7. Exploratory data analysis
                         |
                         v
        8. Train/validation and model experiments
                         |
                         v
     9. Weighted + unweighted model evaluation
                         |
                         v
  10. Ablation, subgroup, residual and sensitivity analysis
                         |
                         v
       11. Interpretation, uncertainty and reporting
```

### Notebook 1 — Data engineering and dataset construction

**File:** - [Open in Google Colab](https://colab.research.google.com/drive/1VnOe-m52gsfXlSbrYPh1Z32gPHTZbCh3?usp=sharing)

Responsibilities:

- raw-data inventory and documentation review;
- data-level inspection and schema analysis;
- data-quality checks and record filtering;
- survey-level joins and variable mapping;
- establishment-level target construction;
- survey-weight processing and PSU construction/validation;
- feature engineering and categorical mappings;
- missingness analysis and leakage prevention;
- exploratory data analysis;
- synthetic-data validation;
- dataset checkpoints and reproducibility checks.

### Notebook 2 — Experiments and model evaluation

**File:** [Open in Google Colab](https://colab.research.google.com/drive/19v6xEsPhWcAO7lxSsj7bnAsmZNBA_6Cf?usp=sharing)

Responsibilities:

- analytical-dataset and train/validation partition verification;
- baseline and machine-learning model experiments;
- model comparison and parameter/sensitivity analysis;
- feature-group ablation and feature importance;
- model interpretation, including SHAP analysis where supported;
- subgroup and geographic performance analysis;
- residual analysis and uncertainty assessment;
- synthetic validation tests and historical artifact inspection; and
- model inference and demonstration components.

---

## Feature engineering

The historical feature configuration documents **41 predictors**:

- **11 categorical predictors**
- **30 numerical predictors**

The predictors are organised into five interpretable feature groups:

| Feature group | What it represents |
|---|---|
| **Establishment characteristics** | Establishment structure, activity and operating characteristics |
| **Workforce characteristics** | Workforce composition and labour-related attributes |
| **Financial characteristics** | Selected financial and banking-related indicators |
| **Capital characteristics** | Selected capital and asset-related indicators |
| **ICT characteristics** | Computer, internet and related ICT-use indicators |

The project uses group-based organisation so that the analysis can ask not only which individual variables matter to the fitted model, but also how predictive performance changes when a complete information domain is removed.

### Leakage prevention

Predictors directly involved in constructing the target, or that could encode information unavailable at the intended prediction point, are excluded from the feature set. The data-engineering workflow includes leakage auditing and records predictor exclusions.

The exact variables, category encodings, missing-value treatment and exclusions are defined in the notebook and data dictionary. The count of 41 is the documented historical configuration; it should be updated if the final audited feature matrix changes.

---

## Models and algorithms

The modelling strategy compares simple reference approaches with nonlinear machine-learning methods. The purpose is to establish whether additional model complexity yields a meaningful improvement over a transparent baseline.

| Model family | Role in the experiment |
|---|---|
| **Mean-predictor baseline** | Reference point for regression performance; checks whether a learned model improves on predicting a constant training-set mean |
| **Histogram-based Gradient Boosting** | Main nonlinear boosting approach; historically selected as the final model |
| **Random Forest** | Tree-ensemble comparison capable of capturing nonlinearities and interactions |
| **Extra Trees** | Randomised tree-ensemble comparison |
| **Additional gradient-boosting approaches** | Optional comparisons when supported by the experiment environment |
| **Regularised/structured regression approaches** | Simpler model-family comparisons and checks on the value of nonlinear complexity |

### Historically recorded final model

The current historical experiment record identifies `HistGradientBoostingRegressor` as the selected model, with the following configuration:

| Parameter | Recorded value |
|---|---:|
| `learning_rate` | `0.03` |
| `max_leaf_nodes` | `63` |
| `min_samples_leaf` | `200` |
| `l2_regularization` | `10` |
| `max_iter` | `400` |
| `random_state` | `42` |
| Early stopping | Enabled |

These are historical recorded settings. Before describing them as the definitive final configuration in a publication or claiming exact reproduction, verify them against the saved estimator or experiment artifact. The model configuration is not, by itself, evidence of model quality; the evaluation procedure and held-out results are reported separately below.

---

## Evaluation and validation

The project uses multiple complementary metrics rather than relying on a single score.

| Metric | What it measures |
|---|---|
| **RMSE** | Error magnitude with stronger penalty for larger errors |
| **MAE** | Average absolute prediction error |
| **R²** | Predictive performance relative to a mean-based reference on the evaluated sample |
| **Median Absolute Error** | Median absolute prediction error; less sensitive to extreme errors than a mean-based error metric |

### Survey-weighted and unweighted reporting

Both weighted and unweighted metrics are retained. Survey weights matter because the ASUSE sample is generated using a survey design with unequal selection probabilities and non-response adjustments. Weighted summaries therefore provide a different view from treating every sampled establishment as equally representative.

The repository distinguishes:

- survey-weighted evaluation metrics;
- unweighted evaluation metrics;
- validation-set performance;
- historical held-out test performance;
- subgroup performance; and
- PSU-cluster bootstrap uncertainty summaries.

The use of weights in evaluation should not be confused with automatically fitting a fully survey-design-based predictive model. The exact use of weights during model fitting, model selection and evaluation must be read from the experiment code and recorded separately.

### PSU-cluster bootstrap

The historical workflow includes a PSU-cluster bootstrap with 200 replicates for selected metrics. Resampling at the PSU level recognises that establishments sampled within the same primary sampling unit may not be independent in the same way as observations sampled from unrelated PSUs.

These intervals are reported as **empirical PSU-cluster bootstrap uncertainty assessments**. They are not automatically equivalent to official design-based variance estimation under the full ASUSE sampling design.

---

## Historical model configuration and results

The following numbers are **historical FIN01 results** recorded in the project experiment record. They are included for transparency and must be treated as read-only results from the already-consumed test set.

### FIN01 historical performance

| Metric | Weighted | Unweighted |
|---|---:|---:|
| RMSE | **0.6344** | 0.6651 |
| MAE | **0.4170** | 0.4123 |
| R² | **0.5759** | 0.5256 |
| Median Absolute Error | **0.3141** | 0.3093 |

### Historical PSU-cluster bootstrap percentile intervals

The previously recorded 200-replicate intervals were:

| Metric | Lower bound | Upper bound |
|---|---:|---:|
| Weighted RMSE | 0.6032 | 0.6660 |
| Weighted MAE | 0.4088 | 0.4272 |

### What these results do and do not establish

The historical FIN01 results show that the trained model produced predictive signal on the recorded held-out evaluation, with a weighted R² of 0.5759. This supports describing the modelling workflow as having run and produced a measurable predictive result.

However:

- these values are historical and are not recalculated by this README;
- the metrics apply to the transformed target scale unless otherwise documented;
- they are not directly comparable with results from papers using different outcomes, populations, feature sets, weighting procedures or validation splits;
- they do not establish causal relationships; and
- they do not guarantee equal performance across every sector, state or establishment subgroup.

---

## Results Gallery and Visualisations

The following figures provide a visual overview of the project's empirical results, feature analysis, model interpretation and diagnostic experiments. All figures are existing research artifacts generated by the documented project workflows.

### 1. Model Performance and Data Characteristics

<table>
<tr>
<td width="50%" align="center">

**Model Comparison (F1)**

<img src="dashboard/frontend/public/research-figures/F1_model_comparison.png" width="100%" alt="Model comparison"/>

Model performance comparison across the recorded experiment configurations.

</td>
<td width="50%" align="center">

**Productivity and Survey-Weight Distributions (AUD03)**

<img src="dashboard/frontend/public/research-figures/AUD03_target_weight_hist.png" width="100%" alt="Target and survey weight distributions"/>

Distributional examination of the transformed productivity target and survey weights.

</td>
</tr>
</table>

### 2. Feature-Group Contribution and Explainability

<table>
<tr>
<td width="50%" align="center">

**Feature-Group Ablation (E05a)**

<img src="dashboard/frontend/public/research-figures/E05a_drop_group_delta.png" width="100%" alt="Feature group ablation"/>

Contribution of predictor groups assessed through changes in validation weighted RMSE.

</td>
<td width="50%" align="center">

**Partial Dependence Analysis (E09a)**

<img src="dashboard/frontend/public/research-figures/E09a_pdp_top_numeric.png" width="100%" alt="Partial dependence plots"/>

Model-response patterns for selected numerical predictors.

</td>
</tr>
<tr>
<td width="50%" align="center">

**Accumulated Local Effects and ICE (E09b)**

<img src="dashboard/frontend/public/research-figures/E09b_ale_ice_top_numeric.png" width="100%" alt="ALE and ICE analysis"/>

Local and average model-response behaviour for selected predictors.

</td>
<td width="50%" align="center">

**Learning Curve (E12a)**

<img src="dashboard/frontend/public/research-figures/E12a_learning_curve.png" width="100%" alt="Learning curve"/>

Validation performance as the training sample size increases.

</td>
</tr>
</table>

### 3. Residual Diagnostics and Error Analysis

<table>
<tr>
<td width="50%" align="center">

**Residual Diagnostics (E12c)**

<img src="dashboard/frontend/public/research-figures/E12c_residual_diagnostics.png" width="100%" alt="Residual diagnostics"/>

Diagnostic examination of prediction errors and residual behaviour.

</td>
<td width="50%" align="center">

**Residual Distribution (E21)**

<img src="dashboard/frontend/public/research-figures/experiments/E21_residual_analysis/E21_residual_histogram.png" width="100%" alt="Residual distribution"/>

Distribution of residuals in the E21 diagnostic experiment.

</td>
</tr>
<tr>
<td width="50%" align="center">

**Prediction Error Across Target Deciles (E21)**

<img src="dashboard/frontend/public/research-figures/experiments/E21_residual_analysis/E21_rmse_by_target_decile.png" width="100%" alt="RMSE by target decile"/>

Variation in prediction error across target-defined deciles.

</td>
<td width="50%" align="center">

**Observed versus Predicted Values for Extreme Observations (E22)**

<img src="dashboard/frontend/public/research-figures/experiments/E22_extreme_error_profiles/E22_extreme_observed_predicted.png" width="100%" alt="Extreme observations observed versus predicted"/>

Examination of prediction behaviour for observations identified in the extreme-error analysis.

</td>
</tr>
<tr>
<td width="50%" align="center">

**Target Magnitude versus Absolute Prediction Error (E23)**

<img src="dashboard/frontend/public/research-figures/experiments/E23_extreme_observation_audit/E23_target_vs_absolute_error.png" width="100%" alt="Target versus absolute error"/>

Relationship between target magnitude and absolute prediction error.

</td>
<td width="50%" align="center">

**Survey Weight versus Absolute Prediction Error (E23)**

<img src="dashboard/frontend/public/research-figures/experiments/E23_extreme_observation_audit/E23_weight_vs_absolute_error.png" width="100%" alt="Survey weight versus absolute error"/>

Examination of the relationship between survey weights and absolute prediction error.

</td>
</tr>
</table>

**Interpretation and reproducibility:** These visualisations correspond to saved project experiments and are provided for research transparency. Validation, exploratory inner-validation and historical FIN01 test results represent different evaluation samples and must not be conflated. FIN01 remains a frozen, read-only historical evaluation. Feature importance, partial dependence and accumulated local effects describe fitted-model behaviour, not causal effects.

## Interpretability and robustness

The project goes beyond a single leaderboard-style score and documents several analyses intended to examine how the fitted model behaves.

### Feature importance and model interpretation

- **Permutation-based feature importance:** assesses how model performance changes when a predictor is permuted.
- **Feature-group importance / ablation:** examines the contribution of complete feature groups by removing them and comparing performance.
- **Model-specific interpretation:** inspects model behaviour using methods appropriate to the fitted estimator.
- **SHAP-based analysis:** used where supported by the model and experiment implementation to explain the fitted model's predictions.

Importance scores describe predictive reliance or contribution within a fitted model. They are not causal effects and should not be described as the amount by which an intervention would change productivity.

### Feature-group ablation

The documented groups are establishment, workforce, financial, capital and ICT characteristics. Ablation compares the full model with models trained or evaluated after removing one group at a time. This helps identify whether a model's predictive ability is concentrated in one information domain or distributed across multiple domains.

### Subgroup and geographic evaluation

The workflow includes evaluation for selected groups, including:

- rural and urban establishments;
- selected economic activity groups; and
- geographic or regional dimensions supported by the analytical data and experiment design.

Subgroup evaluation is important because a good overall score can conceal systematically weaker predictions for particular types of establishments.

### Residual and sensitivity analysis

Documented checks include:

- error distributions and error magnitudes;
- systematic residual patterns;
- error differences across selected subgroups;
- potentially influential observations;
- limitations in predicting extreme productivity values;
- sensitivity to training-sample size and model complexity;
- changes in feature-group composition; and
- selected training-weight and evaluation configurations.

Prediction-uncertainty procedures are interpreted only within the assumptions and scope of the corresponding experiment.

---

## What differentiates this project

The contribution is best understood as a **combination of data scale, survey-aware evaluation and an auditable predictive workflow**, rather than as a claim that one algorithm is universally better than those used in other studies.

### 1. Establishment-level prediction on ASUSE microdata

The project works with establishment-level survey records rather than limiting the analysis to published aggregate indicators. This supports modelling variation between establishments and examining how prediction errors differ across establishment groups.

### 2. Survey context is part of the evaluation

The project explicitly preserves weighted and unweighted metrics and includes PSU-cluster bootstrap uncertainty analysis. This is more informative than reporting only an ordinary unweighted train/test score for a complex-survey dataset. It also makes clear that weighted evaluation and full design-based inference are not interchangeable.

### 3. A broad, structured feature design

The documented 41-predictor configuration spans establishment, workforce, financial, capital and ICT dimensions. The grouping enables interpretable feature-ablation experiments rather than relying only on an undifferentiated list of feature-importance scores.

### 4. Prediction plus diagnostics, not just model fitting

The workflow includes baseline evaluation, multiple tree-based model families, subgroup performance analysis, residual diagnostics, sensitivity experiments, feature-group ablation and model interpretation. These components help test whether model performance is robust and where it may fail.

### 5. Explicit protection of the historical test set

The FIN01 test set is frozen. It is not reused for further model selection, hyperparameter tuning, fresh prediction generation or recalculation of historical metrics. This prevents the reported test results from gradually becoming part of the development process.

### 6. Reproducibility and evidence tracking

The project distinguishes verified, historical, development, synthetic, pending and unverified outputs. That distinction is important in research projects where not every notebook output or experiment artifact has the same evidential status.

---

## Related work and research positioning

This project should be positioned as a methodological extension and complement to existing productivity research, not as a proven winner in a head-to-head benchmark. The following examples illustrate nearby work and the distinction of this project.

| Related work | Focus and method | How this project differs |
|---|---|---|
| **MoSPI/Sarvekshana (2025), “Assessing the Productivity-Investment Nexus in Informal Economy: Evidence from India”** | Uses ASUSE 2023–24 unit-level data to study productivity and capital investment, with attention to sector and operating distinctions and auxiliary ICT/financial-assistance variables. | This project is oriented toward establishment-level prediction and model evaluation: multiple ML model families, a 41-feature grouped design, weighted/unweighted predictive metrics, ablation, residual and subgroup diagnostics, and a frozen test-set record. The economic questions overlap, but the analytical objective is different. |
| **Explainable-AI study of digital technology sophistication and firm productivity in developing and emerging economies (2026)** | Uses harmonised establishment data across multiple countries, econometric specifications and XGBoost, grouped geographic validation, SHAP and leave-one-country-out evaluation. | This project focuses deeply on the ASUSE 2023–24 Indian survey and its establishment-level data construction, feature domains, survey-weighted evaluation and PSU-cluster uncertainty checks. The multi-country study has a broader cross-country transportability design; this project has a narrower single-survey focus. |

### A defensible novelty statement

> This study develops an establishment-level machine-learning workflow for ASUSE 2023–24 labour productivity that combines detailed survey-data construction, structured establishment/workforce/financial/capital/ICT feature groups, survey-weighted and unweighted evaluation, PSU-cluster bootstrap uncertainty assessment, feature-group ablation and subgroup diagnostics, while preserving a frozen historical test set and explicit experiment-status tracking.

This is a defensible description of the project's integrated workflow. It is **not** a claim that no previous study has used machine learning, explainability, sampling weights or productivity data. The related literature already includes work using several of these elements individually and in combination. A formal systematic literature review and a matched benchmark would be required before claiming methodological or predictive superiority.

---

## Experimental strategy and model verification

The development strategy follows a simple principle: **a small, working and verifiable end-to-end pipeline is more valuable than a complex model whose data flow or evaluation cannot be trusted.**

### Stage 1 — Establish a baseline

- Start with a mean-predictor baseline for regression.
- Record baseline metrics before interpreting improvements from complex estimators.
- Compare more sophisticated models against the same evaluation split and metric definitions.

### Stage 2 — Verify the data pipeline

- Inspect missing values and unexpected null patterns.
- Confirm target definitions, units, reference periods and denominator construction.
- Check feature types and categorical mappings.
- Validate data transformations and joins.
- Audit feature leakage and ensure target-construction variables are not accidentally used as predictors.
- Verify survey-weight and PSU fields.

### Stage 3 — Test the complete workflow on small data

- Run the end-to-end workflow on a small sample to identify errors quickly.
- Use synthetic data where it helps test known relationships, edge cases or expected transformations.
- Test whether a model can fit a tiny, learnable sample with very low training error; if it cannot, investigate the features, target, preprocessing, estimator and optimisation settings.

The existing project record explicitly documents synthetic-data validation and baseline evaluation. The exact outcomes of tiny-sample memorisation checks should be reported only when the corresponding notebook output or experiment artifact is available.

### Stage 4 — Improve incrementally

Add and record one change at a time, such as:

1. improved data cleaning;
2. a new or revised feature;
3. a different algorithm;
4. a hyperparameter change;
5. an alternative weighting or evaluation procedure.

Maintain an experiment registry so that each run records its dataset version, feature configuration, split, model parameters, metrics and status.

### Stage 5 — Check generalisation

- Compare training and validation metrics to diagnose underfitting and overfitting.
- Examine performance as the training sample grows.
- Use feature engineering and feature selection where justified.
- Use regularisation and controlled model complexity where appropriate.
- Tune using development/validation data, not the frozen FIN01 test set.
- Select the final model using validation performance and the project's actual evaluation objectives.

### Stage 6 — Preserve final evaluation integrity

The held-out FIN01 result remains a historical, frozen evaluation. The project does not use it to choose new models or tune parameters. Any future model iteration should use a new, separately defined evaluation protocol rather than reusing FIN01 as if it were untouched.

---

## Milestones

The table below reflects the current project record. “Implemented/documented” means the workflow or artifact is described in the notebooks/project record; it does not mean every output has been independently audited for a final paper.

| Milestone | Scope | Current status in project record |
|---|---|---|
| **M1 — Data understanding** | ASUSE documentation, source inventory, schemas and variable mapping | Implemented/documented in Notebook 1 |
| **M2 — Analytical dataset** | Filters, joins, sample construction, PSU and survey-weight processing | Historical pipeline run recorded; sample counts require reconciliation with official release totals |
| **M3 — Target and features** | Normalised GVA-per-worker target, feature engineering, 41-predictor configuration and leakage checks | Historically documented; final item mappings should be audited |
| **M4 — EDA and validation** | Missingness, distributions, EDA and synthetic-data validation | Included in Notebook 1; artifact-level review should accompany final publication |
| **M5 — Baselines and model experiments** | Baseline evaluation and tree-ensemble/model-family comparisons | Included in Notebook 2 |
| **M6 — Model selection** | HistGradientBoosting configuration and model evaluation | Historical final-model configuration recorded |
| **M7 — Held-out evaluation** | FIN01 weighted/unweighted metrics | Historical results recorded; test set frozen |
| **M8 — Robustness and interpretation** | Ablation, feature importance, SHAP where supported, subgroup/residual/sensitivity and uncertainty analyses | Workflow documented; individual outputs should be checked against experiment artifacts before publication claims |
| **M9 — Research packaging** | Manuscript, supplementary results, demo and repository release | Final public links and artifact audit to be completed |

---

## Repository and collaboration links

### Google Colab notebooks

Add the two shareable Colab URLs below once notebook sharing permissions are set to the intended audience.

- **Notebook 1 — Data Engineering and Dataset Construction:** - [Open in Google Colab](https://colab.research.google.com/drive/1VnOe-m52gsfXlSbrYPh1Z32gPHTZbCh3?usp=sharing)
- **Notebook 2 — Productivity Experiments and Model Evaluation:** [Open in Google Colab](https://colab.research.google.com/drive/19v6xEsPhWcAO7lxSsj7bnAsmZNBA_6Cf?usp=sharing)

### Dataset and documentation

- **ASUSE 2023–24 microdata catalogue:** https://microdata.gov.in/NADA/index.php/catalog/238
- **ASUSE technical materials and data layout:** https://microdata.gov.in/NADA/index.php/catalog/238/related-materials
- **MoSPI ASUSE full report:** https://mospi.gov.in/sites/default/files/publication_reports/ASUSE_2023_24_Full_Report-L.pdf
- **MoSPI ASUSE factsheet:** https://mospi.gov.in/sites/default/files/publication_reports/Factsheet_of_ASUSE_2023_24.pdf

### Demonstration
- **Project demonstration video:** [Watch / Open the Project Demo](https://drive.google.com/drive/folders/1qQdqVPBbxVrnVAdJ3jCZ1AT3zzPYjL8G?usp=sharing)

---

## Reproducing the workflow

### Requirements

- Python 3.10 or later (as documented in the existing project setup notes)
- Git
- Jupyter Notebook or JupyterLab
- Access to the ASUSE 2023–24 source data and accompanying documentation
- The package versions recorded in the project's `requirements.txt`

### 1. Clone the repository

```bash
git clone <YOUR_REPOSITORY_URL>
cd <YOUR_REPOSITORY_DIRECTORY>
```

### 2. Create and activate a virtual environment

**Windows**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install project dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Obtain and organise the source data

Download the permitted ASUSE 2023–24 files from the official microdata catalogue. Follow the directory structure and item mappings specified by `data/README.md` and Notebook 1. Do not upload restricted raw data to the public repository.

### 5. Run the notebooks in sequence

1. Open `01_ASUSE_Data_Engineering_and_Dataset_Construction.ipynb` and execute the documented data preparation workflow.
2. Verify the generated analytical dataset, target, weights, PSU identifiers, feature matrix and checkpoint files.
3. Open `02_ASUSE_Productivity_Experiments_and_Model_Evaluation.ipynb` and run permitted development and validation experiments.
4. Review metrics, experiment registry entries, tables, figures, model diagnostics and supplementary outputs.

**Important:** FIN01 is a frozen historical test set. Follow the notebook's restrictions and do not rerun it for model selection, tuning or fresh metric generation.

---

## Reproducibility and test-set policy

Every result in the final paper or repository should be traceable to a notebook run, saved output or experiment artifact. The project uses the following result-status vocabulary:

| Status | Meaning |
|---|---|
| **Verified** | Supported by inspected artifacts and reproducible outputs |
| **Historical** | Previously recorded and retained without rerunning the evaluation |
| **Development** | Produced using permitted development or validation procedures |
| **Synthetic** | Produced by synthetic-data checks or pipeline tests |
| **Pending** | Experiment or artifact has not yet been completed |
| **Unverified** | Output exists but requires inspection, reconciliation or reproduction |

The FIN01 test set is frozen. Its historical metrics are preserved as read-only research artifacts. New experiments must not use FIN01 results to make model-selection decisions.

---

## Limitations

- ASUSE is a complex survey; weighted metrics and PSU-level resampling do not, by themselves, constitute complete design-based inference.
- Historical internal sample counts require reconciliation against official survey totals and exact record definitions.
- The target's item mapping, reference-period normalisation and denominator rules must remain aligned with source documentation.
- Missingness and eligibility filters may affect which establishments enter the analytical sample.
- Establishments are heterogeneous across sectors, states, rural/urban settings and operating structures; aggregate performance may conceal subgroup weaknesses.
- The model identifies predictive patterns, not causal effects.
- Feature importance and SHAP values explain the fitted model, not the real-world causal effect of changing a feature.
- Historical held-out metrics do not guarantee future or out-of-distribution performance.
- Final claims about robustness, subgroup differences and model superiority require the corresponding saved outputs and a clearly specified comparison design.

---

## References

1. **Ministry of Statistics and Programme Implementation (MoSPI).** *Annual Survey of Unincorporated Sector Enterprises (ASUSE) 2023–24: Microdata Catalogue.* [Microdata.gov.in](https://microdata.gov.in/NADA/index.php/catalog/238).
2. **MoSPI.** *ASUSE 2023–24 Full Report.* [PDF](https://mospi.gov.in/sites/default/files/publication_reports/ASUSE_2023_24_Full_Report-L.pdf).
3. **MoSPI.** *Key Features of ASUSE 2023–24.* [Factsheet](https://mospi.gov.in/sites/default/files/publication_reports/Factsheet_of_ASUSE_2023_24.pdf).
4. **MoSPI / Sarvekshana (2025).** *Assessing the Productivity-Investment Nexus in Informal Economy: Evidence from India.* [PDF](https://mospi.gov.in/uploads/publications_reports/publications_reports1764138233782_4e47b439-d884-428e-a431-cf99c5346384_Sarvekshana_Final_-_118-119_Issue_%2824-11-2025%29_%282%29.pdf).
5. **Explainable-AI study (2026).** *Explainable artificial intelligence for understanding digital technology sophistication and firm productivity in developing and emerging economies.* [Springer article](https://link.springer.com/article/10.1007/s44163-026-02695-x).

---

<p align="center">
  <strong>ASUSE Productivity ML Research Project</strong><br>
  Survey-aware evaluation · Establishment-level prediction · Explainable machine learning · Reproducible research
</p>

