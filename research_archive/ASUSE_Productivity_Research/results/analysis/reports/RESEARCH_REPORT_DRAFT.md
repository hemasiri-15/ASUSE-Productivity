# Explaining and predicting enterprise productivity in India's unincorporated sector (ASUSE 2023-24) - results draft

Predictive/associational analysis; **no causal claims**. Evaluation on PSU-grouped partitions. Intervals are PSU-cluster bootstrap/conformal and are NOT design-based.

## ENV00 - Environment and pipeline validation
**Result:** no problems

**Observation:** Environment OK; free RAM 11.7 GB

**Limitations:** Peak memory recorded is process-lifetime RSS.

## SYN01 - Tiny learnable synthetic validation (SYN01, Experiment 01) - ISOLATED
**Status: PENDING** - no result available.

## AUD01 - Checkpoint audit
**Result:** shape_ok=True

**Observation:** Checkpoint audited, hashed and backed up; no master rebuild.

**Limitations:** Shape check uses counts recorded earlier by the researcher.

## AUD02 - Variable mapping register
**Result:** 

**Observation:** Register created. Ownership, proprietor gender, inventory, ICT mappings are flagged UNVERIFIED.

**Limitations:** Verification is a human step: fill researcher_verified after checking the NSS layout/questionnaire.

## AUD03 - Target and sample validation
**Result:** matches_EDA01=True

**Observation:** Validation completed; compare against EDA01 counts in the json.

**Limitations:** No design-based variance; strata/FSU frame information unavailable here.

## AUD04 - PSU-grouped split
**Result:** no PSU overlap train/val

**Observation:** Split created; train/val comparable on target mean and urban share (see report).

**Limitations:** Not stratified by region/sector; simple random PSU assignment.

## SMK02 - Real-data smoke test
**Result:** smoke OK; recovery OK

**Observation:** Pipeline runs on real subset; interrupted experiment archived and re-run.

**Limitations:** Tiny subset; metrics are not research results.

## E01a - Baselines
**Result:** best baseline val wRMSE=0.8818

**Observation:** Baseline benchmarks recorded (see baselines.csv).

**Limitations:** Validation only; no CIs here.

## E01b - Extended baselines
**Result:** best wRMSE=0.9460

**Observation:** Further benchmark floor recorded.

**Limitations:** Validation only; the OLS baseline uses one capital variable by design.

## E02a - Model comparison
**Result:** best=hgb val wRMSE=0.6339 [0.5760,0.7058]

**Observation:** Validation ranking of model families (not the test set).

**Limitations:** Bootstrap interval reflects PSU clustering only. RF/ET use <=150k training rows. Single split.

## E02b - Extended algorithm comparison (E02b)
**Status: PENDING** - no result available.

## E03a - Regularisation paths (E03a)
**Status: PENDING** - no result available.

## E13a - Missing-data specifications
**Result:** ridge: median + indicators:0.705; ridge: median, NO indicato:0.711; ridge: ICT dropped:0.706; hgb: native NaN:0.644; hgb: ICT dropped:0.644; COMPLETE-CASE (ICT observe:0.747; COMPLETE-CASE (ICT observe:0.747; ridge: ICT-missingness ind:0.985

**Observation:** Compare rows with identical n_val only; complete-case rows use a different validation subset.

**Limitations:** Complete-case results are not comparable to full-sample rows. Informative-missingness check is descriptive; routing logic of the ICT block is not modelled.

## E14a - Declared feature engineering
**Result:** ridge:-0.0007; spline:-0.0014; hgb:-0.0008

**Observation:** Negative delta = engineered features improve validation error. Intervals are paired PSU-cluster bootstrap.

**Limitations:** Only a small declared set; no automated feature search (to avoid validation overfitting). Asset interactions include asinh_assets_owned, whose mapping is not flagged but should still be verified.

## E07a - Grouped CV tuning
**Result:** CV winner=hgb cv wRMSE=0.6913; its val wRMSE=0.6399

**Observation:** Selection by training-fold CV only; validation reported afterwards.

**Limitations:** Small random search; tuning on a PSU subsample of training rows; no nested CV.

## E07b - Repeated grouped CV and stability
**Result:** {"cv_wRMSE_mean": 0.6917243823117765, "cv_wRMSE_sd": 0.04888100452915336, "seed_wRMSE_range": [0.6425391095541948, 0.6454510178791122], "resplit_wRMSE_range": [0.6399692689848183, 0.6606040861303686]}

**Observation:** Spread across repeats/seeds/re-splits gives the noise floor for model comparisons.

**Limitations:** Subsampled PSUs; re-splits reuse development PSUs (overlapping), so they are not independent replicates. Seed variation only affects stochastic models.

## E04a - Feature selection
**Result:** selected 37/41; val wRMSE all=0.6399 sel=0.6399

**Observation:** Selection used training PSUs only; validation compares sets.

**Limitations:** Lasso is linear: nonlinear-only predictors can be under-selected. Fixed alpha (1e-3), not tuned.

## E04b - Feature-selection methods
**Status: FAILED** - no result available.

## E05a - Feature-group ablations
**Result:** drop_establishment:+0.1064; drop_workforce:+0.0199; drop_finance:+0.0032; drop_capital:+0.0352; drop_ict:+0.0010

**Observation:** Positive delta = worse without the group. Intervals: PSU-cluster paired bootstrap.

**Limitations:** Associational. Correlated groups share signal, so drop-one understates joint importance. Single model fit per spec.

## E05b - Pairwise ablations and subgroup effects
**Result:** establishment+workforce:+0.0453; establishment+finance:+0.0563; establishment+capital:+0.0228; establishment+ICT:+0.0597; workforce+capital:+0.1213; workforce+ICT:+0.1924; finance+capital:+0.1698; drop_ict:+0.0010; drop_capital:+0.0352

**Observation:** Positive delta = worse than all groups. Subgroup deltas are descriptive.

**Limitations:** Associational. Subgroup deltas carry no intervals and no multiplicity correction. ICT is structurally missing for many rows.

## E06a - Interaction depth
**Result:** depth 1: val wRMSE=0.7019; depth 2: val wRMSE=0.6723; depth 3: val wRMSE=0.6552; depth None: val wRMSE=0.6436

**Observation:** Gain from depth>1 indicates interaction/nonlinear structure beyond additive effects.

**Limitations:** Depth-1 HGB is additive but still nonlinear per feature; not a pure linear benchmark.

## E12a - Learning curves
**Result:** final gap val-train RMSE=0.0382; val RMSE slope last step=-0.0036

**Observation:** Interpret: large persistent gap = over-fit; both high and flat = under-fit/noise-limited.

**Limitations:** Reference model hyper-parameters fixed; tree ensembles capped at 150k rows (logged in n_train_used).

## E12c - Residual diagnostics
**Result:** val wRMSE=0.6399; decile wmean residual range [-0.034,+0.031]

**Observation:** Residual structure by prediction decile recorded.

**Limitations:** Descriptive; residual plots use unweighted density.

## E15a - Random-row vs PSU-grouped split (diagnostic)
**Result:** PSU-grouped: wRMSE=0.6448; random-row (DIAGNOSTIC ONLY): wRMSE=0.6024

**Observation:** Diagnostic demonstration only; final selection never uses random-row splits.

**Limitations:** Uses development PSUs; random split has PSU overlap by construction (recorded in psu_overlap).

## E08a - Subgroup robustness
**Result:** overall val wRMSE=0.6399; subgroup wRMSE range 0.345-3.645

**Observation:** Subgroup table and cross-sector transfer recorded.

**Limitations:** Subgroups with n<200 omitted. Region-level results are noisy; no multiplicity correction; descriptive.

## E16a - Group-level generalisation
**Result:** PSU-held-out wRMSE=0.6671; region-block mean wRMSE=0.6917

**Observation:** Region-level transfer compared with PSU-held-out on the same dev subsample.

**Limitations:** Regions have different sizes; region folds are unbalanced; sector-specific models trained on fewer rows; dev subsample capped at 150k rows.

## E17a - Prediction intervals
**Result:** HGB quantile (unca: cov=0.872, w=1.57; split conformal (a: cov=0.901, w=1.71; CQR: cov=0.902, w=1.71

**Observation:** Coverage evaluated on PSU-held-out evaluation half; nominal 90%.

**Limitations:** Conformal assumes exchangeability between calibration and evaluation; PSU clustering and weights break this partially (halves are PSU-disjoint, which helps). Coverage is marginal, not guaranteed per subgroup. Halves are small relative to the checkpoint; intervals have sampling noise. Not a design-based interval.

## E09a - Explainability
**Result:** top groups: establishment, capital, workforce

**Observation:** Importance = increase in validation wRMSE when a group is shuffled. Descriptive only.

**Limitations:** Permutation importance is biased for correlated features; PDP assumes feature independence; no causal reading. SHAP/ALE not run (E12b PENDING).

## E09b - Explainability stability and subgroup explanations
**Result:** mean pairwise Spearman of group importance = 0.967 (n_groups=5); TreeSHAP on XGBoost (not the reference model), <=2000 rows

**Observation:** Explanations descriptive; sampled row ids and seed saved in sample_rows.csv.

**Limitations:** Explanation sample is a random subset of validation rows, not the population; with only five groups rank correlations are coarse; permutation importance is biased for correlated features; ALE/ICE descriptive; SHAP (if run) explains the XGBoost model. Not causal.

## E18a - Association analysis (survey-weighted, separate from prediction)
**Result:** descriptives for 18 groups; WLS n=399789

**Observation:** Association results only; coefficients are not effects.

**Limitations:** No strata/FSU-based variance estimator; cluster-robust SEs ignore stratification and finite-population corrections; complete-case on covariates in the WLS; ICT excluded from WLS because of structural missingness; weights used as analytic weights.

## E10a - Sensitivity analyses
**Result:** unweighted fit:-0.0060; fit weights trimmed at p99 (:-0.0012; drop ICT group:+0.0010; drop unverified-mapping vari:+0.0166; ADD denominator-coupled (log:-0.0075

**Observation:** All variants are labelled sensitivity; the coupled-variable variant shares the target's denominator and is not a valid primary specification.

**Limitations:** Trimming/unweighted fits are diagnostics, not recommended alternatives. Evaluation weights are never trimmed.

## E10b - Target and sample sensitivity
**Result:** 8 analyses; asinh wRMSE=0.6399

**Observation:** Metrics on different scales/subsets are not directly comparable; compare within analysis pairs.

**Limitations:** Raw-scale metrics are dominated by extreme values; retransformation biased; tail/weight exclusions are evaluation-only diagnostics; reference-period filter only if period_months is available (otherwise PENDING). No alternative target transform beyond raw scale was run (log undefined for zeros).

## FIN00 - Freeze final configuration
**Result:** hgb all features

**Observation:** Final configuration frozen before test evaluation.

**Limitations:** Selected on validation-era evidence; one split only.

## FIN01 - Final test evaluation
**Result:** test wRMSE=0.6344 [0.6032,0.6660] (test_* metrics)

**Observation:** Single test evaluation; no model changes allowed afterwards.

**Limitations:** Intervals are PSU-cluster bootstrap, not design-based. Predictive performance only; no causal claim.

## E11a - Classification track (OPTIONAL, not implemented)
**Status: PENDING** - no result available.

## E12b - SHAP / extra explainers beyond E09b (OPTIONAL)
**Status: PENDING** - no result available.

## Standing limitations
- Predictive/associational analysis only; no causal interpretation of any coefficient, importance, SHAP/ALE/PDP or ablation result.
- Confidence/prediction intervals come from PSU-cluster bootstrap or conformal procedures; they are NOT design-based variance estimators (strata, FSU frame and finite-population corrections are not used).
- Ordinary or PSU-cluster-robust standard errors in the association stage are labelled as such and are not survey-design-correct.
- Ownership/proprietor-gender, inventory and ICT-count mappings are UNVERIFIED against the questionnaire until the variable-mapping register is signed off.
- ICT items are structurally missing for many establishments; missingness is never zero-filled and is not interpreted as non-use. Results excluding or isolating ICT are reported separately.
- Retransforming asinh predictions to levels is biased and only used in labelled raw-scale sensitivity checks.
- Tree ensembles, Huber, spline, MLP, SVR and EBM are fitted on capped training subsamples (cap recorded per run); boosted libraries use ordinal-coded categoricals.
- Single PSU-grouped train/validation/test partition (seed 42); split-stability is examined only within development data.
- Weights are not trimmed in primary analyses; any trimming is a labelled sensitivity.
- Literature review is partial (see references/literature/literature_review.xlsx, sheet not_yet_covered); no novelty claim is made.
