# E09b: Explainability stability and subgroup explanations

**Question.** Are the explanations stable across seeds/folds and different across rural-urban and sectors?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** mean pairwise Spearman of group importance = 0.967 (n_groups=5); TreeSHAP on XGBoost (not the reference model), <=2000 rows

**Observation (code-level, not a substantive finding):** Explanations descriptive; sampled row ids and seed saved in sample_rows.csv.

**Limitations:** Explanation sample is a random subset of validation rows, not the population; with only five groups rank correlations are coarse; permutation importance is biased for correlated features; ALE/ICE descriptive; SHAP (if run) explains the XGBoost model. Not causal.

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
