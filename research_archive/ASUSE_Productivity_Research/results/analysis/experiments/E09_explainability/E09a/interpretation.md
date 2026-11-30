# E09a: Explainability

**Question.** Which features/groups drive predictions (not causal)?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** top groups: establishment, capital, workforce

**Observation (code-level, not a substantive finding):** Importance = increase in validation wRMSE when a group is shuffled. Descriptive only.

**Limitations:** Permutation importance is biased for correlated features; PDP assumes feature independence; no causal reading. SHAP/ALE not run (E12b PENDING).

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
