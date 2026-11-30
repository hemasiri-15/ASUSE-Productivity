# E17a: Prediction intervals

**Question.** Do quantile/conformal intervals attain nominal coverage on unseen PSUs and subgroups?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** HGB quantile (unca: cov=0.872, w=1.57; split conformal (a: cov=0.901, w=1.71; CQR: cov=0.902, w=1.71

**Observation (code-level, not a substantive finding):** Coverage evaluated on PSU-held-out evaluation half; nominal 90%.

**Limitations:** Conformal assumes exchangeability between calibration and evaluation; PSU clustering and weights break this partially (halves are PSU-disjoint, which helps). Coverage is marginal, not guaranteed per subgroup. Halves are small relative to the checkpoint; intervals have sampling noise. Not a design-based interval.

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
