# E14a: Declared feature engineering

**Question.** Do declared interaction/nonlinear features improve out-of-sample prediction?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** ridge:-0.0007; spline:-0.0014; hgb:-0.0008

**Observation (code-level, not a substantive finding):** Negative delta = engineered features improve validation error. Intervals are paired PSU-cluster bootstrap.

**Limitations:** Only a small declared set; no automated feature search (to avoid validation overfitting). Asset interactions include asinh_assets_owned, whose mapping is not flagged but should still be verified.

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
