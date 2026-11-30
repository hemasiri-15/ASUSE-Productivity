# E04a: Feature selection

**Question.** Which features are stably selected (train only)?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** selected 37/41; val wRMSE all=0.6399 sel=0.6399

**Observation (code-level, not a substantive finding):** Selection used training PSUs only; validation compares sets.

**Limitations:** Lasso is linear: nonlinear-only predictors can be under-selected. Fixed alpha (1e-3), not tuned.

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
