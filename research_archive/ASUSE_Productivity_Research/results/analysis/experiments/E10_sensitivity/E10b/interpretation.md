# E10b: Target and sample sensitivity

**Question.** Are conclusions robust to target scale, zero/negative GVA, reference period, outliers and weight concentration?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** 8 analyses; asinh wRMSE=0.6399

**Observation (code-level, not a substantive finding):** Metrics on different scales/subsets are not directly comparable; compare within analysis pairs.

**Limitations:** Raw-scale metrics are dominated by extreme values; retransformation biased; tail/weight exclusions are evaluation-only diagnostics; reference-period filter only if period_months is available (otherwise PENDING). No alternative target transform beyond raw scale was run (log undefined for zeros).

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
