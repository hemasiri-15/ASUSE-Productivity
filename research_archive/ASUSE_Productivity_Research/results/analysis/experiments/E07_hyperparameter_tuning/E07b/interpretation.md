# E07b: Repeated grouped CV and stability

**Question.** How stable are estimates across CV repeats, model seeds and alternative PSU splits?

**Status.** Completed

**Result summary (auto-generated from the saved outputs):** {"cv_wRMSE_mean": 0.6917243823117765, "cv_wRMSE_sd": 0.04888100452915336, "seed_wRMSE_range": [0.6425391095541948, 0.6454510178791122], "resplit_wRMSE_range": [0.6399692689848183, 0.6606040861303686]}

**Observation (code-level, not a substantive finding):** Spread across repeats/seeds/re-splits gives the noise floor for model comparisons.

**Limitations:** Subsampled PSUs; re-splits reuse development PSUs (overlapping), so they are not independent replicates. Seed variation only affects stochastic models.

_Researcher interpretation: TO BE WRITTEN after inspecting the real-data outputs. Do not treat the lines above as conclusions._
