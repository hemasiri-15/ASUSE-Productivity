| variant                                                                        | label               |   val_wRMSE |   delta_vs_baseline |   delta_lo |   delta_hi |
|:-------------------------------------------------------------------------------|:--------------------|------------:|--------------------:|-----------:|-----------:|
| baseline (weighted fit)                                                        | primary             |      0.6399 |            nan      |   nan      |   nan      |
| unweighted fit                                                                 | sensitivity         |      0.6339 |             -0.0060 |    -0.0084 |    -0.0035 |
| fit weights trimmed at p99 (SENSITIVITY ONLY)                                  | sensitivity         |      0.6387 |             -0.0012 |    -0.0024 |     0.0004 |
| drop ICT group                                                                 | sensitivity         |      0.6409 |              0.0010 |    -0.0003 |     0.0023 |
| drop unverified-mapping variables                                              | sensitivity         |      0.6565 |              0.0166 |     0.0139 |     0.0193 |
| ADD denominator-coupled (log_workers, capital_per_worker) - NOT a primary spec | coupled-sensitivity |      0.6324 |             -0.0075 |    -0.0102 |    -0.0047 |