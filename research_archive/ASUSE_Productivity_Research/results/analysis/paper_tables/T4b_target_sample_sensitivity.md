| analysis                                                    |      n |     wRMSE |      wMAE |    wR2 | note                                                             |
|:------------------------------------------------------------|-------:|----------:|----------:|-------:|:-----------------------------------------------------------------|
| baseline (asinh scale)                                      | 100500 |    0.6399 |    0.4089 | 0.5779 | primary                                                          |
| RAW scale: sinh(pred) vs sinh(y) (retransformation, biased) | 100500 | 8531.4062 | 3825.4878 | 0.4020 | sensitivity; heavy tails dominate MAE/RMSE                       |
| RAW scale: model trained on raw target                      | 100500 | 8402.2879 | 3990.3617 | 0.4200 | sensitivity; trained directly on sinh(target)                    |
| EXCLUDE zero/negative GVA (target<=0) from train+val        | 100458 |    0.5339 |    0.3991 | 0.6651 | sample sensitivity; own validation subset                        |
| baseline model, evaluated on positive-target rows only      | 100458 |    0.5388 |    0.4025 | 0.6589 | same rows as previous line (reference)                           |
| evaluation excluding 1%/99% target tails (EVAL ONLY)        |  98513 |    0.5072 |    0.3863 | 0.6417 | outlier sensitivity; model unchanged; not a recommended analysis |
| evaluation excluding top-1% weights (EVAL ONLY)             |  99497 |    0.6592 |    0.4108 | 0.5568 | weight-concentration sensitivity                                 |
| 12-month reference-period subset (train+val)                |    690 |    2.8622 |    1.0777 | 0.0313 | period_months used only as a sample filter, never a predictor    |