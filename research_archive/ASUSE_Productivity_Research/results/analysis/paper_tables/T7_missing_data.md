| spec                                                                |   n_val |   val_wRMSE |   val_wR2 |
|:--------------------------------------------------------------------|--------:|------------:|----------:|
| ridge: median + indicators                                          |  100500 |      0.7049 |    0.4877 |
| ridge: median, NO indicators                                        |  100500 |      0.7105 |    0.4795 |
| ridge: ICT dropped                                                  |  100500 |      0.7058 |    0.4865 |
| hgb: native NaN                                                     |  100500 |      0.6436 |    0.5729 |
| hgb: ICT dropped                                                    |  100500 |      0.6442 |    0.5722 |
| COMPLETE-CASE (ICT observed): ridge with ICT                        |   32525 |      0.7466 |    0.2868 |
| COMPLETE-CASE (ICT observed): ridge without ICT                     |   32525 |      0.7471 |    0.2859 |
| ridge: ICT-missingness indicator ONLY (is missingness informative?) |  100500 |      0.9849 |   -0.0001 |