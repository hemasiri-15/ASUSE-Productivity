| spec                                               |   n_features |   val_wRMSE |   delta_vs_all |   delta_lo |   delta_hi |
|:---------------------------------------------------|-------------:|------------:|---------------:|-----------:|-----------:|
| all                                                |           41 |      0.6399 |       nan      |   nan      |   nan      |
| drop_establishment                                 |           11 |      0.7463 |         0.1064 |     0.0953 |     0.1168 |
| only_establishment                                 |           30 |      0.7039 |         0.0640 |     0.0572 |     0.0712 |
| drop_workforce                                     |           39 |      0.6598 |         0.0199 |     0.0165 |     0.0232 |
| only_workforce                                     |            2 |      0.8642 |         0.2243 |     0.2036 |     0.2451 |
| drop_finance                                       |           38 |      0.6431 |         0.0032 |     0.0019 |     0.0045 |
| only_finance                                       |            3 |      0.9379 |         0.2980 |     0.2736 |     0.3215 |
| drop_capital                                       |           38 |      0.6751 |         0.0352 |     0.0306 |     0.0405 |
| only_capital                                       |            3 |      0.8198 |         0.1799 |     0.1639 |     0.1939 |
| drop_ict                                           |           38 |      0.6409 |         0.0010 |    -0.0003 |     0.0023 |
| only_ict                                           |            3 |      0.9343 |         0.2944 |     0.2701 |     0.3172 |
| cumulative_establishment                           |           30 |      0.7039 |         0.0640 |     0.0572 |     0.0712 |
| cumulative_establishment+workforce                 |           32 |      0.6852 |         0.0453 |     0.0400 |     0.0511 |
| cumulative_establishment+workforce+finance         |           35 |      0.6775 |         0.0377 |     0.0324 |     0.0428 |
| cumulative_establishment+workforce+finance+capital |           38 |      0.6409 |         0.0010 |    -0.0003 |     0.0023 |