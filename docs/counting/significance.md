# Counting results and paired significance

Test split: 652 images, identical order for all models.

## Per-model metrics

| Model | MAE | RMSE | R2 | Bias |
|---|---|---|---|---|
| csrnet | 5.2322 | 7.7887 | 0.8811 | +0.1094 |
| mcnn | 5.6817 | 8.2179 | 0.8677 | -2.0377 |
| transcrowd_gap_final | 12.2980 | 16.7656 | 0.4493 | +1.0053 |
| transcrowd_token_final | 12.6306 | 17.6373 | 0.3905 | -1.4633 |
| csnet_final | 4.2455 | 6.1949 | 0.9248 | -1.0597 |
| p2pnet_final | 7.3021 | 10.7707 | 0.7727 | -0.8788 |
| yolo11s_final | 5.6503 | 9.2061 | 0.8340 | -0.9908 |
| fcos_r50_final | 17.4954 | 23.8155 | -0.1112 | -1.6917 |
| tasselnetv2_final | 4.5771 | 7.2252 | 0.8977 | -1.6935 |

## Pairwise paired tests (A - B)

| A | B | dMAE | 95% CI | Wilcoxon p | Interpretation |
|---|---|---|---|---|---|
| csrnet | mcnn | -0.4495 | [-0.8112, -0.0814] | 2.226e-02 | significant (p<0.05) |
| csrnet | transcrowd_gap_final | -7.0658 | [-7.8760, -6.2739] | 7.026e-59 | significant (p<0.01) |
| csrnet | transcrowd_token_final | -7.3984 | [-8.2640, -6.5509] | 1.671e-57 | significant (p<0.01) |
| csrnet | csnet_final | +0.9868 | [+0.5965, +1.3947] | 3.068e-05 | significant (p<0.01) |
| csrnet | p2pnet_final | -2.0699 | [-2.5704, -1.5839] | 1.400e-14 | significant (p<0.01) |
| csrnet | yolo11s_final | -0.4181 | [-0.8902, +0.0430] | 8.856e-01 | not significant |
| csrnet | fcos_r50_final | -12.2632 | [-13.4053, -11.1588] | 5.787e-79 | significant (p<0.01) |
| csrnet | tasselnetv2_final | +0.6551 | [+0.3282, +0.9846] | 1.581e-03 | significant (p<0.01) |
| mcnn | transcrowd_gap_final | -6.6163 | [-7.4276, -5.8155] | 7.441e-50 | significant (p<0.01) |
| mcnn | transcrowd_token_final | -6.9489 | [-7.8138, -6.1113] | 2.558e-49 | significant (p<0.01) |
| mcnn | csnet_final | +1.4362 | [+1.0605, +1.8327] | 5.885e-12 | significant (p<0.01) |
| mcnn | p2pnet_final | -1.6205 | [-2.1183, -1.1455] | 6.192e-09 | significant (p<0.01) |
| mcnn | yolo11s_final | +0.0314 | [-0.4477, +0.5011] | 9.477e-02 | not significant |
| mcnn | fcos_r50_final | -11.8137 | [-12.8743, -10.7791] | 3.963e-78 | significant (p<0.01) |
| mcnn | tasselnetv2_final | +1.1046 | [+0.7233, +1.4764] | 1.331e-08 | significant (p<0.01) |
| transcrowd_gap_final | transcrowd_token_final | -0.3326 | [-0.7264, +0.0640] | 1.762e-01 | not significant |
| transcrowd_gap_final | csnet_final | +8.0525 | [+7.2654, +8.8596] | 3.183e-72 | significant (p<0.01) |
| transcrowd_gap_final | p2pnet_final | +4.9958 | [+4.1905, +5.8029] | 1.668e-28 | significant (p<0.01) |
| transcrowd_gap_final | yolo11s_final | +6.6477 | [+5.8848, +7.4193] | 5.158e-53 | significant (p<0.01) |
| transcrowd_gap_final | fcos_r50_final | -5.1974 | [-6.4686, -3.9670] | 9.951e-14 | significant (p<0.01) |
| transcrowd_gap_final | tasselnetv2_final | +7.7208 | [+6.9297, +8.5414] | 3.232e-65 | significant (p<0.01) |
| transcrowd_token_final | csnet_final | +8.3851 | [+7.5376, +9.2572] | 3.576e-71 | significant (p<0.01) |
| transcrowd_token_final | p2pnet_final | +5.3284 | [+4.4907, +6.1658] | 4.443e-28 | significant (p<0.01) |
| transcrowd_token_final | yolo11s_final | +6.9803 | [+6.1787, +7.7813] | 9.679e-53 | significant (p<0.01) |
| transcrowd_token_final | fcos_r50_final | -4.8648 | [-6.1099, -3.6375] | 7.892e-14 | significant (p<0.01) |
| transcrowd_token_final | tasselnetv2_final | +8.0534 | [+7.2012, +8.9372] | 5.046e-62 | significant (p<0.01) |
| csnet_final | p2pnet_final | -3.0567 | [-3.5718, -2.5729] | 2.107e-31 | significant (p<0.01) |
| csnet_final | yolo11s_final | -1.4048 | [-1.8906, -0.9410] | 4.727e-05 | significant (p<0.01) |
| csnet_final | fcos_r50_final | -13.2499 | [-14.3846, -12.1427] | 2.057e-87 | significant (p<0.01) |
| csnet_final | tasselnetv2_final | -0.3317 | [-0.6832, +0.0051] | 1.086e-01 | not significant |
| p2pnet_final | yolo11s_final | +1.6518 | [+1.1242, +2.1871] | 8.869e-12 | significant (p<0.01) |
| p2pnet_final | fcos_r50_final | -10.1933 | [-11.2531, -9.1564] | 8.639e-63 | significant (p<0.01) |
| p2pnet_final | tasselnetv2_final | +2.7250 | [+2.2589, +3.2206] | 8.678e-27 | significant (p<0.01) |
| yolo11s_final | fcos_r50_final | -11.8451 | [-12.8758, -10.8190] | 6.090e-77 | significant (p<0.01) |
| yolo11s_final | tasselnetv2_final | +1.0732 | [+0.6220, +1.5318] | 1.818e-03 | significant (p<0.01) |
| fcos_r50_final | tasselnetv2_final | +12.9183 | [+11.8041, +14.0687] | 1.552e-83 | significant (p<0.01) |

> dMAE < 0 means A has the lower error. The bootstrap CI is the uncertainty of the gap over the 652 test images; if it straddles 0 the two models are not distinguishable on this split alone.

