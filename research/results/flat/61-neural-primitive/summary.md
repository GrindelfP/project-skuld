# External evaluation

SHA-256 of predictions.json is `8d46ccadc5ed0263a25e9cbcff1f8948fccb3e23f8e8ace6d1510745547de3be`.
Seeds are [1021, 2053, 3067, 4091, 5119, 6151]. Each paired Student interval uses the seed means over eight dependent channels.
The intervals are descriptive. The capped comparison discounts near-roundoff gains by the full network.
Both reference checks use 55 decimal digits of arithmetic and the binary constants from physics.py.
Relative changes under refinement and between formulas are empirical diagnostics, not rigorous bounds.

## T = 80

Maximum relative changes under refinement are 2.75e-29 for the physical simplex (orders 34, 44) and 7.75e-55 for the erf reduction (orders 64, 88). The two finer estimates differ by at most 1.51e-41 in relative terms.

| Mode | Relative digits, min / mean / max | Worst relative error | ≥10 digits |
|---|---|---|---|
| features | 13.77481 / 14.81235 / 16.14148 | 1.679536e-14 | 48/48 |
| frozen | 0.08859 / 0.55301 / 1.77541 | 0.8154671 | 0/48 |
| full | 13.82626 / 14.81283 / 17.02035 | 1.491893e-14 | 48/48 |
| head_ls | 0.11439 / 0.61008 / 1.90997 | 0.7684388 | 0/48 |
| plain | 14.07241 / 14.90592 / 16.86559 | 8.464347e-15 | 48/48 |
| polynomial | 14.75182 / 15.22941 / 17.02035 | 1.770846e-15 | 48/48 |

| Control | Paired S ± SD [95% CI] | Wins | S with full capped at 12 digits ± SD [95% CI] |
|---|---|---|---|
| features | 0.00048 ± 0.12778 [-0.13361, 0.13458] | 22/48 | -2.81235 ± 0.49118 [-3.32781, -2.29689] |
| frozen | 14.25982 ± 0.70591 [13.51902, 15.00062] | 48/48 | 11.44699 ± 0.56124 [10.85800, 12.03598] |
| head_ls | 14.20275 ± 0.73318 [13.43333, 14.97218] | 48/48 | 11.38992 ± 0.59066 [10.77006, 12.00978] |
| plain | -0.09309 ± 0.06784 [-0.16429, -0.02190] | 8/48 | -2.90592 ± 0.48254 [-3.41232, -2.39952] |
| polynomial | -0.41658 ± 0.45646 [-0.89561, 0.06245] | 11/48 | -3.22941 ± 0.09250 [-3.32648, -3.13233] |

| Integral | Full digits, min / mean / max | Worst relative error | Mean gain vs frozen |
|---|---|---|---|
| I_1 | 14.34087 / 15.24374 / 17.02035 | 4.561707e-15 | 14.65784 |
| I_2 | 14.27415 / 15.06670 / 15.83557 | 5.319276e-15 | 14.48732 |
| I_3 | 14.27415 / 15.06670 / 15.83557 | 5.319276e-15 | 14.48732 |
| I_4 | 14.17053 / 14.92288 / 15.76770 | 6.752564e-15 | 14.42990 |
| I_5 | 14.16421 / 14.84921 / 16.86559 | 6.851585e-15 | 14.27964 |
| I_6 | 13.96876 / 14.50038 / 15.34393 | 1.074572e-14 | 13.93439 |
| I_7 | 13.96876 / 14.50038 / 15.34393 | 1.074572e-14 | 13.93439 |
| I_8 | 13.82626 / 14.35266 / 15.08924 | 1.491893e-14 | 13.86777 |

## T = 76.5

Maximum relative changes under refinement are 6.8e-30 for the physical simplex (orders 34, 44) and 4.69e-55 for the erf reduction (orders 64, 88). The two finer estimates differ by at most 2.39e-42 in relative terms.

| Mode | Relative digits, min / mean / max | Worst relative error | ≥10 digits |
|---|---|---|---|
| features | 13.92895 / 14.88287 / 16.04769 | 1.177742e-14 | 48/48 |
| frozen | 0.08918 / 0.56765 / 1.83342 | 0.8143629 | 0/48 |
| full | 13.93441 / 14.81723 / 16.04769 | 1.163033e-14 | 48/48 |
| head_ls | 0.11523 / 0.62522 / 1.96948 | 0.766948 | 0/48 |
| plain | 14.04762 / 14.97157 / 16.97433 | 8.961585e-15 | 48/48 |
| polynomial | 14.66828 / 15.26577 / 17.23371 | 2.146453e-15 | 48/48 |

| Control | Paired S ± SD [95% CI] | Wins | S with full capped at 12 digits ± SD [95% CI] |
|---|---|---|---|
| features | -0.06564 ± 0.14241 [-0.21509, 0.08382] | 17/48 | -2.88287 ± 0.43415 [-3.33848, -2.42726] |
| frozen | 14.24958 ± 0.66828 [13.54826, 14.95090] | 48/48 | 11.43235 ± 0.58230 [10.82126, 12.04344] |
| head_ls | 14.19201 ± 0.70120 [13.45615, 14.92787] | 48/48 | 11.37478 ± 0.61104 [10.73353, 12.01602] |
| plain | -0.15433 ± 0.23297 [-0.39882, 0.09015] | 14/48 | -2.97157 ± 0.49698 [-3.49311, -2.45002] |
| polynomial | -0.44854 ± 0.47362 [-0.94557, 0.04849] | 10/48 | -3.26577 ± 0.35373 [-3.63699, -2.89455] |

| Integral | Full digits, min / mean / max | Worst relative error | Mean gain vs frozen |
|---|---|---|---|
| I_1 | 14.42082 / 15.10530 / 15.85083 | 3.794713e-15 | 14.50597 |
| I_2 | 14.24148 / 15.13555 / 16.04769 | 5.734874e-15 | 14.54190 |
| I_3 | 14.24148 / 15.13555 / 16.04769 | 5.734874e-15 | 14.54190 |
| I_4 | 14.23607 / 15.00038 / 15.61797 | 5.806744e-15 | 14.49244 |
| I_5 | 14.22067 / 14.67116 / 15.28909 | 6.016294e-15 | 14.08728 |
| I_6 | 14.17255 / 14.50520 / 15.10712 | 6.721254e-15 | 13.92407 |
| I_7 | 14.17255 / 14.50520 / 15.10712 | 6.721254e-15 | 13.92407 |
| I_8 | 13.93441 / 14.47952 / 15.13977 | 1.163033e-14 | 13.97904 |
