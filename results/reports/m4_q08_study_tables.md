# Q-08 study results tables (run `R20261227-125815-m4-q08-v1-q08_study-8e76`)

Protocol `m4-q08-v1`, code `a6dfc6d219` (dirty=False); 2016 cases, 0 failed. Rates in %, equal-weight over 7 systems, 95% stratified cluster-bootstrap CIs.

## Headline: exact support recovery

| setting | α | none | norm_normalized | norm_physical |
|---|---|---|---|---|
| default | 0 | 31.8 [30.4, 33.2] | 23.6 [22.6, 24.5] | 31.8 [30.5, 33.1] |
| default | 0.05 | 27.7 [26.2, 29.1] | 0.0 [0.0, 0.0] | 4.3 [2.8, 5.9] |
| selected | 0 | 36.2 [34.7, 37.7] | 46.3 [44.3, 48.3] | 36.2 [34.7, 37.7] |
| selected | 0.05 | 30.4 [28.6, 32.0] | 6.4 [5.5, 7.4] | 6.4 [5.2, 7.6] |

## Primary contrasts (difference in exact-recovery rate, percentage points)

| id | A | B | rate A | rate B | A − B [95% CI] | p (sign-flip) | p Holm | reject |
|---|---|---|---|---|---|---|---|---|
| C1 | `norm_normalized|a=0.05|default` | `none|a=0.05|default` | 0.0 | 27.7 | -27.7 [-29.1, -26.1] | 5e-05 | 0.0004 | yes |
| C2 | `norm_physical|a=0.05|default` | `norm_normalized|a=0.05|default` | 4.3 | 0.0 | +4.3 [2.8, 5.9] | 0.00035 | 0.001 | yes |
| C3 | `norm_physical|a=0|default` | `norm_normalized|a=0|default` | 31.8 | 23.6 | +8.2 [6.8, 9.7] | 0.0008 | 0.0016 | yes |
| C4 | `norm_normalized|a=0|default` | `norm_normalized|a=0.05|default` | 23.6 | 0.0 | +23.6 [22.6, 24.5] | 5e-05 | 0.0004 | yes |
| C5 | `norm_physical|a=0|default` | `norm_physical|a=0.05|default` | 31.8 | 4.3 | +27.5 [25.7, 29.3] | 5e-05 | 0.0004 | yes |
| C6 | `norm_physical|a=0.05|selected` | `norm_normalized|a=0.05|selected` | 6.4 | 6.4 | -0.0 [-1.3, 1.4] | 1 | 1 | no |
| C7 | `norm_physical|a=0|selected` | `norm_normalized|a=0|selected` | 36.2 | 46.3 | -10.1 [-11.5, -8.6] | 5e-05 | 0.0004 | yes |
| C8 | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | 30.4 | 6.4 | +24.0 [22.5, 25.4] | 5e-05 | 0.0004 | yes |

## Exploratory contrasts

| A | B | A − B [95% CI] |
|---|---|---|
| `norm_physical|a=0|default` | `none|a=0|default` | +0.0 [0.0, 0.0] |
| `none|a=0|default` | `norm_normalized|a=0|default` | +8.2 [6.7, 9.7] |
| `norm_physical|a=0.05|default` | `none|a=0.05|default` | -23.4 [-25.3, -21.3] |
| `none|a=0.05|default` | `norm_normalized|a=0.05|default` | +27.7 [26.1, 29.1] |
| `norm_physical|a=0|selected` | `none|a=0|selected` | +0.0 [0.0, 0.0] |
| `none|a=0|selected` | `norm_normalized|a=0|selected` | -10.1 [-11.5, -8.6] |
| `norm_physical|a=0.05|selected` | `none|a=0.05|selected` | -24.0 [-25.8, -22.1] |
| `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | +24.0 [22.5, 25.4] |
| `none|a=0|selected` | `none|a=0|default` | +4.4 [2.4, 6.3] |
| `none|a=0.05|selected` | `none|a=0.05|default` | +2.7 [0.8, 4.5] |
| `norm_normalized|a=0|selected` | `norm_normalized|a=0|default` | +22.7 [20.8, 24.6] |
| `norm_normalized|a=0.05|selected` | `norm_normalized|a=0.05|default` | +6.4 [5.5, 7.4] |
| `norm_physical|a=0|selected` | `norm_physical|a=0|default` | +4.4 [2.4, 6.3] |
| `norm_physical|a=0.05|selected` | `norm_physical|a=0.05|default` | +2.1 [0.6, 3.7] |

## By system (exact recovery %, CI over the system's 8 seeds)

| system | `none|a=0|default` | `norm_normalized|a=0|default` | `norm_physical|a=0|default` | `none|a=0.05|default` | `norm_normalized|a=0.05|default` | `norm_physical|a=0.05|default` | `none|a=0|selected` | `norm_normalized|a=0|selected` | `norm_physical|a=0|selected` | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | `norm_physical|a=0.05|selected` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| oscillator | 58.0 | 37.5 | 58.0 | 47.2 | 0.0 | 21.5 | 44.8 | 45.8 | 44.8 | 33.3 | 12.5 | 16.3 |
| lorenz | 20.8 | 0.0 | 20.8 | 20.8 | 0.0 | 0.0 | 30.6 | 43.1 | 30.6 | 28.1 | 0.0 | 0.0 |
| van_der_pol | 33.0 | 30.9 | 33.0 | 32.3 | 0.0 | 3.1 | 46.9 | 59.7 | 46.9 | 40.6 | 1.7 | 18.1 |
| duffing | 25.7 | 45.1 | 25.7 | 27.4 | 0.0 | 5.6 | 32.6 | 42.0 | 32.6 | 27.4 | 25.0 | 7.3 |
| lotka_volterra | 45.1 | 24.7 | 45.1 | 40.6 | 0.0 | 0.0 | 49.3 | 62.8 | 49.3 | 52.1 | 5.6 | 3.1 |
| hopf | 13.5 | 22.6 | 13.5 | 0.0 | 0.0 | 0.0 | 28.8 | 34.4 | 28.8 | 10.4 | 0.0 | 0.0 |
| rossler | 26.4 | 4.2 | 26.4 | 25.3 | 0.0 | 0.0 | 20.5 | 36.1 | 20.5 | 20.5 | 0.0 | 0.0 |

## By noise (exact recovery %, 95% CI)

| noise | `none|a=0|default` | `norm_normalized|a=0|default` | `norm_physical|a=0|default` | `none|a=0.05|default` | `norm_normalized|a=0.05|default` | `norm_physical|a=0.05|default` | `none|a=0|selected` | `norm_normalized|a=0|selected` | `norm_physical|a=0|selected` | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | `norm_physical|a=0.05|selected` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 47.8 [47.6, 48.2] | 66.5 [64.5, 68.3] | 47.8 [47.6, 48.2] | 35.5 [33.9, 37.1] | 0.0 [0.0, 0.0] | 5.2 [3.2, 7.1] | 48.6 [44.8, 52.4] | 65.9 [60.9, 71.0] | 48.6 [44.6, 52.6] | 32.7 [29.6, 35.9] | 4.0 [3.2, 5.0] | 6.2 [4.6, 7.7] |
| 0.001 | 40.7 [38.3, 43.1] | 24.8 [22.0, 27.6] | 40.7 [38.3, 42.9] | 34.5 [32.7, 36.3] | 0.0 [0.0, 0.0] | 5.0 [3.2, 6.9] | 63.5 [60.5, 66.3] | 80.6 [77.4, 83.5] | 63.5 [60.5, 66.5] | 54.2 [51.0, 57.1] | 11.3 [9.9, 12.9] | 12.1 [9.5, 14.9] |
| 0.01 | 28.0 [25.0, 30.6] | 3.0 [2.0, 4.0] | 28.0 [25.2, 30.6] | 29.2 [27.0, 31.2] | 0.0 [0.0, 0.0] | 4.4 [2.8, 6.0] | 29.0 [26.0, 31.9] | 33.3 [29.2, 37.5] | 29.0 [25.8, 32.1] | 29.8 [26.8, 32.7] | 7.7 [6.0, 9.5] | 7.1 [5.4, 9.1] |
| 0.05 | 10.7 [8.5, 12.9] | 0.0 [0.0, 0.0] | 10.7 [8.5, 12.9] | 11.5 [9.3, 13.7] | 0.0 [0.0, 0.0] | 2.8 [1.6, 4.0] | 3.8 [2.0, 5.8] | 5.4 [3.2, 7.5] | 3.8 [2.0, 5.8] | 4.8 [3.0, 6.5] | 2.6 [1.4, 3.6] | 0.2 [0.0, 0.6] |

## By n_steps_factor (exact recovery %, 95% CI)

| n_steps_factor | `none|a=0|default` | `norm_normalized|a=0|default` | `norm_physical|a=0|default` | `none|a=0.05|default` | `norm_normalized|a=0.05|default` | `norm_physical|a=0.05|default` | `none|a=0|selected` | `norm_normalized|a=0|selected` | `norm_physical|a=0|selected` | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | `norm_physical|a=0.05|selected` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 22.3 [20.8, 24.0] | 17.7 [16.5, 18.9] | 22.3 [20.7, 23.8] | 18.6 [16.7, 20.5] | 0.0 [0.0, 0.0] | 0.7 [0.0, 1.8] | 32.1 [30.1, 34.2] | 37.5 [35.3, 39.7] | 32.1 [30.1, 34.2] | 25.6 [23.4, 27.8] | 0.7 [0.0, 1.8] | 3.0 [1.8, 4.2] |
| 1.0 | 34.5 [32.7, 36.5] | 26.0 [24.9, 27.2] | 34.5 [32.7, 36.5] | 30.4 [28.3, 32.4] | 0.0 [0.0, 0.0] | 5.8 [3.7, 8.0] | 37.6 [35.4, 39.9] | 51.0 [48.1, 53.9] | 37.6 [35.4, 39.9] | 32.3 [29.6, 34.7] | 8.8 [7.4, 10.3] | 7.7 [6.2, 9.2] |
| 4.0 | 38.5 [36.8, 40.3] | 26.9 [25.1, 28.6] | 38.5 [36.6, 40.3] | 34.1 [32.3, 35.7] | 0.0 [0.0, 0.0] | 6.4 [4.2, 8.6] | 38.8 [36.6, 41.2] | 50.3 [47.6, 53.1] | 38.8 [36.6, 41.1] | 33.2 [31.0, 35.4] | 9.7 [8.2, 11.2] | 8.5 [6.7, 10.7] |

## By state_scale_base (exact recovery %, 95% CI)

| state_scale_base | `none|a=0|default` | `norm_normalized|a=0|default` | `norm_physical|a=0|default` | `none|a=0.05|default` | `norm_normalized|a=0.05|default` | `norm_physical|a=0.05|default` | `none|a=0|selected` | `norm_normalized|a=0|selected` | `norm_physical|a=0|selected` | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | `norm_physical|a=0.05|selected` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0.1 | 15.0 [13.1, 17.0] | 28.7 [27.2, 30.2] | 15.0 [13.1, 16.8] | 6.7 [3.9, 9.2] | 0.0 [0.0, 0.0] | 0.1 [0.0, 0.4] | 25.7 [23.8, 27.7] | 41.4 [39.1, 43.7] | 25.7 [23.8, 27.7] | 10.0 [7.3, 12.2] | 0.1 [0.0, 0.4] | 0.1 [0.0, 0.4] |
| 1.0 | 68.8 [66.2, 71.4] | 26.0 [24.9, 27.2] | 68.8 [66.1, 71.3] | 64.7 [62.6, 66.8] | 0.0 [0.0, 0.0] | 11.0 [7.4, 14.9] | 48.7 [46.4, 51.0] | 48.4 [46.3, 50.5] | 48.7 [46.4, 51.0] | 51.2 [48.7, 53.7] | 12.4 [9.7, 15.2] | 16.4 [14.0, 18.8] |
| 10.0 | 11.6 [9.8, 13.4] | 15.9 [14.6, 17.3] | 11.6 [10.0, 13.5] | 11.6 [10.0, 13.4] | 0.0 [0.0, 0.0] | 1.8 [0.1, 4.0] | 34.2 [31.7, 36.9] | 49.1 [46.7, 51.3] | 34.2 [31.7, 36.9] | 29.9 [26.9, 32.7] | 6.7 [6.2, 7.1] | 2.7 [0.7, 4.9] |

## Noise × sample size (exact recovery %, point estimates)

| cell | `none|a=0|default` | `norm_normalized|a=0|default` | `norm_physical|a=0|default` | `none|a=0.05|default` | `norm_normalized|a=0.05|default` | `norm_physical|a=0.05|default` | `none|a=0|selected` | `norm_normalized|a=0|selected` | `norm_physical|a=0|selected` | `none|a=0.05|selected` | `norm_normalized|a=0.05|selected` | `norm_physical|a=0.05|selected` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| noise=0,N×0.25 | 48.2 | 69.0 | 48.2 | 32.7 | 0.0 | 1.2 | 69.6 | 82.1 | 69.6 | 41.7 | 0.6 | 3.0 |
| noise=0,N×1 | 47.6 | 67.3 | 47.6 | 36.3 | 0.0 | 7.1 | 44.6 | 69.0 | 44.6 | 33.9 | 5.4 | 7.7 |
| noise=0,N×4 | 47.6 | 63.1 | 47.6 | 37.5 | 0.0 | 7.1 | 31.5 | 46.4 | 31.5 | 22.6 | 6.0 | 7.7 |
| noise=0.001,N×0.25 | 30.4 | 1.8 | 30.4 | 29.2 | 0.0 | 1.2 | 45.8 | 57.7 | 45.8 | 44.0 | 1.8 | 6.0 |
| noise=0.001,N×1 | 45.8 | 35.7 | 45.8 | 36.9 | 0.0 | 7.1 | 69.6 | 89.3 | 69.6 | 57.1 | 16.1 | 14.9 |
| noise=0.001,N×4 | 45.8 | 36.9 | 45.8 | 37.5 | 0.0 | 6.5 | 75.0 | 94.6 | 75.0 | 61.3 | 16.1 | 15.5 |
| noise=0.01,N×0.25 | 10.7 | 0.0 | 10.7 | 12.5 | 0.0 | 0.6 | 11.9 | 10.1 | 11.9 | 15.5 | 0.6 | 3.0 |
| noise=0.01,N×1 | 33.3 | 1.2 | 33.3 | 35.7 | 0.0 | 6.0 | 33.9 | 39.3 | 33.9 | 33.9 | 10.7 | 8.3 |
| noise=0.01,N×4 | 39.9 | 7.7 | 39.9 | 39.3 | 0.0 | 6.5 | 41.1 | 50.6 | 41.1 | 39.9 | 11.9 | 10.1 |
| noise=0.05,N×0.25 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 1.2 | 0.0 | 1.2 | 1.2 | 0.0 | 0.0 |
| noise=0.05,N×1 | 11.3 | 0.0 | 11.3 | 12.5 | 0.0 | 3.0 | 2.4 | 6.5 | 2.4 | 4.2 | 3.0 | 0.0 |
| noise=0.05,N×4 | 20.8 | 0.0 | 20.8 | 22.0 | 0.0 | 5.4 | 7.7 | 9.5 | 7.7 | 8.9 | 4.8 | 0.6 |

## Secondary metrics (pooled over datasets)

| config | F1 [CI] | mean FP | mean FN | median #active | median coef rel err | median test deriv NRMSE | median rollout NRMSE h0.1 | rollout failure | median τ [q10, q90] |
|---|---|---|---|---|---|---|---|---|---|
| `none|a=0|default` | 0.770 [0.761, 0.779] | 2.47 | 0.95 | 6 | 0.0264 | 0.229 | 0.0775 | 0.115 | 0.1 [0.05, 0.1] |
| `norm_normalized|a=0|default` | 0.627 [0.622, 0.633] | 9.20 | 0.06 | 12 | 0.0424 | 0.00539 | 0.00619 | 0.089 | 0.1 [0.05, 0.1] |
| `norm_physical|a=0|default` | 0.770 [0.761, 0.779] | 2.47 | 0.95 | 6 | 0.0264 | 0.229 | 0.0775 | 0.115 | 0.1 [0.05, 0.1] |
| `none|a=0.05|default` | 0.748 [0.736, 0.760] | 2.29 | 1.18 | 5 | 0.0245 | 0.228 | 0.087 | 0.077 | 0.1 [0.05, 0.1] |
| `norm_normalized|a=0.05|default` | 0.452 [0.445, 0.458] | 13.30 | 0.25 | 18 | 0.0605 | 0.00923 | 0.00821 | 0.080 | 0.1 [0.05, 0.1] |
| `norm_physical|a=0.05|default` | 0.562 [0.539, 0.584] | 4.67 | 1.64 | 7 | 0.218 | 0.302 | 0.197 | 0.113 | 0.1 [0.05, 0.1] |
| `none|a=0|selected` | 0.750 [0.739, 0.762] | 1.93 | 0.97 | 6 | 0.00659 | 0.00154 | 0.00216 | 0.042 | 0.0748 [0.000711, 1.04] |
| `norm_normalized|a=0|selected` | 0.776 [0.762, 0.790] | 1.27 | 1.11 | 4 | 0.00329 | 0.00166 | 0.00246 | 0.042 | 6.98 [0.0421, 358] |
| `norm_physical|a=0|selected` | 0.750 [0.738, 0.762] | 1.93 | 0.97 | 6 | 0.00659 | 0.00154 | 0.00216 | 0.042 | 0.0748 [0.000711, 1.04] |
| `none|a=0.05|selected` | 0.742 [0.730, 0.754] | 2.52 | 0.91 | 6 | 0.00684 | 0.00165 | 0.00243 | 0.033 | 0.0798 [0.00102, 0.812] |
| `norm_normalized|a=0.05|selected` | 0.598 [0.586, 0.611] | 5.14 | 1.10 | 8 | 0.0251 | 0.00597 | 0.00692 | 0.038 | 6.96 [0.214, 246] |
| `norm_physical|a=0.05|selected` | 0.607 [0.594, 0.619] | 5.27 | 0.94 | 9 | 0.0202 | 0.00312 | 0.00368 | 0.044 | 0.0555 [0.0033, 0.548] |

## Oracle pool coverage (some candidate threshold gives the exact support)

| arm, α | oracle exact % [CI] |
|---|---|
| `none|a=0` | 53.7 [52.1, 55.3] |
| `none|a=0.05` | 44.5 [42.4, 46.5] |
| `norm_normalized|a=0` | 62.6 [60.8, 64.5] |
| `norm_normalized|a=0.05` | 11.5 [10.3, 12.8] |
| `norm_physical|a=0` | 53.7 [52.1, 55.3] |
| `norm_physical|a=0.05` | 11.7 [9.4, 14.1] |

## Mechanism diagnostics (first STLSQ iterate at the default threshold)

| arm, α | mean frac. false terms kept | mean frac. true terms kept |
|---|---|---|
| `none|a=0` | 0.259 | 0.894 |
| `none|a=0.05` | 0.249 | 0.858 |
| `norm_normalized|a=0` | 0.618 | 0.994 |
| `norm_normalized|a=0.05` | 0.886 | 0.970 |
| `norm_physical|a=0` | 0.259 | 0.894 |
| `norm_physical|a=0.05` | 0.364 | 0.776 |

```
{
 "frac_datasets_any_true_below_tau_physical": 0.23809523809523808,
 "frac_datasets_any_true_below_tau_normalized": 0.015873015873015872,
 "median_min_true_normalized_over_tau_by_size": {
  "0.25": 46.77592773088389,
  "1.0": 92.60128060311129,
  "4.0": 161.66806865616894
 },
 "median_col_norm_ratio_max_over_min": 745.002612900313,
 "median_col_norm_min": 11.084425196780902,
 "median_col_norm_max": 899.9540958983455
}
```

Median selected threshold (arm's own units), unscaled datasets:

```
{
 "none|a=0.05|Nx0.25": 0.381384496183043,
 "none|a=0.05|Nx1": 0.2085072450265002,
 "none|a=0.05|Nx4": 0.18364247854190008,
 "none|a=0|Nx0.25": 0.44774211755824883,
 "none|a=0|Nx1": 0.16962429962943074,
 "none|a=0|Nx4": 0.10962921114116164,
 "norm_normalized|a=0.05|Nx0.25": 5.294349574624624,
 "norm_normalized|a=0.05|Nx1": 10.462836270559734,
 "norm_normalized|a=0.05|Nx4": 19.195420905286905,
 "norm_normalized|a=0|Nx0.25": 10.210182351533803,
 "norm_normalized|a=0|Nx1": 7.323914080042831,
 "norm_normalized|a=0|Nx4": 5.6197276183653955,
 "norm_physical|a=0.05|Nx0.25": 0.13111188364075232,
 "norm_physical|a=0.05|Nx1": 0.14988118243069098,
 "norm_physical|a=0.05|Nx4": 0.14312371018339332,
 "norm_physical|a=0|Nx0.25": 0.4477421175582471,
 "norm_physical|a=0|Nx1": 0.16962429962928058,
 "norm_physical|a=0|Nx4": 0.109629211141161
}
```

Gram spectrum of the training library (seed 11, default size, clean):

```
{
 "oscillator": {
  "normalized_eig_min": 0.13309222199099768,
  "normalized_eig_max": 2.2673407334567286,
  "normalized_n_eig_below_0.05": 0,
  "P": 6,
  "physical_eig_min": 83.0658026375122,
  "physical_diag_min": 149.16848471988308
 },
 "lorenz": {
  "normalized_eig_min": 0.0004150790820182661,
  "normalized_eig_max": 4.77881018931893,
  "normalized_n_eig_below_0.05": 4,
  "P": 10,
  "physical_eig_min": 31.804332271919037,
  "physical_diag_min": 5000.0
 },
 "van_der_pol": {
  "normalized_eig_min": 0.0036169646646096324,
  "normalized_eig_max": 2.8639481489450787,
  "normalized_n_eig_below_0.05": 3,
  "P": 10,
  "physical_eig_min": 16.65133253886524,
  "physical_diag_min": 2000.0000000000002
 },
 "duffing": {
  "normalized_eig_min": 0.06986626335256649,
  "normalized_eig_max": 3.715185330944495,
  "normalized_n_eig_below_0.05": 0,
  "P": 10,
  "physical_eig_min": 9.486024947073792,
  "physical_diag_min": 44.9604421838848
 },
 "lotka_volterra": {
  "normalized_eig_min": 0.00025390032486422975,
  "normalized_eig_max": 4.961093697845249,
  "normalized_n_eig_below_0.05": 3,
  "P": 6,
  "physical_eig_min": 1.785072104969928,
  "physical_diag_min": 2000.0000000000002
 },
 "hopf": {
  "normalized_eig_min": 8.039535908853478e-05,
  "normalized_eig_max": 2.9812755453761044,
  "normalized_n_eig_below_0.05": 3,
  "P": 10,
  "physical_eig_min": 0.017894766989673905,
  "physical_diag_min": 17.79873469533421
 },
 "rossler": {
  "normalized_eig_min": 0.015264404259120425,
  "normalized_eig_max": 3.803520325895356,
  "normalized_n_eig_below_0.05": 1,
  "P": 10,
  "physical_eig_min": 836.4670247988544,
  "physical_diag_min": 5000.0
 }
}
```

## H2 equivalence (none vs norm_physical)

```
{
 "alpha0_variants": 43488,
 "alpha0_identical_support": 43488,
 "alpha0_frac_identical": 1.0,
 "alpha0_coef_maxrel_diff_median": 3.538787831056512e-16,
 "alpha0_coef_maxrel_diff_q99": 2.611979118584338e-11,
 "alpha0_coef_maxrel_diff_max": 4.712900932749004e-09,
 "alpha005_variants": 43488,
 "alpha005_frac_identical": 0.14935154525386313
}
```

## Pipeline and M3 checks

```
{"n": 24192, "max_abs_diff": 0.0}
{
 "m3_run": "R20261227-033152-m3-differential-v1-candidate-57de",
 "n": 28,
 "all_support_equal": true,
 "all_metrics_equal": true,
 "max_coef_rel_diff": 4.680284708245321e-12
}
```


## Cost

```
{
 "worker_s_total": 2964.6830898835324,
 "worker_s_median": 0.7235913039185107,
 "worker_s_max": 15.928791298065335,
 "harness_wall_s_median": 2.0055576720042154
}
```

