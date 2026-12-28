# M6c pilot results (m6c-pilot-v1, run R20261227-230132-m6c-pilot-v1-m6c_pilot-6a55)

Cases: 180 (0 failed). Seeds: [6001, 6002, 6003, 6004, 6005, 6006, 6007, 6008, 6009, 6010].

## Primary contrasts (full-observation cells pooled; cell-stratified bootstrap over seeds; two-sided sign-flip; Holm over 4)

| id | contrast | estimate | 95% CI | p | p (Holm) |
|---|---|---|---|---|---|
| P1 | forecast score, discovery-selected minus forecasting-selected | 0.0427 | [0.0249, 0.065] | 5e-05 | 0.0002 |
| P2 | support F1, discovery-selected minus forecasting-selected | -0.0689 | [-0.0858, -0.0536] | 5e-05 | 0.0002 |
| P3a | support F1, discovery-selected minus default | 0.0926 | [0.0705, 0.113] | 5e-05 | 0.0002 |
| P3b | forecast score, default minus forecasting-selected | 0.0497 | [-0.0261, 0.112] | 0.266 | 0.266 |

## Q1 per cell (preregistered interpretation)

| cell | P1 mean | 95% CI | same-model rate | median rel. diff | verdict |
|---|---|---|---|---|---|
| duffing/full/0 | 0 | [0, 0] | 1 | 0 | supported (discovery pick also forecast-optimal: same model or equivalent) |
| duffing/full/0.01 | 0.0164 | [0, 0.0403] | 0.8 | 0 | supported (discovery pick also forecast-optimal: same model or equivalent) |
| duffing/full/0.05 | 0.152 | [0.0241, 0.356] | 0.3 | 0.241 | rejected (forecasting pick forecasts better) |
| lorenz/full/0 | 0 | [0, 0] | 1 | 0 | supported (discovery pick also forecast-optimal: same model or equivalent) |
| lorenz/full/0.01 | 0.0358 | [0.00752, 0.0799] | 0.6 | 0 | inconclusive |
| lorenz/full/0.05 | 0.0558 | [-0.0277, 0.195] | 0.7 | 0 | inconclusive |
| oscillator/full/0 | 0 | [0, 0] | 1 | 0 | supported (discovery pick also forecast-optimal: same model or equivalent) |
| oscillator/full/0.01 | 0.0755 | [0.0365, 0.117] | 0.3 | 2.96 | rejected (forecasting pick forecasts better) |
| oscillator/full/0.05 | 0.0572 | [0.000193, 0.127] | 0.5 | 0.000811 | inconclusive |
| van_der_pol/full/0 | 1.76e-05 | [6.9e-06, 2.84e-05] | 0.5 | 524 | rejected (forecasting pick forecasts better) |
| van_der_pol/full/0.01 | 0 | [0, 0] | 1 | 0 | supported (discovery pick also forecast-optimal: same model or equivalent) |
| van_der_pol/full/0.05 | 0.119 | [0.0878, 0.172] | 0 | 2.12 | rejected (forecasting pick forecasts better) |

## Arms per cell (means over seeds; score = mean capped NRMSE over horizons, lower is better; VPT in model time)

### duffing/full/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.248 | 3.75 | 0 | 0.782 | 0 | 0.625 | — | — | — | — |
| SD | 8.28e-08 | 5 | 0 | 1 | 1 | 1.55e-08 | 1.09e+03 | 4.64 | — | 0 |
| SF | 8.28e-08 | 5 | 0 | 1 | 1 | 1.55e-08 | 1.09e+03 | 4.22 | — | 0 |
| DF | 0.281 | 3.45 | 0 | — | — | — | — | — | — | — |
| B0 | 0.844 | 0.4 | 0 | — | — | — | — | — | — | — |
| B1 | 0.169 | 4.26 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.152 | 4.29 | 0 | — | — | — | — | — | 0.0101 | — |
| CXT | 8.64e-09 | 5 | 0 | — | — | — | — | — | 3.43 | — |
| CB0 | 0.34 | 1.44 | 0 | — | — | — | — | — | 0.0195 | — |
| CB1 | 0.0484 | 4.83 | 0 | — | — | — | — | — | 0.0289 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 1 | 1 | 9.15e-08 | 5 |
| one_step | 1 | 1 | 9.15e-08 | 5 |
| rollout | 1 | 1 | 9.15e-08 | 5 |
| stability | 0.507 | 0 | 1.66 | 1.79 |
| aic | 1 | 1 | 9.83e-08 | 5 |
| bic | 1 | 1 | 9.83e-08 | 5 |
| oracle_discovery | 1 | 1 | 5.01e-05 | 5 |
| oracle_forecasting | 0.867 | 0.4 | 8.85e-08 | 5 |
| SD | 1 | 1 | 9.15e-08 | 5 |
| SF | 1 | 1 | 9.15e-08 | 5 |
| default(base) | 0.782 | 0 | 0.248 | 3.77 |

Checks: same pool 1, same table 1, refit identity 1.

### duffing/full/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.25 | 3.74 | 0 | 0.782 | 0 | 0.625 | — | — | — | — |
| SD | 0.0251 | 4.98 | 0 | 0.971 | 0.8 | 0.0734 | 1.09e+03 | 4.67 | — | 0 |
| SF | 0.00868 | 5 | 0 | 1 | 1 | 0.00478 | 1.09e+03 | 4.29 | — | 0 |
| DF | 0.281 | 3.45 | 0 | — | — | — | — | — | — | — |
| B0 | 0.845 | 0.399 | 0 | — | — | — | — | — | — | — |
| B1 | 0.249 | 3.85 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.155 | 4.28 | 0 | — | — | — | — | — | 0.0103 | — |
| CXT | 0.00935 | 5 | 0 | — | — | — | — | — | 3.41 | — |
| CB0 | 0.341 | 1.43 | 0 | — | — | — | — | — | 0.0196 | — |
| CB1 | 0.147 | 4.29 | 0 | — | — | — | — | — | 0.0289 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.971 | 0.8 | 0.0251 | 4.98 |
| one_step | 0.7 | 0.1 | 0.338 | 3.28 |
| rollout | 1 | 1 | 0.00868 | 5 |
| stability | 0.573 | 0 | 0.741 | 2.45 |
| aic | 0.962 | 0.8 | 0.0244 | 4.91 |
| bic | 1 | 1 | 0.0118 | 5 |
| oracle_discovery | 1 | 1 | 0.0102 | 5 |
| oracle_forecasting | 0.989 | 0.9 | 0.00849 | 5 |
| SD | 0.971 | 0.8 | 0.0251 | 4.98 |
| SF | 1 | 1 | 0.00868 | 5 |
| default(base) | 0.782 | 0 | 0.25 | 3.77 |

Checks: same pool 1, same table 1, refit identity 1.

### duffing/full/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.268 | 3.71 | 0 | 0.782 | 0 | 0.624 | — | — | — | — |
| SD | 0.357 | 3.24 | 0 | 0.7 | 0.1 | 0.563 | 1.09e+03 | 4.75 | — | 0 |
| SF | 0.205 | 4.14 | 0 | 0.843 | 0.3 | 0.344 | 1.09e+03 | 4.36 | — | 0.2 |
| DF | 0.293 | 3.41 | 0 | — | — | — | — | — | — | — |
| B0 | 0.854 | 0.396 | 0 | — | — | — | — | — | — | — |
| B1 | 0.255 | 3.84 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.172 | 4.25 | 0 | — | — | — | — | — | 0.0106 | — |
| CXT | 0.0845 | 4.96 | 0 | — | — | — | — | — | 3.38 | — |
| CB0 | 0.351 | 1.4 | 0 | — | — | — | — | — | 0.0195 | — |
| CB1 | 0.161 | 4.22 | 0 | — | — | — | — | — | 0.0286 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.7 | 0.1 | 0.357 | 3.28 |
| one_step | 0.206 | 0 | 1.19 | 0.568 |
| rollout | 0.843 | 0.3 | 0.205 | 4.16 |
| stability | 0.573 | 0 | 0.757 | 2.45 |
| aic | 0.81 | 0.2 | 0.305 | 3.65 |
| bic | 0.733 | 0.2 | 0.333 | 3.42 |
| oracle_discovery | 1 | 1 | 0.0481 | 4.99 |
| oracle_forecasting | 0.989 | 0.9 | 0.0428 | 5 |
| SD | 0.7 | 0.1 | 0.357 | 3.28 |
| SF | 0.843 | 0.3 | 0.205 | 4.16 |
| default(base) | 0.782 | 0 | 0.268 | 3.73 |

Checks: same pool 1, same table 1, refit identity 1.

### lorenz/full/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.033 | 4.84 | 0 | 1 | 1 | 0.000222 | — | — | — | — |
| SD | 2.2e-05 | 5 | 0 | 1 | 1 | 8.72e-08 | 1.09e+03 | 12.3 | — | 0 |
| SF | 2.2e-05 | 5 | 0 | 1 | 1 | 8.72e-08 | 1.09e+03 | 11.2 | — | 0 |
| DF | 1.47 | 0.101 | 0 | — | — | — | — | — | — | — |
| B0 | 1.43 | 0.0876 | 0 | — | — | — | — | — | — | — |
| B1 | 1.39 | 0.209 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.000716 | 4 | 0 | — | — | — | — | — | 0.0903 | — |
| CXT | 0.00238 | 3.92 | 0 | — | — | — | — | — | 6.56 | — |
| CB0 | 0.932 | 0.0966 | 0 | — | — | — | — | — | 0.0819 | — |
| CB1 | 0.729 | 0.478 | 0 | — | — | — | — | — | 0.121 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 1 | 1 | 2.2e-05 | 5 |
| one_step | 1 | 1 | 0.0273 | 4.93 |
| rollout | 1 | 1 | 2.2e-05 | 5 |
| stability | 0 | 0 | 1.43 | 0.149 |
| aic | — | — | — | — |
| bic | — | — | — | — |
| oracle_discovery | 1 | 1 | 0.033 | 4.85 |
| oracle_forecasting | 1 | 1 | 2.2e-05 | 5 |
| SD | 1 | 1 | 2.2e-05 | 5 |
| SF | 1 | 1 | 2.2e-05 | 5 |
| default(base) | 1 | 1 | 0.033 | 4.85 |

Checks: same pool 1, same table 1, refit identity 1.

### lorenz/full/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.422 | 3.29 | 0 | 0.948 | 0.5 | 0.011 | — | — | — | — |
| SD | 0.403 | 2.98 | 0 | 0.985 | 0.8 | 0.018 | 1.09e+03 | 13.4 | — | 0.4 |
| SF | 0.367 | 3.13 | 0 | 0.992 | 0.9 | 0.00932 | 1.09e+03 | 12.6 | — | 0.1 |
| DF | 1.47 | 0.1 | 0 | — | — | — | — | — | — | — |
| B0 | 1.43 | 0.0874 | 0 | — | — | — | — | — | — | — |
| B1 | 1.11 | 0.169 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.0244 | 2.93 | 0 | — | — | — | — | — | 0.092 | — |
| CXT | 0.143 | 2.64 | 0 | — | — | — | — | — | 7.56 | — |
| CB0 | 0.933 | 0.0969 | 0 | — | — | — | — | — | 0.0813 | — |
| CB1 | 0.741 | 0.326 | 0 | — | — | — | — | — | 0.12 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.985 | 0.8 | 0.403 | 3.03 |
| one_step | 0.985 | 0.8 | 0.403 | 3.03 |
| rollout | 0.992 | 0.9 | 0.367 | 3.23 |
| stability | 0 | 0 | 1.43 | 0.138 |
| aic | 0.98 | 0.9 | 0.455 | 3.17 |
| bic | 0.98 | 0.9 | 0.455 | 3.17 |
| oracle_discovery | 1 | 1 | 0.378 | 3.57 |
| oracle_forecasting | 0.832 | 0.4 | 0.284 | 3.37 |
| SD | 0.985 | 0.8 | 0.403 | 3.03 |
| SF | 0.992 | 0.9 | 0.367 | 3.23 |
| default(base) | 0.948 | 0.5 | 0.422 | 3.32 |

Checks: same pool 1, same table 1, refit identity 1.

### lorenz/full/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.634 | 1.8 | 0 | 0.856 | 0.1 | 0.134 | — | — | — | — |
| SD | 1.25 | 1.3 | 0.05 | 0.873 | 0.3 | 0.344 | 1.09e+03 | 14.3 | — | 0.8 |
| SF | 1.19 | 1.45 | 0.05 | 0.873 | 0.3 | 0.142 | 1.09e+03 | 13.8 | — | 0.8 |
| DF | 1.39 | 0.0998 | 0 | — | — | — | — | — | — | — |
| B0 | 1.43 | 0.0768 | 0 | — | — | — | — | — | — | — |
| B1 | 1.25 | 0.0813 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.12 | 1.67 | 0 | — | — | — | — | — | 0.0928 | — |
| CXT | 0.389 | 1.56 | 0.05 | — | — | — | — | — | 7.89 | — |
| CB0 | 0.943 | 0.0981 | 0 | — | — | — | — | — | 0.0816 | — |
| CB1 | 0.858 | 0.142 | 0 | — | — | — | — | — | 0.117 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.873 | 0.3 | 1.25 | 1.36 |
| one_step | 0.478 | 0.3 | 1.06 | 0.797 |
| rollout | 0.873 | 0.3 | 1.19 | 1.51 |
| stability | 0 | 0 | 1.43 | 0.13 |
| aic | 0.967 | 0.667 | 0.441 | 1.95 |
| bic | 0.951 | 0.556 | 0.448 | 1.94 |
| oracle_discovery | 1 | 1 | 0.527 | 2.21 |
| oracle_forecasting | 0.764 | 0.3 | 0.408 | 2.14 |
| SD | 0.873 | 0.3 | 1.25 | 1.36 |
| SF | 0.873 | 0.3 | 1.19 | 1.51 |
| default(base) | 0.856 | 0.1 | 0.634 | 1.84 |

Checks: same pool 1, same table 1, refit identity 1.

### lorenz/partial/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 1.16 | 0.148 | 0 | — | — | — | — | — | — | — |
| HT | 3.98 | 0.171 | 0.667 | — | — | — | 82 | 1.67 | — | — |
| DF | 1.69 | 0.389 | 0 | — | — | — | — | — | — | — |
| B0 | 1.34 | 0.162 | 0 | — | — | — | — | — | — | — |
| B1 | 1.1 | 0.374 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.61 | 0.427 | 0 | — | — | — | — | — | 0.128 | — |
| CXT | 0.634 | 0.404 | 0 | — | — | — | — | — | 0.461 | — |
| CB0 | 0.789 | 0.139 | 0 | — | — | — | — | — | 0.0638 | — |
| CB1 | 0.677 | 0.528 | 0 | — | — | — | — | — | 0.108 | — |

### lorenz/partial/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 1.03 | 0.136 | 0 | — | — | — | — | — | — | — |
| HT | 1.1 | 0.175 | 0 | — | — | — | 82 | 1.79 | — | — |
| DF | 1.26 | 0.162 | 0 | — | — | — | — | — | — | — |
| B0 | 1.34 | 0.153 | 0 | — | — | — | — | — | — | — |
| B1 | 1.13 | 0.166 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.697 | 0.163 | 0 | — | — | — | — | — | 0.125 | — |
| CXT | 0.695 | 0.163 | 0 | — | — | — | — | — | 0.478 | — |
| CB0 | 0.788 | 0.14 | 0 | — | — | — | — | — | 0.0623 | — |
| CB1 | 0.698 | 0.171 | 0 | — | — | — | — | — | 0.104 | — |

### lorenz/partial/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 1.21 | 0.116 | 0 | — | — | — | — | — | — | — |
| HT | 1.09 | 0.121 | 0 | — | — | — | 82 | 1.83 | — | — |
| DF | 1.23 | 0.123 | 0 | — | — | — | — | — | — | — |
| B0 | 1.34 | 0.117 | 0 | — | — | — | — | — | — | — |
| B1 | 1.16 | 0.128 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.783 | 0.155 | 0 | — | — | — | — | — | 0.138 | — |
| CXT | 0.756 | 0.17 | 0 | — | — | — | — | — | 0.509 | — |
| CB0 | 0.792 | 0.145 | 0 | — | — | — | — | — | 0.0652 | — |
| CB1 | 0.8 | 0.158 | 0 | — | — | — | — | — | 0.109 | — |

### oscillator/full/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.184 | 3.93 | 0 | 0.667 | 0 | 0.05 | — | — | — | — |
| SD | 6.48e-08 | 5 | 0 | 1 | 1 | 5.39e-09 | 1.09e+03 | 3.78 | — | 0 |
| SF | 6.48e-08 | 5 | 0 | 1 | 1 | 5.39e-09 | 1.09e+03 | 3.32 | — | 0 |
| DF | 0.00732 | 5 | 0 | — | — | — | — | — | — | — |
| B0 | 1.24 | 0.261 | 0 | — | — | — | — | — | — | — |
| B1 | 8.06e-14 | 5 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.0323 | 3.92 | 0 | — | — | — | — | — | 0.0115 | — |
| CXT | 3.35e-09 | 4 | 0 | — | — | — | — | — | 3.03 | — |
| CB0 | 0.557 | 0.555 | 0 | — | — | — | — | — | 0.0158 | — |
| CB1 | 2.54e-14 | 4 | 0 | — | — | — | — | — | 0.0209 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 1 | 1 | 7.71e-08 | 5 |
| one_step | 1 | 1 | 7.71e-08 | 5 |
| rollout | 1 | 1 | 7.71e-08 | 5 |
| stability | 0 | 0 | 1.24 | 0.308 |
| aic | 1 | 1 | 8.71e-08 | 5 |
| bic | 1 | 1 | 8.71e-08 | 5 |
| oracle_discovery | 1 | 1 | 0.000198 | 5 |
| oracle_forecasting | 1 | 1 | 7.71e-08 | 5 |
| SD | 1 | 1 | 7.71e-08 | 5 |
| SF | 1 | 1 | 7.71e-08 | 5 |
| default(base) | 0.667 | 0 | 0.184 | 3.96 |

Checks: same pool 1, same table 1, refit identity 1.

### oscillator/full/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.0876 | 4.86 | 0 | 0.829 | 0.2 | 0.0331 | — | — | — | — |
| SD | 0.122 | 4.38 | 0 | 0.79 | 0.2 | 0.0358 | 1.09e+03 | 4.03 | — | 0.3 |
| SF | 0.0465 | 4.95 | 0 | 0.938 | 0.7 | 0.0134 | 1.09e+03 | 3.56 | — | 0.3 |
| DF | 0.0132 | 5 | 0 | — | — | — | — | — | — | — |
| B0 | 1.24 | 0.263 | 0 | — | — | — | — | — | — | — |
| B1 | 0.00452 | 5 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.0283 | 3.98 | 0 | — | — | — | — | — | 0.0118 | — |
| CXT | 0.0133 | 4 | 0 | — | — | — | — | — | 3.15 | — |
| CB0 | 0.559 | 0.552 | 0 | — | — | — | — | — | 0.0156 | — |
| CB1 | 0.00384 | 4 | 0 | — | — | — | — | — | 0.0228 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.79 | 0.2 | 0.122 | 4.39 |
| one_step | 0.667 | 0 | 0.186 | 3.96 |
| rollout | 0.938 | 0.7 | 0.0465 | 4.95 |
| stability | 0.2 | 0 | 0.988 | 1.44 |
| aic | 0.938 | 0.7 | 0.0586 | 4.72 |
| bic | 0.819 | 0.4 | 0.102 | 4.55 |
| oracle_discovery | 1 | 1 | 0.00963 | 5 |
| oracle_forecasting | 0.827 | 0.1 | 0.00794 | 5 |
| SD | 0.79 | 0.2 | 0.122 | 4.39 |
| SF | 0.938 | 0.7 | 0.0465 | 4.95 |
| default(base) | 0.829 | 0.2 | 0.0876 | 4.86 |

Checks: same pool 1, same table 1, refit identity 1.

### oscillator/full/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.108 | 4.84 | 0 | 0.829 | 0.2 | 0.0358 | — | — | — | — |
| SD | 0.204 | 3.91 | 0 | 0.667 | 0 | 0.0509 | 1.09e+03 | 4.14 | — | 0 |
| SF | 0.147 | 4.38 | 0 | 0.767 | 0.3 | 0.0364 | 1.09e+03 | 3.7 | — | 0.2 |
| DF | 0.0406 | 5 | 0 | — | — | — | — | — | — | — |
| B0 | 1.25 | 0.266 | 0 | — | — | — | — | — | — | — |
| B1 | 0.0368 | 5 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.0662 | 3.98 | 0 | — | — | — | — | — | 0.0128 | — |
| CXT | 0.0629 | 3.92 | 0 | — | — | — | — | — | 3.22 | — |
| CB0 | 0.574 | 0.545 | 0 | — | — | — | — | — | 0.0155 | — |
| CB1 | 0.0191 | 4 | 0 | — | — | — | — | — | 0.0222 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.667 | 0 | 0.204 | 3.95 |
| one_step | 0.533 | 0 | 0.351 | 3.09 |
| rollout | 0.767 | 0.3 | 0.147 | 4.4 |
| stability | 0.0667 | 0 | 1.06 | 0.512 |
| aic | 0.719 | 0.1 | 0.173 | 4.17 |
| bic | 0.667 | 0 | 0.204 | 3.95 |
| oracle_discovery | 1 | 1 | 0.0487 | 5 |
| oracle_forecasting | 0.862 | 0.2 | 0.0399 | 5 |
| SD | 0.667 | 0 | 0.204 | 3.95 |
| SF | 0.767 | 0.3 | 0.147 | 4.4 |
| default(base) | 0.829 | 0.2 | 0.108 | 4.85 |

Checks: same pool 1, same table 1, refit identity 1.

### oscillator/partial/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 6.88e-13 | 5 | 0 | 0.8 | 0 | 0.837 | — | — | — | — |
| HT | 1.52e-13 | 5 | 0 | 1 | 1 | 1.99e-17 | 82 | 1.37 | — | — |
| DF | 1.57e-14 | 4.95 | 0 | — | — | — | — | — | — | — |
| B0 | 1.13 | 0.462 | 0 | — | — | — | — | — | — | — |
| B1 | 1.4e-11 | 5 | 0 | — | — | — | — | — | — | — |
| CX0 | 2.19e-13 | 4 | 0 | — | — | — | — | — | 0.029 | — |
| CXT | 0.00441 | 4 | 0 | — | — | — | — | — | 0.383 | — |
| CB0 | 0.519 | 0.647 | 0 | — | — | — | — | — | 0.0137 | — |
| CB1 | 1.38e-12 | 4 | 0 | — | — | — | — | — | 0.0235 | — |

### oscillator/partial/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 0.532 | 0.783 | 0 | 0.8 | 0 | 0.839 | — | — | — | — |
| HT | 0.193 | 2.84 | 0 | 0.607 | 0 | 0.937 | 82 | 1.29 | — | — |
| DF | 0.0237 | 4.9 | 0 | — | — | — | — | — | — | — |
| B0 | 1.13 | 0.464 | 0 | — | — | — | — | — | — | — |
| B1 | 0.177 | 3.1 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.229 | 0.971 | 0 | — | — | — | — | — | 0.0287 | — |
| CXT | 0.23 | 0.97 | 0 | — | — | — | — | — | 0.363 | — |
| CB0 | 0.522 | 0.646 | 0 | — | — | — | — | — | 0.0133 | — |
| CB1 | 0.0504 | 4 | 0 | — | — | — | — | — | 0.0231 | — |

### oscillator/partial/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| H0 | 0.867 | 0.546 | 0 | 0.807 | 0.1 | 0.881 | — | — | — | — |
| HT | 0.668 | 0.611 | 0 | 0.699 | 0.3 | 0.927 | 82 | 1.28 | — | — |
| DF | 0.126 | 4.11 | 0 | — | — | — | — | — | — | — |
| B0 | 1.14 | 0.532 | 0 | — | — | — | — | — | — | — |
| B1 | 0.614 | 0.653 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.476 | 0.726 | 0 | — | — | — | — | — | 0.0289 | — |
| CXT | 0.465 | 1.14 | 0 | — | — | — | — | — | 0.351 | — |
| CB0 | 0.537 | 0.645 | 0 | — | — | — | — | — | 0.0133 | — |
| CB1 | 0.314 | 1 | 0 | — | — | — | — | — | 0.023 | — |

### van_der_pol/full/0

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.12 | 4.84 | 0 | 0.667 | 0 | 0.447 | — | — | — | — |
| SD | 1.76e-05 | 5 | 0 | 1 | 1 | 4.36e-05 | 1.09e+03 | 4.08 | — | 0 |
| SF | 2.61e-08 | 5 | 0 | 1 | 1 | 2.07e-08 | 1.09e+03 | 3.58 | — | 0 |
| DF | 0.133 | 4.9 | 0 | — | — | — | — | — | — | — |
| B0 | 0.524 | 0.653 | 0 | — | — | — | — | — | — | — |
| B1 | 0.0687 | 4.89 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.165 | 4.37 | 0 | — | — | — | — | — | 0.00927 | — |
| CXT | 5.75e-09 | 5 | 0 | — | — | — | — | — | 2.98 | — |
| CB0 | 0.592 | 0.543 | 0 | — | — | — | — | — | 0.0179 | — |
| CB1 | 0.07 | 4.63 | 0 | — | — | — | — | — | 0.0262 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 1 | 1 | 1.76e-05 | 5 |
| one_step | 1 | 1 | 1.76e-05 | 5 |
| rollout | 1 | 1 | 3.33e-08 | 5 |
| stability | 0 | 0 | 0.524 | 0.692 |
| aic | — | — | — | — |
| bic | — | — | — | — |
| oracle_discovery | 1 | 1 | 3.36e-05 | 5 |
| oracle_forecasting | 1 | 1 | 3.33e-08 | 5 |
| SD | 1 | 1 | 1.76e-05 | 5 |
| SF | 1 | 1 | 3.33e-08 | 5 |
| default(base) | 0.667 | 0 | 0.12 | 4.85 |

Checks: same pool 1, same table 1, refit identity 1.

### van_der_pol/full/0.01

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.123 | 4.89 | 0 | 0.667 | 0 | 0.447 | — | — | — | — |
| SD | 0.00913 | 5 | 0 | 1 | 1 | 0.00139 | 1.09e+03 | 4.09 | — | 0 |
| SF | 0.00913 | 5 | 0 | 1 | 1 | 0.00139 | 1.09e+03 | 3.7 | — | 0 |
| DF | 0.134 | 4.9 | 0 | — | — | — | — | — | — | — |
| B0 | 0.525 | 0.653 | 0 | — | — | — | — | — | — | — |
| B1 | 0.124 | 4.85 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.158 | 4.41 | 0 | — | — | — | — | — | 0.00908 | — |
| CXT | 0.016 | 5 | 0 | — | — | — | — | — | 3.03 | — |
| CB0 | 0.592 | 0.541 | 0 | — | — | — | — | — | 0.0169 | — |
| CB1 | 0.173 | 4.57 | 0 | — | — | — | — | — | 0.0252 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 1 | 1 | 0.00913 | 5 |
| one_step | 1 | 1 | 0.00913 | 5 |
| rollout | 1 | 1 | 0.00913 | 5 |
| stability | 0.2 | 0 | 0.414 | 1.93 |
| aic | 1 | 1 | 0.00902 | 5 |
| bic | 1 | 1 | 0.00902 | 5 |
| oracle_discovery | 1 | 1 | 0.00924 | 5 |
| oracle_forecasting | 0.81 | 0.6 | 0.00867 | 5 |
| SD | 1 | 1 | 0.00913 | 5 |
| SF | 1 | 1 | 0.00913 | 5 |
| default(base) | 0.667 | 0 | 0.123 | 4.9 |

Checks: same pool 1, same table 1, refit identity 1.

### van_der_pol/full/0.05

| arm | score | VPT | fail rate | F1 | exact | coef err | fits | tune s | latency s | refit Δsupport |
|---|---|---|---|---|---|---|---|---|---|---|
| D0 | 0.142 | 4.89 | 0 | 0.667 | 0 | 0.447 | — | — | — | — |
| SD | 0.165 | 4.55 | 0 | 0.6 | 0 | 0.503 | 1.09e+03 | 4.11 | — | 0.1 |
| SF | 0.0459 | 5 | 0 | 1 | 1 | 0.00797 | 1.09e+03 | 3.72 | — | 0 |
| DF | 0.149 | 4.85 | 0 | — | — | — | — | — | — | — |
| B0 | 0.535 | 0.651 | 0 | — | — | — | — | — | — | — |
| B1 | 0.157 | 4.6 | 0 | — | — | — | — | — | — | — |
| CX0 | 0.301 | 4.23 | 0.05 | — | — | — | — | — | 0.0115 | — |
| CXT | 0.086 | 4.71 | 0 | — | — | — | — | — | 3.03 | — |
| CB0 | 0.601 | 0.539 | 0 | — | — | — | — | — | 0.0176 | — |
| CB1 | 0.185 | 4.23 | 0 | — | — | — | — | — | 0.0255 | — |

Equal-pool picks (pool metrics; oracle rows are post hoc diagnostics):

| pick | F1 | exact | score | VPT |
|---|---|---|---|---|
| derivative | 0.6 | 0 | 0.165 | 4.55 |
| one_step | 0 | 0 | 0.535 | 0.701 |
| rollout | 1 | 1 | 0.0459 | 5 |
| stability | 0.0667 | 0 | 0.493 | 1.12 |
| aic | 0.967 | 0.9 | 0.0517 | 5 |
| bic | 0.967 | 0.9 | 0.0517 | 5 |
| oracle_discovery | 1 | 1 | 0.0466 | 5 |
| oracle_forecasting | 0.813 | 0.6 | 0.0435 | 5 |
| SD | 0.6 | 0 | 0.165 | 4.55 |
| SF | 1 | 1 | 0.0459 | 5 |
| default(base) | 0.667 | 0 | 0.142 | 4.9 |

Checks: same pool 1, same table 1, refit identity 1.

