# M5b PDE results (m5b-pde-v1)

- candidate run `R20261227-203432-m5b-pde-v1-candidate-9de5`, reference run `R20261227-172146-m5b-pde-v1-reference-4807`
- preregistration: `research/m5/M5B_PROTOCOL.md`; protocol `experiments/m5b-pde-v1.yaml` (frozen)
- metrics: evaluator `score_pde` (score-v1). Medians [min, max] over seeds; exact recovery = rate over seeds and members. Derivative error = cell-weighted nRMSE of the predicted field time derivative u_t on clean held-out test fields (a field-derivative metric; no state forecasts: PDE forecasting is not implemented).
- timing: fit wall time, median of 3 repeats after 1 warm-up, one thread; memory: worker peak RSS and (candidate) tracemalloc peak of one fit.

## Accuracy: candidate

| system | mode | form | noise | n | exact rec. | coef rel. err | deriv nRMSE | FP | FN | fit s | peak RSS MB | fit alloc MB | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | strong | 0 | 5 | 0.93 | 0.0013 [0.0009, 0.031] | 0.003 [0.0028, 0.0071] | 0 | 0 | 0.054 [0.052, 0.057] | 150 | 13.3 | completed 5 |
| burgers_nu | independent | strong | 0.01 | 5 | 0.00 | 1.1 [1, 1.1] | 0.35 [0.33, 0.39] | 4 | 1 | 0.11 [0.11, 0.11] | 150 | 15.2 | completed 5 |
| burgers_nu | independent | strong | 0.05 | 5 | 0.00 | 0.67 [0.59, 0.78] | 0.38 [0.37, 0.42] | 2.7 | 1 | 0.11 [0.11, 0.11] | 150 | 15.2 | completed 5 |
| burgers_nu | independent | weak | 0 | 5 | 1.00 | 2.8e-08 [2.3e-08, 4.2e-08] | 0.0034 [0.0033, 0.0036] | 0 | 0 | 0.31 [0.3, 0.31] | 150 | 3.6 | completed 5 |
| burgers_nu | independent | weak | 0.01 | 5 | 1.00 | 0.00041 [0.00028, 0.00087] | 0.0034 [0.003, 0.0035] | 0 | 0 | 0.3 [0.3, 0.32] | 150 | 3.6 | completed 5 |
| burgers_nu | independent | weak | 0.05 | 5 | 0.87 | 0.0028 [0.0014, 0.036] | 0.0049 [0.0024, 0.012] | 0 | 0 | 0.31 [0.3, 0.34] | 150 | 3.6 | completed 5 |
| burgers_nu | shared | strong | 0 | 5 | 0.00 | 0.15 [0.12, 0.24] | 0.24 [0.24, 0.28] | 3 | 0 | 0.073 [0.067, 0.074] | 150 | 26.9 | completed 5 |
| burgers_nu | shared | strong | 0.01 | 5 | 0.00 | 0.97 [0.95, 1] | 0.41 [0.34, 0.42] | 4 | 1 | 0.15 [0.14, 0.16] | 150 | 32.8 | completed 5 |
| burgers_nu | shared | strong | 0.05 | 5 | 0.00 | 0.52 [0.5, 0.61] | 0.46 [0.38, 0.47] | 3 | 1 | 0.15 [0.14, 0.15] | 150 | 32.8 | completed 5 |
| burgers_nu | shared | weak | 0 | 5 | 0.00 | 1.3 [0.75, 2.4] | 0.47 [0.4, 0.79] | 5 | 0 | 0.31 [0.3, 0.32] | 150 | 3.6 | completed 5 |
| burgers_nu | shared | weak | 0.01 | 5 | 0.00 | 1.3 [0.74, 2.4] | 0.47 [0.4, 0.78] | 5 | 0 | 0.31 [0.3, 0.32] | 150 | 3.6 | completed 5 |
| burgers_nu | shared | weak | 0.05 | 5 | 0.00 | 1.4 [0.18, 1.9] | 0.48 [0.41, 0.56] | 5 | 0 | 0.31 [0.3, 0.33] | 150 | 3.6 | completed 5 |
| burgers_nu | shared_support | strong | 0 | 5 | 0.80 | 0.0013 [0.0009, 0.043] | 0.003 [0.0028, 0.0076] | 0 | 0 | 0.055 [0.049, 0.058] | 150 | 13.3 | completed 5 |
| burgers_nu | shared_support | strong | 0.01 | 5 | 0.00 | 1.1 [1, 1.1] | 0.35 [0.33, 0.39] | 4 | 1 | 0.11 [0.11, 0.12] | 150 | 15.2 | completed 5 |
| burgers_nu | shared_support | strong | 0.05 | 5 | 0.00 | 0.73 [0.59, 0.83] | 0.39 [0.38, 0.43] | 3 | 1 | 0.11 [0.11, 0.11] | 150 | 15.2 | completed 5 |
| burgers_nu | shared_support | weak | 0 | 5 | 1.00 | 2.8e-08 [2.3e-08, 4.2e-08] | 0.0034 [0.0033, 0.0036] | 0 | 0 | 0.31 [0.29, 0.31] | 150 | 3.6 | completed 5 |
| burgers_nu | shared_support | weak | 0.01 | 5 | 1.00 | 0.00041 [0.00028, 0.00087] | 0.0034 [0.003, 0.0035] | 0 | 0 | 0.31 [0.3, 0.34] | 150 | 3.6 | completed 5 |
| burgers_nu | shared_support | weak | 0.05 | 5 | 0.80 | 0.0028 [0.0014, 0.041] | 0.0044 [0.0024, 0.012] | 0 | 0 | 0.31 [0.3, 0.33] | 150 | 3.6 | completed 5 |
| burgers_pde | shared | strong | 0 | 5 | 1.00 | 0.0008 [0.00072, 0.001] | 0.0032 [0.0032, 0.0039] | 0 | 0 | 0.014 [0.012, 0.016] | 110 | 10.7 | completed 5 |
| burgers_pde | shared | strong | 0.01 | 5 | 0.00 | 1 [1, 1] | 0.22 [0.22, 0.24] | 4 | 1 | 0.035 [0.033, 0.038] | 110 | 12.7 | completed 5 |
| burgers_pde | shared | strong | 0.05 | 5 | 0.00 | 0.56 [0.44, 0.59] | 0.31 [0.29, 0.31] | 3 | 1 | 0.034 [0.032, 0.038] | 110 | 12.7 | completed 5 |
| burgers_pde | shared | weak | 0 | 5 | 1.00 | 4.3e-08 [4.1e-09, 7.6e-08] | 0.0039 [0.0039, 0.0047] | 0 | 0 | 0.097 [0.09, 0.11] | 110 | 3.4 | completed 5 |
| burgers_pde | shared | weak | 0.01 | 5 | 1.00 | 0.00022 [0.00019, 0.00053] | 0.004 [0.0035, 0.0051] | 0 | 0 | 0.099 [0.089, 0.11] | 110 | 3.4 | completed 5 |
| burgers_pde | shared | weak | 0.05 | 5 | 1.00 | 0.0011 [0.00097, 0.0026] | 0.0051 [0.0028, 0.0074] | 0 | 0 | 0.096 [0.092, 0.1] | 110 | 3.4 | completed 5 |
| lambda_omega | shared | strong | 0 | 5 | 1.00 | 0.0036 [0.0035, 0.0038] | 0.0073 [0.0061, 0.01] | 0 | 0 | 0.72 [0.71, 0.73] | 687 | 233.3 | completed 5 |
| lambda_omega | shared | strong | 0.01 | 5 | 1.00 | 0.034 [0.03, 0.041] | 0.027 [0.023, 0.04] | 0 | 0 | 0.71 [0.69, 0.72] | 687 | 233.3 | completed 5 |
| lambda_omega | shared | strong | 0.05 | 5 | 0.00 | 0.27 [0.2, 0.31] | 0.13 [0.11, 0.13] | 3 | 4 | 0.67 [0.66, 0.69] | 687 | 233.3 | completed 5 |
| lambda_omega | shared | weak | 0 | 5 | 1.00 | 1.3e-06 [6e-07, 1.6e-06] | 0.01 [0.0085, 0.014] | 0 | 0 | 0.38 [0.36, 0.39] | 687 | 43.1 | completed 5 |
| lambda_omega | shared | weak | 0.01 | 5 | 1.00 | 0.001 [0.00085, 0.0012] | 0.01 [0.0083, 0.013] | 0 | 0 | 0.37 [0.36, 0.41] | 687 | 43.1 | completed 5 |
| lambda_omega | shared | weak | 0.05 | 5 | 1.00 | 0.0055 [0.0053, 0.0069] | 0.013 [0.0098, 0.014] | 0 | 0 | 0.38 [0.36, 0.42] | 687 | 43.1 | completed 5 |

## Accuracy: reference

| system | mode | form | noise | n | exact rec. | coef rel. err | deriv nRMSE | FP | FN | fit s | peak RSS MB | fit alloc MB | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | strong | 0 | 5 | 0.93 | 0.0013 [0.0009, 0.031] | 0.003 [0.0028, 0.0071] | 0 | 0 | 0.11 [0.1, 0.11] | 333 | – | completed 5 |
| burgers_nu | independent | strong | 0.01 | 5 | 0.00 | 1.1 [1, 1.1] | 0.35 [0.33, 0.39] | 4 | 1 | 0.11 [0.11, 0.12] | 334 | – | completed 5 |
| burgers_nu | independent | strong | 0.05 | 5 | 0.00 | 0.67 [0.59, 0.78] | 0.38 [0.37, 0.42] | 2.7 | 1 | 0.11 [0.11, 0.12] | 333 | – | completed 5 |
| burgers_nu | independent | weak | 0 | 5 | 1.00 | 0.00098 [0.00088, 0.001] | 0.0027 [0.0026, 0.0029] | 0 | 0 | 1.6 [1.6, 1.7] | 580 | – | completed 5 |
| burgers_nu | independent | weak | 0.01 | 5 | 1.00 | 0.0011 [0.00063, 0.0016] | 0.0026 [0.0025, 0.0029] | 0 | 0 | 1.5 [1.5, 1.8] | 579 | – | completed 5 |
| burgers_nu | independent | weak | 0.05 | 5 | 0.73 | 0.02 [0.002, 0.05] | 0.0071 [0.0028, 0.016] | 0.33 | 0 | 1.5 [1.5, 1.7] | 580 | – | completed 5 |
| burgers_nu | shared | strong | 0 | 5 | 0.00 | 0.15 [0.12, 0.24] | 0.24 [0.24, 0.28] | 3 | 0 | 0.13 [0.13, 0.14] | 356 | – | completed 5 |
| burgers_nu | shared | strong | 0.01 | 5 | 0.00 | 0.97 [0.95, 1] | 0.41 [0.34, 0.42] | 4 | 1 | 0.12 [0.12, 0.13] | 357 | – | completed 5 |
| burgers_nu | shared | strong | 0.05 | 5 | 0.00 | 0.52 [0.5, 0.61] | 0.46 [0.38, 0.47] | 3 | 1 | 0.12 [0.12, 0.13] | 357 | – | completed 5 |
| burgers_nu | shared | weak | 0 | 5 | 0.00 | 1 [0.34, 1.6] | 0.52 [0.46, 0.66] | 6 | 0 | 1.1 [1.1, 1.1] | 404 | – | completed 5 |
| burgers_nu | shared | weak | 0.01 | 5 | 0.00 | 1 [0.4, 1.6] | 0.52 [0.46, 0.66] | 6 | 0 | 1 [0.97, 1.2] | 404 | – | completed 5 |
| burgers_nu | shared | weak | 0.05 | 5 | 0.00 | 1.4 [0.68, 1.8] | 0.57 [0.4, 0.6] | 5 | 0 | 1 [0.96, 1.1] | 404 | – | completed 5 |
| burgers_nu | shared_support | strong | 0 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_nu | shared_support | strong | 0.01 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_nu | shared_support | strong | 0.05 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_nu | shared_support | weak | 0 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_nu | shared_support | weak | 0.01 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_nu | shared_support | weak | 0.05 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| burgers_pde | shared | strong | 0 | 5 | 1.00 | 0.0008 [0.00072, 0.001] | 0.0032 [0.0032, 0.0039] | 0 | 0 | 0.033 [0.031, 0.034] | 323 | – | completed 5 |
| burgers_pde | shared | strong | 0.01 | 5 | 0.00 | 1 [1, 1] | 0.22 [0.22, 0.24] | 4 | 1 | 0.035 [0.033, 0.037] | 324 | – | completed 5 |
| burgers_pde | shared | strong | 0.05 | 5 | 0.00 | 0.56 [0.44, 0.59] | 0.31 [0.29, 0.31] | 3 | 1 | 0.035 [0.031, 0.038] | 323 | – | completed 5 |
| burgers_pde | shared | weak | 0 | 5 | 1.00 | 0.0013 [0.0013, 0.0013] | 0.0031 [0.0029, 0.0037] | 0 | 0 | 0.5 [0.5, 0.57] | 397 | – | completed 5 |
| burgers_pde | shared | weak | 0.01 | 5 | 1.00 | 0.0013 [0.00097, 0.0015] | 0.0031 [0.003, 0.0038] | 0 | 0 | 0.55 [0.5, 0.98] | 398 | – | completed 5 |
| burgers_pde | shared | weak | 0.05 | 5 | 1.00 | 0.0011 [0.00097, 0.0027] | 0.0031 [0.0029, 0.005] | 0 | 0 | 0.5 [0.5, 0.55] | 397 | – | completed 5 |
| lambda_omega | shared | strong | 0 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| lambda_omega | shared | strong | 0.01 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| lambda_omega | shared | strong | 0.05 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| lambda_omega | shared | weak | 0 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| lambda_omega | shared | weak | 0.01 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |
| lambda_omega | shared | weak | 0.05 | 5 | – | – | – | – | – | – | – | – | unsupported 5 |

## Strong vs weak (candidate, paired by seed)

| system | mode | noise | pairs | exact rec. strong | exact rec. weak | weak lower coef err | median ratio weak/strong | weak lower deriv err |
|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | 0 | 5 | 0.93 | 1.00 | 5/5 | 3e-05 | 1/5 |
| burgers_nu | independent | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.000378 | 5/5 |
| burgers_nu | independent | 0.05 | 5 | 0.00 | 0.87 | 5/5 | 0.00404 | 5/5 |
| burgers_nu | shared | 0 | 5 | 0.00 | 0.00 | 0/5 | 8.6 | 0/5 |
| burgers_nu | shared | 0.01 | 5 | 0.00 | 0.00 | 2/5 | 1.32 | 2/5 |
| burgers_nu | shared | 0.05 | 5 | 0.00 | 0.00 | 2/5 | 2.54 | 1/5 |
| burgers_nu | shared_support | 0 | 5 | 0.80 | 1.00 | 5/5 | 3e-05 | 1/5 |
| burgers_nu | shared_support | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.000378 | 5/5 |
| burgers_nu | shared_support | 0.05 | 5 | 0.00 | 0.80 | 5/5 | 0.00377 | 5/5 |
| burgers_pde | shared | 0 | 5 | 1.00 | 1.00 | 5/5 | 4.29e-05 | 0/5 |
| burgers_pde | shared | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.000219 | 5/5 |
| burgers_pde | shared | 0.05 | 5 | 0.00 | 1.00 | 5/5 | 0.00233 | 5/5 |
| lambda_omega | shared | 0 | 5 | 1.00 | 1.00 | 5/5 | 0.000365 | 0/5 |
| lambda_omega | shared | 0.01 | 5 | 1.00 | 1.00 | 5/5 | 0.0303 | 5/5 |
| lambda_omega | shared | 0.05 | 5 | 0.00 | 1.00 | 5/5 | 0.0223 | 5/5 |

## PySINDy 2.1.0 parity (separate from accuracy)

Matched cases only (1-D Burgers; shared and independent modes). Coefficients aligned by canonical term.

| system | mode | form | noise | pairs | same support | median max abs coef diff | max of max abs coef diff | median deriv-pred rel diff | fit s cand / ref |
|---|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | strong | 0 | 5 | 5/5 | 6.66e-16 | 8.88e-16 | 3.64e-16 | 0.0536 / 0.106 |
| burgers_nu | independent | strong | 0.01 | 5 | 5/5 | 2.08e-15 | 3.05e-15 | 1.35e-15 | 0.11 / 0.113 |
| burgers_nu | independent | strong | 0.05 | 5 | 5/5 | 8.88e-16 | 1.05e-15 | 8.67e-16 | 0.111 / 0.114 |
| burgers_nu | independent | weak | 0 | 5 | 5/5 | 0.00127 | 0.0013 | 0.00118 | 0.311 / 1.64 |
| burgers_nu | independent | weak | 0.01 | 5 | 5/5 | 0.00151 | 0.00196 | 0.00135 | 0.305 / 1.5 |
| burgers_nu | independent | weak | 0.05 | 5 | 3/5 | 0.00734 | 0.101 | 0.00444 | 0.313 / 1.49 |
| burgers_nu | shared | strong | 0 | 5 | 5/5 | 5.55e-16 | 2.32e-15 | 5.5e-16 | 0.0732 / 0.135 |
| burgers_nu | shared | strong | 0.01 | 5 | 5/5 | 5.55e-16 | 2.33e-15 | 5.38e-16 | 0.146 / 0.124 |
| burgers_nu | shared | strong | 0.05 | 5 | 5/5 | 8.88e-16 | 1.94e-15 | 8.87e-16 | 0.145 / 0.124 |
| burgers_nu | shared | weak | 0 | 5 | 0/5 | 0.782 | 1.68 | 0.278 | 0.312 / 1.06 |
| burgers_nu | shared | weak | 0.01 | 5 | 0/5 | 0.793 | 1.67 | 0.291 | 0.309 / 1 |
| burgers_nu | shared | weak | 0.05 | 5 | 1/5 | 0.897 | 1.22 | 0.349 | 0.313 / 1.01 |
| burgers_pde | shared | strong | 0 | 5 | 5/5 | 2.22e-16 | 6.66e-16 | 2.72e-16 | 0.014 / 0.0334 |
| burgers_pde | shared | strong | 0.01 | 5 | 5/5 | 1.67e-15 | 3.16e-15 | 1.05e-15 | 0.0345 / 0.0353 |
| burgers_pde | shared | strong | 0.05 | 5 | 5/5 | 6.11e-16 | 1.55e-15 | 6.6e-16 | 0.0342 / 0.0347 |
| burgers_pde | shared | weak | 0 | 5 | 5/5 | 0.00127 | 0.0013 | 0.00154 | 0.0967 / 0.503 |
| burgers_pde | shared | weak | 0.01 | 5 | 5/5 | 0.00125 | 0.00161 | 0.00162 | 0.0988 / 0.549 |
| burgers_pde | shared | weak | 0.05 | 5 | 5/5 | 0.00172 | 0.0031 | 0.00323 | 0.0961 / 0.5 |

## Numerical verification (sindy-bench/tools/m5b_verify.py)

| derivative check | order | d | observed rates (refinement) | final max err |
|---|---|---|---|---|
| periodic exp(sin x) | 2 | 1 | 1.86, 1.99, 2.00 | 1.6e-03 |
| periodic exp(sin x) | 2 | 2 | 1.96, 1.99, 2.00 | 2.2e-03 |
| periodic exp(sin x) | 4 | 1 | 3.80, 3.90, 3.99 | 4.8e-06 |
| periodic exp(sin x) | 4 | 2 | 3.83, 3.96, 3.99 | 5.4e-06 |
| periodic exp(sin x) | 6 | 1 | 5.56, 5.88, 5.97 | 2.5e-08 |
| periodic exp(sin x) | 6 | 2 | 5.59, 5.89, 5.97 | 2.6e-08 |
| non-periodic exp(0.7x) sin 3x, max incl. one-sided boundaries | 2 | 1 | 1.61, 1.84, 1.93 | 3.3e-03 |
| non-periodic exp(0.7x) sin 3x, max incl. one-sided boundaries | 2 | 2 | 1.96, 2.00, 2.00 | 4.9e-02 |
| non-periodic exp(0.7x) sin 3x, max incl. one-sided boundaries | 4 | 1 | 4.89, 4.30, 4.18 | 6.4e-07 |
| non-periodic exp(0.7x) sin 3x, max incl. one-sided boundaries | 4 | 2 | 3.60, 3.87, 3.95 | 6.2e-05 |
| non-uniform stretched grid sin 4x | 2 | 1 | 1.96, 1.99, 1.99 | 1.2e-03 |

Spectral d=1 max error at n=[16, 32, 64]: 1.8e-07, 3.8e-15, 9.9e-15
Axis permutation: max |difference| = 0.0e+00.

Space/time swap: non-square input is rejected with: "x has spatial shape (41,) but the grid is (64,); the time and space axes look swapped (fields are (T, x, D) with grid shape (64,); reorder other layouts with sindy.to_canonical (e.g. PySINDy's (X, T, D): to_canonical(u, 'xtc')))". A square field passes the shape check; the swapped fit gives `-0.3551 u u_x +  0.3307 u^2 u_x` (R² 0.021) against the correct ` 0.2027 u_xx + -1.0131 u u_x` (R² 0.9999).

Weak integrals vs Gauss-Legendre integrals of the analytic integrands (max abs error over 8 windows; same physical windows under refinement):

| quantity | nt=21 | nt=41 | nt=81 | observed rates |
|---|---|---|---|---|
| target -int u phi_t | 5.9e-11 | 8.2e-13 | 2.1e-14 | 6.16, 5.29 |
| u^2 | 2.1e-10 | 8.1e-11 | 2.1e-12 | 1.35, 5.25 |
| u_x | 4.6e-10 | 7.9e-12 | 1.3e-13 | 5.87, 5.98 |
| u_xx | 3.2e-08 | 5.1e-09 | 4.5e-10 | 2.67, 3.49 |
| u u_x | 4.7e-08 | 8.4e-10 | 1.5e-11 | 5.81, 5.80 |
| u u_xx | 9.1e-03 | 2.4e-03 | 6.2e-04 | 1.95, 1.94 |

Generators: λ–ω space 64/128 vs 256: 6.7e-04 / 1.0e-07; ETDRK4 time-step orders 4.00, 4.10; Burgers 512 vs 1024 solver points on the 256-point grid: 1.1e-10.
