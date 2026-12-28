# M5b PDE results (m5b-pde-v1)

- candidate run `R20261227-171555-m5b-pde-v1-candidate-1ea2`, reference run `R20261227-172146-m5b-pde-v1-reference-4807`
- preregistration: `research/m5/M5B_PROTOCOL.md`; protocol `experiments/m5b-pde-v1.yaml` (frozen)
- metrics: evaluator `score_pde` (score-v1). Medians [min, max] over seeds; exact recovery = rate over seeds and members. Derivative error = cell-weighted nRMSE of the predicted field time derivative u_t on clean held-out test fields (a field-derivative metric; no state forecasts: PDE forecasting is not implemented).
- timing: fit wall time, median of 3 repeats after 1 warm-up, one thread; memory: worker peak RSS and (candidate) tracemalloc peak of one fit.

## Accuracy: candidate

| system | mode | form | noise | n | exact rec. | coef rel. err | deriv nRMSE | FP | FN | fit s | peak RSS MB | fit alloc MB | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | strong | 0 | 5 | 0.93 | 0.0013 [0.0009, 0.031] | 0.003 [0.0028, 0.0071] | 0 | 0 | 0.12 [0.051, 0.15] | 147 | 13.3 | completed 5 |
| burgers_nu | independent | strong | 0.01 | 5 | 0.00 | 1.1 [1, 1.1] | 0.35 [0.33, 0.39] | 4 | 1 | 0.22 [0.11, 0.24] | 147 | 15.2 | completed 5 |
| burgers_nu | independent | strong | 0.05 | 5 | 0.00 | 0.67 [0.59, 0.78] | 0.38 [0.37, 0.42] | 2.7 | 1 | 0.22 [0.11, 0.24] | 147 | 15.2 | completed 5 |
| burgers_nu | independent | weak | 0 | 5 | 1.00 | 2.3e-05 [2e-05, 2.6e-05] | 0.0034 [0.0033, 0.0036] | 0 | 0 | 0.77 [0.68, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | independent | weak | 0.01 | 5 | 1.00 | 0.00042 [0.00029, 0.00088] | 0.0034 [0.0029, 0.0035] | 0 | 0 | 0.74 [0.69, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | independent | weak | 0.05 | 5 | 0.87 | 0.0028 [0.0014, 0.036] | 0.0049 [0.0024, 0.012] | 0 | 0 | 1.5 [0.69, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | shared | strong | 0 | 5 | 0.00 | 0.15 [0.12, 0.24] | 0.24 [0.24, 0.28] | 3 | 0 | 0.071 [0.064, 0.26] | 147 | 26.9 | completed 5 |
| burgers_nu | shared | strong | 0.01 | 5 | 0.00 | 0.97 [0.95, 1] | 0.41 [0.34, 0.42] | 4 | 1 | 0.26 [0.14, 0.36] | 147 | 32.8 | completed 5 |
| burgers_nu | shared | strong | 0.05 | 5 | 0.00 | 0.52 [0.5, 0.61] | 0.46 [0.38, 0.47] | 3 | 1 | 0.29 [0.14, 0.36] | 147 | 32.8 | completed 5 |
| burgers_nu | shared | weak | 0 | 5 | 0.00 | 1.3 [0.75, 2.4] | 0.47 [0.4, 0.79] | 5 | 0 | 0.77 [0.67, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | shared | weak | 0.01 | 5 | 0.00 | 1.3 [0.74, 2.4] | 0.47 [0.4, 0.78] | 5 | 0 | 0.75 [0.68, 1.6] | 147 | 3.5 | completed 5 |
| burgers_nu | shared | weak | 0.05 | 5 | 0.00 | 1.4 [0.18, 1.9] | 0.48 [0.41, 0.56] | 5 | 0 | 1.5 [0.68, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | shared_support | strong | 0 | 5 | 0.80 | 0.0013 [0.0009, 0.043] | 0.003 [0.0028, 0.0076] | 0 | 0 | 0.16 [0.09, 0.19] | 147 | 13.3 | completed 5 |
| burgers_nu | shared_support | strong | 0.01 | 5 | 0.00 | 1.1 [1, 1.1] | 0.35 [0.33, 0.39] | 4 | 1 | 0.11 [0.11, 0.22] | 147 | 15.2 | completed 5 |
| burgers_nu | shared_support | strong | 0.05 | 5 | 0.00 | 0.73 [0.59, 0.83] | 0.39 [0.38, 0.43] | 3 | 1 | 0.11 [0.11, 0.24] | 147 | 15.2 | completed 5 |
| burgers_nu | shared_support | weak | 0 | 5 | 1.00 | 2.3e-05 [2e-05, 2.6e-05] | 0.0034 [0.0033, 0.0036] | 0 | 0 | 1.4 [0.77, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | shared_support | weak | 0.01 | 5 | 1.00 | 0.00042 [0.00029, 0.00088] | 0.0034 [0.0029, 0.0035] | 0 | 0 | 1.5 [0.69, 1.7] | 147 | 3.5 | completed 5 |
| burgers_nu | shared_support | weak | 0.05 | 5 | 0.80 | 0.0028 [0.0014, 0.041] | 0.0044 [0.0024, 0.012] | 0 | 0 | 1.5 [0.69, 2] | 147 | 3.5 | completed 5 |
| burgers_pde | shared | strong | 0 | 5 | 1.00 | 0.0008 [0.00072, 0.001] | 0.0032 [0.0032, 0.0039] | 0 | 0 | 0.045 [0.018, 0.046] | 110 | 10.7 | completed 5 |
| burgers_pde | shared | strong | 0.01 | 5 | 0.00 | 1 [1, 1] | 0.22 [0.22, 0.24] | 4 | 1 | 0.084 [0.045, 0.095] | 110 | 12.7 | completed 5 |
| burgers_pde | shared | strong | 0.05 | 5 | 0.00 | 0.56 [0.44, 0.59] | 0.31 [0.29, 0.31] | 3 | 1 | 0.092 [0.04, 0.096] | 110 | 12.7 | completed 5 |
| burgers_pde | shared | weak | 0 | 5 | 1.00 | 2.3e-05 [2.1e-05, 2.4e-05] | 0.0039 [0.0039, 0.0047] | 0 | 0 | 0.55 [0.24, 0.56] | 110 | 3.4 | completed 5 |
| burgers_pde | shared | weak | 0.01 | 5 | 1.00 | 0.00025 [0.00018, 0.00055] | 0.004 [0.0035, 0.0051] | 0 | 0 | 0.55 [0.24, 0.58] | 110 | 3.4 | completed 5 |
| burgers_pde | shared | weak | 0.05 | 5 | 1.00 | 0.0011 [0.00096, 0.0026] | 0.0051 [0.0028, 0.0073] | 0 | 0 | 0.55 [0.32, 0.56] | 110 | 3.4 | completed 5 |
| lambda_omega | shared | strong | 0 | 5 | 1.00 | 0.0036 [0.0035, 0.0038] | 0.0073 [0.0061, 0.01] | 0 | 0 | 0.72 [0.71, 0.74] | 767 | 233.3 | completed 5 |
| lambda_omega | shared | strong | 0.01 | 5 | 1.00 | 0.034 [0.03, 0.041] | 0.027 [0.023, 0.04] | 0 | 0 | 0.72 [0.71, 0.73] | 767 | 233.3 | completed 5 |
| lambda_omega | shared | strong | 0.05 | 5 | 0.00 | 0.27 [0.2, 0.31] | 0.13 [0.11, 0.13] | 3 | 4 | 0.71 [0.66, 1.3] | 767 | 233.3 | completed 5 |
| lambda_omega | shared | weak | 0 | 5 | 1.00 | 0.00016 [0.00013, 0.00017] | 0.01 [0.0085, 0.014] | 0 | 0 | 0.54 [0.52, 0.54] | 767 | 43.1 | completed 5 |
| lambda_omega | shared | weak | 0.01 | 5 | 1.00 | 0.0011 [0.00082, 0.0013] | 0.01 [0.0082, 0.013] | 0 | 0 | 0.54 [0.53, 0.54] | 767 | 43.1 | completed 5 |
| lambda_omega | shared | weak | 0.05 | 5 | 1.00 | 0.0055 [0.0052, 0.007] | 0.013 [0.0098, 0.014] | 0 | 0 | 1.1 [0.53, 1.1] | 767 | 43.1 | completed 5 |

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
| burgers_nu | independent | 0 | 5 | 0.93 | 1.00 | 5/5 | 0.0166 | 1/5 |
| burgers_nu | independent | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.00039 | 5/5 |
| burgers_nu | independent | 0.05 | 5 | 0.00 | 0.87 | 5/5 | 0.00405 | 5/5 |
| burgers_nu | shared | 0 | 5 | 0.00 | 0.00 | 0/5 | 8.6 | 0/5 |
| burgers_nu | shared | 0.01 | 5 | 0.00 | 0.00 | 2/5 | 1.32 | 2/5 |
| burgers_nu | shared | 0.05 | 5 | 0.00 | 0.00 | 2/5 | 2.54 | 1/5 |
| burgers_nu | shared_support | 0 | 5 | 0.80 | 1.00 | 5/5 | 0.0166 | 1/5 |
| burgers_nu | shared_support | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.00039 | 5/5 |
| burgers_nu | shared_support | 0.05 | 5 | 0.00 | 0.80 | 5/5 | 0.00379 | 5/5 |
| burgers_pde | shared | 0 | 5 | 1.00 | 1.00 | 5/5 | 0.0282 | 0/5 |
| burgers_pde | shared | 0.01 | 5 | 0.00 | 1.00 | 5/5 | 0.000242 | 5/5 |
| burgers_pde | shared | 0.05 | 5 | 0.00 | 1.00 | 5/5 | 0.00238 | 5/5 |
| lambda_omega | shared | 0 | 5 | 1.00 | 1.00 | 5/5 | 0.0418 | 0/5 |
| lambda_omega | shared | 0.01 | 5 | 1.00 | 1.00 | 5/5 | 0.0322 | 5/5 |
| lambda_omega | shared | 0.05 | 5 | 0.00 | 1.00 | 5/5 | 0.0225 | 5/5 |

## PySINDy 2.1.0 parity (separate from accuracy)

Matched cases only (1-D Burgers; shared and independent modes). Coefficients aligned by canonical term.

| system | mode | form | noise | pairs | same support | median max abs coef diff | max of max abs coef diff | median deriv-pred rel diff | fit s cand / ref |
|---|---|---|---|---|---|---|---|---|---|
| burgers_nu | independent | strong | 0 | 5 | 5/5 | 6.66e-16 | 8.88e-16 | 3.64e-16 | 0.116 / 0.106 |
| burgers_nu | independent | strong | 0.01 | 5 | 5/5 | 2.08e-15 | 3.05e-15 | 1.35e-15 | 0.216 / 0.113 |
| burgers_nu | independent | strong | 0.05 | 5 | 5/5 | 8.88e-16 | 1.05e-15 | 8.67e-16 | 0.216 / 0.114 |
| burgers_nu | independent | weak | 0 | 5 | 5/5 | 0.00125 | 0.00128 | 0.00116 | 0.766 / 1.64 |
| burgers_nu | independent | weak | 0.01 | 5 | 5/5 | 0.00149 | 0.00194 | 0.00134 | 0.745 / 1.5 |
| burgers_nu | independent | weak | 0.05 | 5 | 3/5 | 0.00732 | 0.101 | 0.00444 | 1.46 / 1.49 |
| burgers_nu | shared | strong | 0 | 5 | 5/5 | 5.55e-16 | 2.32e-15 | 5.5e-16 | 0.0711 / 0.135 |
| burgers_nu | shared | strong | 0.01 | 5 | 5/5 | 5.55e-16 | 2.33e-15 | 5.38e-16 | 0.264 / 0.124 |
| burgers_nu | shared | strong | 0.05 | 5 | 5/5 | 8.88e-16 | 1.94e-15 | 8.87e-16 | 0.286 / 0.124 |
| burgers_nu | shared | weak | 0 | 5 | 0/5 | 0.782 | 1.68 | 0.278 | 0.77 / 1.06 |
| burgers_nu | shared | weak | 0.01 | 5 | 0/5 | 0.793 | 1.67 | 0.291 | 0.749 / 1 |
| burgers_nu | shared | weak | 0.05 | 5 | 1/5 | 0.897 | 1.22 | 0.349 | 1.47 / 1.01 |
| burgers_pde | shared | strong | 0 | 5 | 5/5 | 2.22e-16 | 6.66e-16 | 2.72e-16 | 0.0454 / 0.0334 |
| burgers_pde | shared | strong | 0.01 | 5 | 5/5 | 1.67e-15 | 3.16e-15 | 1.05e-15 | 0.0844 / 0.0353 |
| burgers_pde | shared | strong | 0.05 | 5 | 5/5 | 6.11e-16 | 1.55e-15 | 6.6e-16 | 0.0918 / 0.0347 |
| burgers_pde | shared | weak | 0 | 5 | 5/5 | 0.00125 | 0.00128 | 0.00152 | 0.546 / 0.503 |
| burgers_pde | shared | weak | 0.01 | 5 | 5/5 | 0.00123 | 0.00159 | 0.0016 | 0.55 / 0.549 |
| burgers_pde | shared | weak | 0.05 | 5 | 5/5 | 0.00174 | 0.00308 | 0.00321 | 0.546 / 0.5 |

## Hypotheses (preregistered, M5B_PROTOCOL.md §5)

- H1 supported: at 0 % noise both forms recover the exact support of burgers_pde and lambda_omega in 5/5 seeds; max coefficient error 0.0038 (strong λ–ω), < 0.02.
- H2 supported: weak exact-recovery rate >= strong in every cell at 1 % and 5 % (excluding burgers_nu/shared). Strong FD2 fails on Burgers already at 1 % (0/5, 4 false positives, 1 false negative); weak keeps 1.00 on burgers_pde at 5 % and 0.80-0.87 on burgers_nu at 5 %; on λ–ω strong holds at 1 % and fails at 5 % (0/5), weak 5/5 at 5 %. Coefficient error lower for weak in 5/5 pairs in every cell except burgers_nu/shared.
- H3 partially supported: weak form recovers {u u_x, u_xx} and every nu_i in independent and shared_support modes at 0 % and 1 % (rate 1.00; coef err <= 9e-4); shared mode exact recovery 0 in every cell, as required. The strong form at 0 % misses in seed 29: for nu = 0.3, FD2 truncation error gives u^2 u_x = 0.083 > threshold 0.05 (independent: that member only, rate 0.93; shared_support: the group threshold adds the term to all three members, rate 0.80). This is the designed group-threshold behaviour, not a solver failure.
- H4 supported: strong form, same support in all 45 matched cases and max |Δcoef| = 3.2e-15 (< 1e-10): implementation-only differences (plan §6.4 class 1). Weak form, correctly specified cases at 0 and 1 %: same support 20/20, max |Δcoef| 0.0019 (<= 0.05). Outside the hypothesis: burgers_nu/independent/weak at 5 % has the same support in 3/5 (max Δ 0.10, a near-threshold term); misspecified burgers_nu/shared/weak differs (both sides fit spurious terms). Candidate weak coefficient errors are lower than the reference's (2.3e-5 vs 1.3e-3 clean): trapezoid quadrature and the exact conservative u u_x form (§6.4 class 2).
- Runtime/memory (not preregistered as hypotheses): candidate strong fits take 0.05-0.3 s (reference 0.03-0.14 s; the candidate is up to ~2.5x slower on noisy strong fits, open issue), weak fits 0.5-1.7 s (reference 0.5-1.7 s); worker peak RSS candidate 110-767 MB vs reference 323-580 MB on matched cases; λ–ω strong design matrix 233 MB allocation peak vs 43 MB weak.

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
| target -int u phi_t | 2.8e-04 | 1.8e-05 | 1.2e-06 | 3.94, 3.90 |
| u^2 | 6.5e-06 | 9.9e-08 | 1.7e-09 | 6.05, 5.88 |
| u_x | 2.2e-05 | 1.5e-06 | 9.4e-08 | 3.91, 3.97 |
| u_xx | 1.1e-04 | 8.1e-06 | 5.7e-07 | 3.77, 3.82 |
| u u_x | 3.7e-06 | 3.2e-07 | 2.3e-08 | 3.53, 3.78 |
| u u_xx | 9.1e-03 | 2.4e-03 | 6.2e-04 | 1.95, 1.94 |

Generators: λ–ω space 64/128 vs 256: 6.7e-04 / 1.0e-07; ETDRK4 time-step orders 4.00, 4.10; Burgers 512 vs 1024 solver points on the 256-point grid: 1.1e-10.
