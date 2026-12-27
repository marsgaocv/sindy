# Per-system comparison: `R20261227-023628-m3-differential-v1-reference-70d4` (reference) vs `R20261227-021851-m3-differential-v1-candidate-7087` (candidate)

Paired cases: 252; unpaired: 0. Fit time is the median of per-case medians (5 repeats after 1 warm-up, 1 thread); speedup is the median of per-case ratios ref/cand. Recovery is the mean exact-recovery rate; errors are medians.

| system | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cubic_oscillator | 28 | 8.95 | 3.51 | 2.35 | 0.679 | 0.679 | 0.00228 | 0.00228 | 0.062 | 0.062 | 0 | 0 |
| duffing | 28 | 8.44 | 3.46 | 2.24 | 0.643 | 0.643 | 0.00684 | 0.00684 | 0.00504 | 0.00504 | 0 | 0 |
| hopf | 28 | 9.97 | 4.04 | 2.38 | 0.143 | 0.143 | 0.127 | 0.127 | 0.00705 | 0.00705 | 0 | 0 |
| lorenz | 28 | 14.7 | 6.79 | 2.11 | 0.571 | 0.571 | 0.0011 | 0.0011 | 0.707 | 0.707 | 0 | 0 |
| lotka_volterra | 28 | 7.85 | 2.25 | 3.07 | 0.714 | 0.714 | 0.000479 | 0.000479 | 0.00287 | 0.00287 | 0 | 0 |
| oscillator | 28 | 7.87 | 1.67 | 4.2 | 0.714 | 0.714 | 0.0019 | 0.0019 | 0.00989 | 0.00989 | 0 | 0 |
| pendulum | 28 | 8.29 | 2.59 | 3.03 | 0.5 | 0.5 | 0.00128 | 0.00128 | 0.00456 | 0.00456 | 0 | 0 |
| rossler | 28 | 14 | 6.17 | 2.02 | 0.571 | 0.571 | 0.00225 | 0.00225 | 0.0416 | 0.0416 | 0 | 0 |
| van_der_pol | 28 | 8.75 | 3.17 | 2.46 | 0.714 | 0.714 | 0.00155 | 0.00155 | 0.00588 | 0.00588 | 0 | 0 |

| preset | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lasso | 36 | 7.62 | 20.2 | 0.429 | 0.25 | 0.25 | 0.103 | 0.103 | 0.295 | 0.295 | 0 | 0 |
| sr3_l0 | 36 | 4.71 | 2.46 | 1.93 | 0.361 | 0.361 | 0.0499 | 0.0499 | 0.546 | 0.546 | 0 | 0 |
| stlsq_drop | 36 | 8.93 | 2.99 | 2.83 | 0.889 | 0.889 | 0.000415 | 0.000415 | 0.00266 | 0.00266 | 0 | 0 |
| stlsq_fd2 | 36 | 8.73 | 3.18 | 2.75 | 0.833 | 0.833 | 0.00046 | 0.00046 | 0.00584 | 0.00584 | 0 | 0 |
| stlsq_fd4 | 36 | 9.28 | 3.35 | 2.72 | 0.833 | 0.833 | 0.000148 | 0.000148 | 0.00159 | 0.00159 | 0 | 0 |
| stlsq_norm | 36 | 10 | 4.14 | 2.48 | 0 | 0 | 0.00375 | 0.00375 | 0.0101 | 0.0101 | 0 | 0 |
| stlsq_sfd | 36 | 8.98 | 4.14 | 2.32 | 0.917 | 0.917 | 0.000494 | 0.000494 | 0.00376 | 0.00376 | 0 | 0 |

| all | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 252 | 8.6 | 3.39 | 2.41 | 0.583 | 0.583 | 0.00155 | 0.00155 | 0.0128 | 0.0128 | 0 | 0 |
