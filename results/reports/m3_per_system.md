# Per-system comparison: `R20261227-023628-m3-differential-v1-reference-70d4` (reference) vs `R20261227-024704-m3-differential-v1-candidate-708a` (candidate)

Paired cases: 252; unpaired: 0. Fit time is the median of per-case medians (5 repeats after 1 warm-up, 1 thread); speedup is the median of per-case ratios ref/cand. Recovery is the mean exact-recovery rate; errors are medians.

| system | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cubic_oscillator | 28 | 8.95 | 2.18 | 4.61 | 0.679 | 0.679 | 0.00228 | 0.00228 | 0.062 | 0.062 | 0 | 0 |
| duffing | 28 | 8.44 | 2.25 | 3.59 | 0.643 | 0.643 | 0.00684 | 0.00684 | 0.00504 | 0.00504 | 0 | 0 |
| hopf | 28 | 9.97 | 2.14 | 4.73 | 0.143 | 0.143 | 0.127 | 0.127 | 0.00705 | 0.00705 | 0 | 0 |
| lorenz | 28 | 14.7 | 5.69 | 2.32 | 0.571 | 0.571 | 0.0011 | 0.0011 | 0.707 | 0.707 | 0 | 0 |
| lotka_volterra | 28 | 7.85 | 1.77 | 3.93 | 0.714 | 0.714 | 0.000479 | 0.000479 | 0.00287 | 0.00287 | 0 | 0 |
| oscillator | 28 | 7.87 | 1.59 | 4.56 | 0.714 | 0.714 | 0.0019 | 0.0019 | 0.00989 | 0.00989 | 0 | 0 |
| pendulum | 28 | 8.29 | 2.05 | 4 | 0.5 | 0.5 | 0.00128 | 0.00128 | 0.00456 | 0.00456 | 0 | 0 |
| rossler | 28 | 14 | 3.31 | 3.86 | 0.571 | 0.571 | 0.00225 | 0.00225 | 0.0416 | 0.0416 | 0 | 0 |
| van_der_pol | 28 | 8.75 | 2.14 | 4.15 | 0.714 | 0.714 | 0.00155 | 0.00155 | 0.00588 | 0.00588 | 0 | 0 |

| preset | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| lasso | 36 | 7.62 | 21.8 | 0.432 | 0.25 | 0.25 | 0.103 | 0.103 | 0.295 | 0.295 | 0 | 0 |
| sr3_l0 | 36 | 4.71 | 2.36 | 2.04 | 0.361 | 0.361 | 0.0499 | 0.0499 | 0.546 | 0.546 | 0 | 0 |
| stlsq_drop | 36 | 8.93 | 1.77 | 4.84 | 0.889 | 0.889 | 0.000415 | 0.000415 | 0.00266 | 0.00266 | 0 | 0 |
| stlsq_fd2 | 36 | 8.73 | 1.87 | 4.63 | 0.833 | 0.833 | 0.00046 | 0.00046 | 0.00584 | 0.00584 | 0 | 0 |
| stlsq_fd4 | 36 | 9.28 | 2.16 | 4.3 | 0.833 | 0.833 | 0.000148 | 0.000148 | 0.00159 | 0.00159 | 0 | 0 |
| stlsq_norm | 36 | 10 | 2.03 | 4.77 | 0 | 0 | 0.00375 | 0.00375 | 0.0101 | 0.0101 | 0 | 0 |
| stlsq_sfd | 36 | 8.98 | 2.76 | 3.44 | 0.917 | 0.917 | 0.000494 | 0.000494 | 0.00376 | 0.00376 | 0 | 0 |

| all | n | fit ms ref | fit ms cand | speedup | exact rec ref | exact rec cand | coef err ref | coef err cand | fc NRMSE h1 ref | fc NRMSE h1 cand | fc fail ref | fc fail cand |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| all | 252 | 8.6 | 2.25 | 3.94 | 0.583 | 0.583 | 0.00155 | 0.00155 | 0.0128 | 0.0128 | 0 | 0 |
