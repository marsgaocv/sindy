# M4 negative controls (S5)

Revision `38c1fe5bdc` (dirty). Oracles: `sindy-bench/oracles/m4_oracles.py` (closed-form answers only). Each defect is a one-line patch to a temporary copy of `src/sindy`; generator `sindy-bench/tools/negative_controls_m4.py`.

Baseline (unmodified package): 11/11 oracles pass — specificity OK.

| oracle | baseline value | tol |
|---|---|---|
| `exact_single` | 1.78e-15 | 1e-10 |
| `exact_shared` | 1.55e-15 | 1e-10 |
| `exact_independent_order` | 1.33e-15 | 1e-10 |
| `fd_uniform_dt` | 1.04e-12 | 1e-04 |
| `fd_irregular` | 1.11e-12 | 1e-04 |
| `fd_no_leakage` | 1.05e-12 | 1e-04 |
| `control_exact` | 2.66e-15 | 1e-10 |
| `control_forecast` | 7.6e-12 | 1e-08 |
| `discrete_exact` | 2.22e-16 | 1e-10 |
| `batch_forecast_members` | 1.25e-14 | 1e-08 |
| `duplicate_weight` | 2.22e-15 | 1e-10 |

| defect | detected | oracles failing |
|---|---|---|
| `coef-scale-1.01` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt |
| `sign-flip` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt |
| `dropped-term` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt |
| `wrong-dt-1.01` | yes | fd_irregular, fd_no_leakage, fd_uniform_dt |
| `swapped-trajectories` | yes | batch_forecast_members, exact_independent_order |
| `leaked-boundaries` | yes | fd_no_leakage |
| `control-lag-1` | yes | control_exact, control_forecast |
| `irregular-as-uniform` | yes | fd_irregular |
| `discrete-target-shift` | yes | discrete_exact |
| `batch-member-swap` | yes | batch_forecast_members |
| `weights-ignored` | yes | duplicate_weight |

All defects detected: True.
