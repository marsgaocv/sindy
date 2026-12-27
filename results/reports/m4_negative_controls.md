# M4 negative controls (S5)

Revision `a0e419ed20`. Oracles: `sindy-bench/oracles/m4_oracles.py` (closed-form answers only). Each defect is a one-line patch to a temporary copy of `src/sindy`; generator `sindy-bench/tools/negative_controls_m4.py`.

Baseline (unmodified package): 14/14 oracles pass — specificity OK.

| oracle | baseline value | tol |
|---|---|---|
| `exact_single` | 0 | 1e-10 |
| `exact_shared` | 1.39e-17 | 1e-10 |
| `exact_independent_order` | 1.39e-17 | 1e-10 |
| `fd_uniform_dt` | 1.04e-12 | 1e-04 |
| `fd_irregular` | 1.12e-12 | 1e-04 |
| `fd_no_leakage` | 1.05e-12 | 1e-04 |
| `control_exact` | 0 | 1e-10 |
| `control_forecast` | 7.59e-12 | 1e-08 |
| `discrete_exact` | 0 | 1e-10 |
| `batch_forecast_members` | 1.33e-14 | 1e-08 |
| `duplicate_weight` | 6.25e-17 | 1e-10 |
| `zoh_forecast_rk4` | 4.44e-16 | 1e-10 |
| `group_rule_rms` | 0 | 5e-01 |
| `batch_isolation_nonpolynomial` | 1.1e-16 | 1e-12 |

| defect | detected | oracles failing |
|---|---|---|
| `coef-scale-1.01` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt, zoh_forecast_rk4 |
| `sign-flip` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt, zoh_forecast_rk4 |
| `dropped-term` | yes | batch_forecast_members, control_exact, control_forecast, discrete_exact, exact_independent_order, exact_shared, exact_single, fd_irregular, fd_no_leakage, fd_uniform_dt, zoh_forecast_rk4 |
| `wrong-dt-1.01` | yes | fd_irregular, fd_no_leakage, fd_uniform_dt |
| `swapped-trajectories` | yes | batch_forecast_members, exact_independent_order |
| `leaked-boundaries` | yes | fd_no_leakage |
| `control-lag-1` | yes | control_exact, control_forecast, zoh_forecast_rk4 |
| `irregular-as-uniform` | yes | fd_irregular |
| `discrete-target-shift` | yes | discrete_exact |
| `batch-member-swap` | yes | batch_forecast_members, batch_isolation_nonpolynomial |
| `weights-ignored` | yes | duplicate_weight |
| `zoh-next-sample` | yes | zoh_forecast_rk4 |
| `group-rule-max` | yes | group_rule_rms |
| `group-rule-mean` | yes | group_rule_rms |
| `batch-nan-unmasked` | yes | batch_isolation_nonpolynomial |

All defects detected: True.
