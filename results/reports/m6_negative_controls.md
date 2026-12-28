# M6 negative controls

Revision `4576930dd8`. Oracles: `sindy-bench/oracles/m6_oracles.py` (expected values derived in the oracle: closed-form oscillator solutions and the Cayley–Hamilton delay recursion, exact matrix powers, expm of augmented affine systems, own delay windows, own lstsq and ridge closed form, the documented split arithmetic and reach table, the documented selection rules recomputed from the report table, the rollout criterion recomputed with an own RK4; leakage checked by perturbing ranges computed in the oracle). Each defect is a one-line patch to a temporary copy of `src/sindy`; generator `sindy-bench/tools/negative_controls_m6.py`.

Specificity: 20/20 oracles pass on the unmodified package — OK.
Sensitivity: 18/18 defects detected (5/5 leakage defects).

| oracle | baseline value | tol | checks |
|---|---|---|---|
| `history_cayley_hamilton` | 2.71e-14 | 1e-08 | HistoryModel(lags=2, Polynomial(1), threshold 1e-6) on a damped oscillator observed in x only: coefficients = Cayley–Hamilton recursion (0, 2e^{-a dt}cos(w dt), -e^{-2a dt}); forecast = analytic solution |
| `history_windows_per_trajectory` | 2.56e-16 | 1e-09 | HistoryModel(lags=3, Polynomial(1), threshold 0) on two noisy trajectories (lengths 60, 80): coefficients = lstsq on rows built per trajectory (no window spans the boundary), in the documented term order |
| `history_future_only` | 2.56e-14 | 1e-10 | history forecast returns future samples only: first predicted sample is y[k0+1] (analytic), t = dt·(1..H), for single and batched windows |
| `direct_matrix_powers` | 1.42e-16 | 1e-08 | DirectForecaster(horizons 1..6, lags=1, Polynomial(1), threshold 0) on x_{k+1} = Φ x_k: horizon-h coefficients = (0; (Φ^h)ᵀ), forecast = Φ^h x0, t = h·dt |
| `baseline_persistence` | 0 | 0e+00 | Persistence: forecast = the last window sample repeated, t = dt·(1..H) |
| `baseline_linear_ar_ridge` | 1.9e-14 | 1e-09 | LinearAR(order=3, alpha=0.7) on two noisy 2-D trajectories: coefficients = ridge closed form (AᵀA + α diag(0, 1, …, 1))⁻¹AᵀY on per-trajectory windows (intercept unpenalized); 10-step forecast = own recursion |
| `context_state_forecast` | 4.35e-12 | 1e-08 | sindy.forecast(context, H, t=t0+dt·k, Polynomial(1), threshold 0): equals 'own FD + own lstsq on the context, then expm from its last state', at absolute times t_last + dt·(1..H) |
| `context_history_forecast` | 1.68e-14 | 1e-09 | sindy.forecast(context, H, kind='history', lags=2, Polynomial(1), threshold 0): equals own windows + own lstsq + own recursion from the last 2 samples, at times t_last + dt·(1..H) |
| `context_invariance` | 0 | 0e+00 | context forecast is a function of the context only: identical states for a context cut from series with different futures, and a batch member equals its single-context forecast (tune=False and tune=True) |
| `sel_split_ranges` | 0 | 0e+00 | internal block split of one trajectory (n=1000, valid 0.25, test 0.1): purge = max documented reach over the default pool and the reference + 1 (= 17), and train / gap / valid / gap / test ranges follow the documented arithmetic |
| `sel_leak_internal_valid` | 0 | 0e+00 | leakage, internal split: perturbing the validation block (own ranges) never changes the pool configs or any candidate's training coefficients |
| `sel_leak_internal_gap` | 0 | 0e+00 | leakage, internal split: perturbing both purge gaps (own ranges) changes nothing: identical report and final coefficients |
| `sel_leak_internal_test` | 0 | 0e+00 | leakage, sealed tail (test_fraction=0.1): perturbing the test samples (own range) changes nothing in the selection or the final model |
| `sel_refit_internal` | 0 | 1e-12 | refit=True (internal split) equals SINDy(chosen config).fit on exactly [train, valid] as two segments (own ranges; gap and test excluded) |
| `sel_leak_explicit_valid` | 0 | 0e+00 | leakage, explicit validation trajectories: perturbing them never changes the pool configs or any candidate's training coefficients |
| `sel_refit_explicit` | 0 | 1e-12 | refit=True with validation= equals SINDy(chosen config).fit on the training plus the validation trajectories |
| `sel_tolerance_rule` | 0 | 0e+00 | tolerance rule (one validation unit; forecasting and discovery runs): the chosen index equals the rule recomputed from the report table (5 % of |L_best|, floor 1e-8; fewest terms, largest sparsity parameter, pool order); the fixture has several eligible candidates |
| `sel_one_se_rule` | 0 | 1e-12 | one-standard-error rule (4 validation blocks, 5 % noise, discovery): the recorded SE equals std(unit losses of best, ddof=1)/√4 and the bound, the number of eligible candidates and the chosen index equal the rule recomputed from the table (on this fixture SE and SD select different candidates) |
| `sel_rollout_score` | 1.36e-12 | 1e-09 | rollout criterion recomputed for every candidate of an explicit pool (STLSQ thresholds on Polynomial(3) plus a deliberately stiff candidate whose RK4 rollout diverges): own RK4, own features, training-std normalization, cap 10, failures charged 10; the stiff candidate must be charged (it fails) |
| `discovery_small_terms` | 0 | 0e+00 | discovery selection on a clean system with small true coefficients (0.05, 0.08; below the default threshold 0.1): exact support recovered |

| defect | class | file | what | detected | oracles failing |
|---|---|---|---|---|---|
| `history-windows-cross-trajectories` | forecasting | forecasting.py | HistoryModel concatenates a list of trajectories before building delay windows, so windows span the boundary | yes | history_windows_per_trajectory |
| `delay-window-lag-order` | forecasting | forecasting.py | delay_windows stores the lags oldest-first while forecast windows are newest-first | yes | baseline_linear_ar_ridge, context_history_forecast, history_cayley_hamilton, history_future_only, history_windows_per_trajectory |
| `direct-target-off-by-one` | forecasting | forecasting.py | DirectForecaster regresses horizon h on the target y[k+h+1] | yes | direct_matrix_powers |
| `forecast-includes-last-observation` | forecasting | forecasting.py | delay-model rollout returns the last observed sample as the first prediction | yes | baseline_linear_ar_ridge, context_history_forecast, history_cayley_hamilton, history_future_only |
| `context-times-shifted` | forecasting | forecasting.py | context forecast times start at t_last instead of t_last + dt | yes | context_history_forecast, context_state_forecast |
| `context-wrong-initial-state` | forecasting | forecasting.py | state context forecast integrates from the second-to-last context sample | yes | context_state_forecast |
| `linear-ar-window-reversed` | forecasting | baselines.py | LinearAR fits on reversed window columns (forecast windows are newest-first) | yes | baseline_linear_ar_ridge |
| `leak-pool-thresholds-train-valid` | leakage | select.py | candidate-pool threshold grid computed from train + validation rows | yes | sel_leak_explicit_valid, sel_leak_internal_valid |
| `leak-segment-overrun` | leakage | select.py | every segment slice reads 3 samples into the next block (the purge gap) before differentiation / smoothing | yes | sel_leak_internal_gap, sel_refit_internal, sel_rollout_score |
| `leak-purge-zero` | leakage | select.py | purge set to 0 although the pool holds filters with reach up to 16: training rows abut validation rows (near-duplicates), the block formerly purged is used for training | yes | sel_leak_internal_gap, sel_leak_internal_valid, sel_refit_internal, sel_rollout_score, sel_split_ranges |
| `leak-valid-into-test` | leakage | select.py | validation block placed without subtracting the sealed tail: it overlaps the test samples | yes | sel_leak_internal_gap, sel_leak_internal_test, sel_leak_internal_valid, sel_refit_internal, sel_split_ranges |
| `refit-reads-gap` | leakage | select.py | refit=True refits on one contiguous segment, reading the purge gap | yes | sel_leak_internal_gap, sel_refit_internal |
| `tolerance-most-terms` | selection | select.py | tie-break picks the eligible candidate with the most active terms | yes | discovery_small_terms, sel_one_se_rule, sel_tolerance_rule |
| `tie-break-smallest-sparsity` | selection | select.py | second tie-break prefers the smallest threshold instead of the largest | yes | sel_one_se_rule, sel_tolerance_rule |
| `one-se-without-sqrt-n` | selection | select.py | 1-SE rule uses the standard deviation instead of the standard error | yes | sel_one_se_rule |
| `rollout-failure-charged-zero` | selection | select.py | failed (diverged) rollouts charged 0 instead of the cap 10 | yes | sel_rollout_score |
| `rollout-scale-validation` | selection | select.py | criterion normalization by the validation instead of the training scale | yes | sel_rollout_score |
| `refit-training-only` | selection | select.py | refit=True refits on the training block only | yes | sel_refit_explicit, sel_refit_internal |

Notes.

* A defect counts as detected when an oracle exceeds its tolerance or raises.
* Leakage oracles perturb validation, purge-gap and sealed-test samples at index ranges computed from docs/guide/selection.md §1 (not read from the report), and require the pool, every training coefficient (`report.coefficients`) and, for gap / test, the whole report and final model to be bit-identical.
* `leak-purge-zero`: the package splits the raw observations before any differentiation, so a zero purge does not by itself let a filter read across the boundary; the defect removes the gap (training rows abut validation rows). The filter-crossing case is `leak-segment-overrun` (slices extended into the next block before differentiation).
* `sel_rollout_score` reproduces the package's origin placement exactly (rounded `linspace(0, n-1-hmax, min(20, n-hmax))` per unit, i.e. 'up to 20 evenly spaced origins' in the guide) and agrees to ~1e-12; tolerance 1e-9. Its pool contains a deliberately stiff fixture candidate (derivative targets ×1000) so that the failure charge is exercised.
* `sel_one_se_rule`: on the first fixture tried (3 blocks, 2 % noise) SE and SD selected the same candidate and `one-se-without-sqrt-n` went undetected. The oracle was strengthened, not the defect weakened: it now also checks the recorded SE, bound and number of eligible candidates against its own computation, on a fixture (4 blocks, 5 % noise) where SE and SD select different candidates.
