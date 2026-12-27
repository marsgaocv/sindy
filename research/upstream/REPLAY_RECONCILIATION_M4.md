# Replay reconciliation, M3 -> M4

Independent test-accounting review, 2026-12-27. Machine-readable records: `replay_reconciliation_m4.jsonl` (one object per test). Proposed link corrections: `test_link_overrides_m4_proposed.jsonl`.

## Runs

- M3: `results/replay/20261227-033204` (59 failures, all in the "only M3/compat capabilities" subset: `run_replay.m3_subsets`, every disposition in {native-M3, compat-shim}).
- M4: `results/replay/20261227-122105`. Re-run by this review: `results/replay/20261227-122224` (same tree, same command). It is identical to 122105 test by test, both in replay outcome and in raw outcome.
- Intermediate M4 runs 121706, 121746 and 122010 were development iterations. 121706 had 60 collection errors from an eager SINDyDerivative refusal at import, later made lazy. They are not regressions of a committed state.

## Counts

| set | n | result |
|---|---|---|
| M3-scope failures | 59 | 53 fixed, genuine; 4 fixed, genuine but partial (some assertions vacuous or a code path not reached); 0 fixed spuriously; 2 still failing (upstream internals) |
| other outcome changes (pending implementation -> unchanged pass) | 54 | 2 genuine (smoke only); 28 genuine; 21 genuine (weak); 3 genuine (partial) |
| pass -> non-pass regressions | 0 | none in replay outcome or in raw outcome. All 109 raw changes are failed/error -> passed; the 2 others were raw passes in both runs (spurious at M3) |
| M4-linked tests hidden under pending/exclusion that fail | 16 | see section 4 |

"Genuine (weak)" means that the test passes for the right reason but asserts little, for example only a length or `score <= 1`. "Spurious" means passing only because something raised. No change is spurious: every changed test has zero placeholder, stub or compat-NotImplementedError touches in the M4 run. `check_is_fitted` was verified to raise NotFittedError on every unfitted compat class (Poly, Fourier, Custom, Concat, Generalized, Tensored, STLSQ, SR3, WrappedOptimizer, SINDy). The pytest.raises tests were checked message by message.

## 1. The 59 M3-scope failures (one line each)

M3 cause codes: (b) compat gap, (c) convention difference, (d) upstream internals, as in `sindy-bench/replay/diagnoses.py`.

| # | test | M3 cause | M4 (122105 / 122224) | fixed by | evidence |
|---|---|---|---|---|---|
| 1 | `test_differentiation.py::test_base_class` | (b) abstract base classes not exposed (test passed only because a placehol | unchanged pass / unchanged pass | base classes exposed | genuine |
| 2 | `test_feature_library.py::test_change_in_data_shape[generalized_library]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 3 | `test_feature_library.py::test_concat` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 4 | `test_feature_library.py::test_fit_transform[ConcatLibrary]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 5 | `test_feature_library.py::test_fit_transform[FourierLibrary]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 6 | `test_feature_library.py::test_fit_transform[LazyFixture0]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 7 | `test_feature_library.py::test_fit_transform[LazyFixture1]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 8 | `test_feature_library.py::test_fit_transform[PolynomialLibrary0]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 9 | `test_feature_library.py::test_fit_transform[PolynomialLibrary1]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 10 | `test_feature_library.py::test_fourier_options` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 11 | `test_feature_library.py::test_generalized_library_bad_parameters[params10]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 12 | `test_feature_library.py::test_generalized_library_bad_parameters[params1]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 13 | `test_feature_library.py::test_generalized_library_bad_parameters[params2]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 14 | `test_feature_library.py::test_generalized_library_bad_parameters[params3]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 15 | `test_feature_library.py::test_generalized_library_bad_parameters[params4]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 16 | `test_feature_library.py::test_generalized_library_bad_parameters[params5]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 17 | `test_feature_library.py::test_generalized_library_bad_parameters[params6]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 18 | `test_feature_library.py::test_generalized_library_bad_parameters[params7]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 19 | `test_feature_library.py::test_generalized_library_bad_parameters[params8]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 20 | `test_feature_library.py::test_generalized_library_bad_parameters[params9]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 21 | `test_feature_library.py::test_get_feature_names[custom_library]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 22 | `test_feature_library.py::test_get_feature_names[custom_library_bias]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 23 | `test_feature_library.py::test_get_feature_names[generalized_library]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 24 | `test_feature_library.py::test_get_feature_names[library0]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 25 | `test_feature_library.py::test_get_feature_names[library1]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 26 | `test_feature_library.py::test_get_feature_names[library2]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 27 | `test_feature_library.py::test_get_feature_names[library3]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 28 | `test_feature_library.py::test_not_fitted[custom_library]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | fit-before-transform + sklearn NotFittedError | genuine |
| 29 | `test_feature_library.py::test_not_fitted[generalized_library]` | (b) GeneralizedLibrary(tensor_array / inputs_per_library) refused | unchanged pass / unchanged pass | GeneralizedLibrary tensor/inputs | genuine |
| 30 | `test_feature_library.py::test_not_fitted[library0]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | fit-before-transform + sklearn NotFittedError | genuine |
| 31 | `test_feature_library.py::test_not_fitted[library1]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | fit-before-transform + sklearn NotFittedError | genuine |
| 32 | `test_feature_library.py::test_not_fitted[library2]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | fit-before-transform + sklearn NotFittedError | genuine |
| 33 | `test_feature_library.py::test_not_implemented` | (b) abstract base classes not exposed (test passed only because a placehol | unchanged pass / unchanged pass | base classes exposed | genuine |
| 34 | `test_feature_library.py::test_polynomial_combinations[False-False-False-expected1]` | (d) PolynomialLibrary._combinations (private static) used by the test | failure / failure | - | upstream internals: calls the private static PolynomialLibrary._combinations (upstream polynomial_library.py:79); the second asser |
| 35 | `test_feature_library.py::test_polynomial_combinations[True-True-True-expected0]` | (d) PolynomialLibrary._combinations (private static) used by the test | failure / failure | - | upstream internals: same as the other parameter |
| 36 | `test_feature_library.py::test_polynomial_options[kwargs6-<lambda>]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 37 | `test_feature_library.py::test_polynomial_options[kwargs7-<lambda>]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 38 | `test_optimizers.py::test_complexity_not_fitted[SR3]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 39 | `test_optimizers.py::test_complexity_not_fitted[STLSQ]` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 40 | `test_optimizers.py::test_fit[Lasso]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 41 | `test_optimizers.py::test_fit_warn[optimizer0]` | (c) no ConvergenceWarning at max_iter | unchanged pass / unchanged pass | sklearn ConvergenceWarning | genuine (partial): the ConvergenceWarning is a real non-convergence warning, but the test's `optimizer.max_iter = 0` after construction is  |
| 42 | `test_optimizers.py::test_fit_warn[optimizer1]` | (c) no ConvergenceWarning at max_iter | unchanged pass / unchanged pass | sklearn ConvergenceWarning | genuine (partial): the ConvergenceWarning is a real non-convergence warning, but the test's `optimizer.max_iter = 0` after construction is  |
| 43 | `test_optimizers.py::test_optimizers_verbose[SR3]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine (partial): fit + check_is_fitted are genuine; verbose printing itself is not provided (documented OPT-11, the compat warns) and the |
| 44 | `test_optimizers.py::test_optimizers_verbose[STLSQ]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine (partial): fit + check_is_fitted are genuine; verbose printing itself is not provided (documented OPT-11, the compat warns) and the |
| 45 | `test_optimizers.py::test_prox_functions[L0-SR3]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 46 | `test_optimizers.py::test_prox_functions[l1-SR3]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 47 | `test_optimizers.py::test_sr3_quadratic_library[params0]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 48 | `test_optimizers.py::test_sr3_quadratic_library[params1]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 49 | `test_optimizers.py::test_sr3_quadratic_library[params4]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 50 | `test_optimizers.py::test_sr3_quadratic_library[params5]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 51 | `test_pysindy.py::test_fit_warn[params1-ConvergenceWarning]` | (c) no ConvergenceWarning at max_iter | unchanged pass / unchanged pass | sklearn ConvergenceWarning | genuine |
| 52 | `test_pysindy.py::test_get_feature_names_len` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 53 | `test_pysindy.py::test_improper_shape_input` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 54 | `test_pysindy.py::test_integration_smoothed_finite_difference` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 55 | `test_pysindy.py::test_mixed_inputs[data_1d]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 56 | `test_pysindy.py::test_mixed_inputs[data_1d_bad_shape]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 57 | `test_pysindy.py::test_mixed_inputs[data_lorenz]` | (c) sklearn check_is_fitted / estimator protocol unsupported | unchanged pass / unchanged pass | sklearn BaseEstimator | genuine |
| 58 | `test_pysindy.py::test_not_fitted` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |
| 59 | `test_sindyc.py::test_not_fitted` | (c) not-fitted errors are not sklearn.exceptions.NotFittedError | unchanged pass / unchanged pass | sklearn NotFittedError | genuine |

Fix groups (the code locations are in the jsonl `what_changed` field):

- sklearn BaseEstimator: 24
- GeneralizedLibrary tensor/inputs: 13
- sklearn NotFittedError: 11
- fit-before-transform + sklearn NotFittedError: 4
- sklearn ConvergenceWarning: 3
- base classes exposed: 2
- -: 2

## 2. Other outcome changes: 54 tests, pending implementation -> unchanged pass

| # | test | M3 reason | fixed by | evidence |
|---|---|---|---|---|
| 1 | `test_differentiation.py::test_centered_difference_variable_timestep_length` | raw failed; capabilities ['DIF-04'] are ['native-M4'] | non-uniform t | genuine (smoke only): assertion `len(fd(x, t) == len(x))` is always true (upstream test bug: len of a boolean array); evidence is only that FD runs on t = linspac |
| 2 | `test_differentiation.py::test_forward_difference_variable_timestep_length` | raw failed; capabilities ['DIF-04'] are ['native-M4'] | non-uniform t | genuine (smoke only): assertion `len(fd(x, t) == len(x))` is always true (upstream test bug: len of a boolean array); evidence is only that FD runs on t = linspac |
| 3 | `test_feature_library.py::test_fit_transform[LazyFixture2]` | raw error; capabilities ['LIB-04'] are ['native-M4']; first placeholder/NYI: com | GeneralizedLibrary tensor/inputs | genuine |
| 4 | `test_feature_library.py::test_generalized_library` | raw failed; capabilities ['LIB-04'] are ['native-M4']; first placeholder/NYI: co | GeneralizedLibrary tensor/inputs | genuine |
| 5 | `test_feature_library.py::test_output_shape[generalized_library-76]` | raw error; capabilities ['LIB-04'] are ['native-M4']; first placeholder/NYI: com | GeneralizedLibrary tensor/inputs | genuine |
| 6 | `test_feature_library.py::test_tensored` | raw failed; capabilities ['LIB-04'] are ['native-M4']; first placeholder/NYI: co | TensoredLibrary | genuine |
| 7 | `test_feature_library.py::test_tensored_library` | raw failed; capabilities ['LIB-04'] are ['native-M4']; first placeholder/NYI: co | TensoredLibrary | genuine |
| 8 | `test_pysindy.py::test_fit_discrete_time` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 9 | `test_pysindy.py::test_fit_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 10 | `test_pysindy.py::test_integration_derivative_methods[derivative_kws4]` | raw failed; capabilities ['DIF-13'] are ['native-M4']; first placeholder/NYI: co | savitzky_golay | genuine |
| 11 | `test_pysindy.py::test_predict_discrete_time` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine (weak): asserts only the length of predict(x) |
| 12 | `test_pysindy.py::test_predict_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine (weak): asserts only the length of predict(x) |
| 13 | `test_pysindy.py::test_print_discrete_time` | raw failed; capabilities ['DSC-02', 'DSC-04', 'PRT-03'] are ['native-M4']; first | DiscreteSINDy | genuine |
| 14 | `test_pysindy.py::test_score_discrete_time` | raw failed; capabilities ['DSC-02', 'DSC-05'] are ['native-M4']; first placehold | DiscreteSINDy | genuine |
| 15 | `test_pysindy.py::test_score_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-02', 'DSC-05'] are ['native-M4']; first placehold | DiscreteSINDy | genuine |
| 16 | `test_pysindy.py::test_simulate_errors` | raw failed; capabilities ['DSC-04'] are ['native-M4']; first placeholder/NYI: br | DiscreteSINDy | genuine (partial): continuous simulate(t=1) ValueError is genuine; the three DiscreteSINDy assertions are vacuous (unfitted model raises NotFittedError, a Valu |
| 17 | `test_sindyc.py::test_extra_u_warn` | raw failed; compat NotImplementedError: control inputs u -> CTL-01 is native-M4 | controls u | genuine |
| 18 | `test_sindyc.py::test_extra_u_warn_discrete` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 19 | `test_sindyc.py::test_fit_discrete_time[data_discrete_time_c]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 20 | `test_sindyc.py::test_fit_discrete_time[data_discrete_time_c_multivariable]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 21 | `test_sindyc.py::test_fit_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine |
| 22 | `test_sindyc.py::test_fit_multiple_trajectories` | raw failed; capabilities ['DAT-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine |
| 23 | `test_sindyc.py::test_fit_warn[params0-UserWarning]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine |
| 24 | `test_sindyc.py::test_fit_warn[params1-ConvergenceWarning]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine |
| 25 | `test_sindyc.py::test_get_feature_names_len` | raw failed; capabilities ['CTL-01', 'CTL-03'] are ['native-M4']; first placehold | controls u | genuine |
| 26 | `test_sindyc.py::test_improper_shape_input` | raw failed; capabilities ['CTL-01', 'CTL-02'] are ['native-M4']; first placehold | controls u | genuine |
| 27 | `test_sindyc.py::test_mixed_inputs[data_lorenz_c_1d]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine |
| 28 | `test_sindyc.py::test_mixed_inputs[data_lorenz_c_2d]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine |
| 29 | `test_sindyc.py::test_predict[data_lorenz_c_1d-optimizer0]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 30 | `test_sindyc.py::test_predict[data_lorenz_c_1d-optimizer2]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 31 | `test_sindyc.py::test_predict[data_lorenz_c_1d-optimizer4]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 32 | `test_sindyc.py::test_predict[data_lorenz_c_2d-optimizer1]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 33 | `test_sindyc.py::test_predict[data_lorenz_c_2d-optimizer3]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 34 | `test_sindyc.py::test_predict[data_lorenz_c_2d-optimizer5]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts only predict(x, u).shape == x.shape (STLSQ/SR3/Lasso) |
| 35 | `test_sindyc.py::test_predict_discrete_time[data_discrete_time_c]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'PRT-03'] are ['native-M | DiscreteSINDy | genuine (weak): length of predict(x, u) only |
| 36 | `test_sindyc.py::test_predict_discrete_time[data_discrete_time_c_multivariable]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'PRT-03'] are ['native-M | DiscreteSINDy | genuine (weak): length of predict(x, u) only |
| 37 | `test_sindyc.py::test_predict_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine (weak): length of predict(x, u) only |
| 38 | `test_sindyc.py::test_predict_multiple_trajectories` | raw failed; capabilities ['DAT-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): len(predict) == number of trajectories |
| 39 | `test_sindyc.py::test_score[data_lorenz_c_1d]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts score <= 1 only |
| 40 | `test_sindyc.py::test_score[data_lorenz_c_2d]` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (weak): asserts score <= 1 only |
| 41 | `test_sindyc.py::test_score_discrete_time[data_discrete_time_c]` | raw failed; capabilities ['DSC-02', 'DSC-05'] are ['native-M4']; first placehold | DiscreteSINDy | genuine |
| 42 | `test_sindyc.py::test_score_discrete_time[data_discrete_time_c_multivariable]` | raw failed; capabilities ['DSC-02', 'DSC-05'] are ['native-M4']; first placehold | DiscreteSINDy | genuine |
| 43 | `test_sindyc.py::test_score_discrete_time_multiple_trajectories` | raw failed; capabilities ['DSC-02', 'DSC-05'] are ['native-M4']; first placehold | DiscreteSINDy | genuine |
| 44 | `test_sindyc.py::test_score_multiple_trajectories` | raw failed; capabilities ['DAT-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): score <= 1 only |
| 45 | `test_sindyc.py::test_simulate[data_lorenz_c_1d]` | raw failed; capabilities ['CTL-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): callable u (CTL-04); asserts len(x1) == len(t) |
| 46 | `test_sindyc.py::test_simulate[data_lorenz_c_2d]` | raw failed; capabilities ['CTL-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): callable u (CTL-04); asserts len(x1) == len(t) |
| 47 | `test_sindyc.py::test_simulate_discrete_time[data_discrete_time_c]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine (weak): simulate(x0, t=n_steps, u) returns n_steps rows |
| 48 | `test_sindyc.py::test_simulate_discrete_time[data_discrete_time_c_multivariable]` | raw failed; capabilities ['DSC-01', 'DSC-02', 'DSC-04', 'DSC-05'] are ['native-M | DiscreteSINDy | genuine (weak): simulate(x0, t=n_steps, u) returns n_steps rows |
| 49 | `test_sindyc.py::test_simulate_errors` | raw failed; capabilities ['DSC-04'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (partial): simulate(t=1, u=u) ValueError genuine; the DiscreteSINDy assertion is vacuous (NotFittedError is a ValueError, same upstream) |
| 50 | `test_sindyc.py::test_simulate_with_interp[data_lorenz_c_1d]` | raw failed; capabilities ['CTL-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): interp1d callable u (CTL-04); asserts len(x1) == len(t) |
| 51 | `test_sindyc.py::test_simulate_with_interp[data_lorenz_c_2d]` | raw failed; capabilities ['CTL-04', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine (weak): interp1d callable u (CTL-04); asserts len(x1) == len(t) |
| 52 | `test_sindyc.py::test_simulate_with_vector_control_input[data_lorenz_c_1d]` | raw failed; capabilities ['CTL-05', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine |
| 53 | `test_sindyc.py::test_simulate_with_vector_control_input[data_lorenz_c_2d]` | raw failed; capabilities ['CTL-05', 'CTL-01'] are ['native-M4']; first placehold | controls u | genuine |
| 54 | `test_sindyc.py::test_u_omitted` | raw failed; capabilities ['CTL-01'] are ['native-M4']; first placeholder/NYI: co | controls u | genuine (partial): predict(x) and simulate(x0, t) without u raise TypeError('...u is required') genuinely; `model.score(x)` raises TypeError for the missing po |

Regressions: none. Every test that was `unchanged pass` at M3 is still `unchanged pass`, and no raw outcome went from passed to non-passed.

## 3. Test -> capability links for M4 capabilities

Scope: every test whose effective replay link (outcomes `capability_ids`) or inventory link (`tests.jsonl`) contains an M4 capability (CTL-01..05, DSC-01..05, PRT-03, LIB-04, LIB-05, DAT-03, DAT-04, DAT-05, DAT-M1, DIF-04, DIF-13, OPT-07), 130 tests. Added to these are the tests whose source exercises those features without a link. Those were found with a source scan of every test body (scratch script) and judged by hand, because parametrized bodies give many false scan hits. Each test body was read in `/home/mars/sindy_upstream/pysindy-v2.1.0/test`. The notebook and example links were checked by grepping the example sources.

| link source | links | correct | wrong | missing | precision | recall |
|---|---|---|---|---|---|---|
| heuristic | 109 | 57 | 52 | 50 | 0.52 | 0.53 |
| validated | 98 | 94 | 4 | 8 | 0.96 | 0.92 |
| all effective links | 207 | 151 | 56 | 58 | 0.73 | 0.72 |

"validated" means the links from `test_link_validation_m3.jsonl` that the replay prefers; "heuristic" means everything else (symbol overlap, module default, via-example).

Per capability (correct / wrong / missing):

| cap | correct | wrong | missing |
|---|---|---|---|
| CTL-01 | 32 | 4 | 14 |
| CTL-02 | 2 | 0 | 8 |
| CTL-03 | 2 | 0 | 0 |
| CTL-04 | 5 | 8 | 0 |
| CTL-05 | 2 | 1 | 1 |
| DSC-01 | 13 | 0 | 7 |
| DSC-02 | 20 | 0 | 0 |
| DSC-03 | 0 | 0 | 6 |
| DSC-04 | 6 | 11 | 0 |
| DSC-05 | 6 | 10 | 0 |
| PRT-03 | 1 | 2 | 0 |
| LIB-04 | 7 | 0 | 3 |
| LIB-05 | 20 | 0 | 1 |
| DAT-03 | 2 | 0 | 2 |
| DAT-04 | 9 | 2 | 7 |
| DAT-05 | 1 | 0 | 3 |
| DAT-M1 | 0 | 0 | 0 |
| DIF-04 | 13 | 0 | 0 |
| DIF-13 | 6 | 17 | 0 |
| OPT-07 | 4 | 1 | 6 |

Main error patterns:

- DIF-13 is linked to every `SINDyDerivative` kind by symbol overlap (spectral, finite_difference, trend_filtered). It is correct only for `kind="savitzky_golay"` (17 wrong). These wrong links kept DIF-12/14/15 tests under `pending implementation` instead of `intentional exclusion`.
- DSC-04 (simulate) and DSC-05 (score) are attached to every discrete-time test, including fit-only and predict-only tests (21 wrong). DSC-03 (predict) is never linked (6 missing).
- PRT-03 is matched by the Python built-in `print(x, u)` in `test_sindyc.py::test_predict_discrete_time` (2 wrong).
- In discrete-time tests with controls, CTL-01 and CTL-02 are missing because the module default does not reach them. Multi-trajectory discrete tests are missing DAT-04.
- UTL-14, the fixture's ODE generator and benchmark-adapter-only, is linked to `test_sindyc.py::test_bad_t[*]` and `test_mixed_inputs[*]`. Once native-M4 counts as implemented, that link would hide a real failure as `intentional exclusion`.
- In notebooks, `u` as a PDE field and any `simulate(` call are read as CTL-01/CTL-04 (10 wrong). The `sample_weight` passed to a metric in tutorial_2 is read as OPT-07.
- DAT-M1 (main-only `sample_weight` in `SINDy.fit`) has no v2.1.0 test, which is correct: the v2.1.0 test suite cannot exercise it.

Proposed override lines: 68 (`test_link_overrides_m4_proposed.jsonl`, same schema). Two caveats on applying them:

1. `inventory._override_for` applies a single override per node id, and an exact match wins. 22 of the proposed lines supersede an existing override, and their add/remove lists merge the existing correction (the reason says so).
2. The replay takes `validated_ids` from `test_link_validation_m3.jsonl` when present. For those tests (flagged in the reason) the validation file needs the same correction, or the replay will not change.

Some lines also add DAT-09, DIF-11, UTL-05 or DIA-01, or remove DIF-14/16/17. These are non-M4 corrections found along the way, and they are not counted in the precision/recall table above.

## 4. M4-linked tests under pending implementation or intentional exclusion

The capability rows of every M4 feature are still `native-M4`. `run_replay.py` maps native-M4 to `PENDING` and only {native-M3, compat-shim} to the `M3` set. As a result, any M4-linked test that fails is reported as `pending implementation` even though the capability is now implemented. Its `needs_review` flag is set when the failure is not a NotImplementedError, and 13 such rows exist in the M4 run. This review reclassified the raw results of run 122224 offline, with native-M4 moved to the implemented set: the same `classify()` from `run_replay.py` on the decompressed primary logs, done in a scratch copy, with no repository change. The result is failure 2 -> 15, pending 145 -> 117 and intentional exclusion 276 -> 291.

Tests that should run, or that hide a failure:

| test | M4 now | if native-M4 counted as implemented | class | cause |
|---|---|---|---|---|
| `test_optimizers.py::test_alternate_parameters[kwargs0]` | pending implementation | failure | compat gap | compat _Opt.fit / STLSQ.fit take no sample_weight (TypeError) although every native optimizer fit accepts sample_weight (optimizers.py:248, 420, 483); fix: forward sample_weight |
| `test_optimizers.py::test_alternate_parameters[kwargs1]` | pending implementation | intentional exclusion | compat gap | same sample_weight TypeError; becomes 'intentional exclusion' (not failure) after the reclassification only because OPT-05 copy_X is omit-with-reason, although compat accepts copy_X and the failure is OPT-07 |
| `test_optimizers.py::test_sample_weight_optimizers[SR3]` | pending implementation | failure | compat gap | _Opt.fit() got an unexpected keyword argument 'sample_weight' |
| `test_optimizers.py::test_sample_weight_optimizers[STLSQ]` | pending implementation | failure | compat gap | STLSQ.fit() got an unexpected keyword argument 'sample_weight' |
| `test_pysindy.py::test_bad_t[data_1d]` | pending implementation | failure | candidate bug | first assertion: fit(x, t='1') does not raise; compat _dt_of does float(t) on the string. The later list-t assertion would also fail: list t is accepted on purpose (FEATURE_MATRIX DAT-03 lists upstream's rejection as defect CA-5.8 |
| `test_pysindy.py::test_bad_t[data_lorenz]` | pending implementation | failure | candidate bug | same as data_1d |
| `test_sindyc.py::test_bad_t[data_lorenz_c_1d]` | pending implementation | intentional exclusion | candidate bug | same t='1' acceptance with controls; hidden as 'intentional exclusion' after reclassification because of the wrong UTL-14 fixture link (override proposed) |
| `test_sindyc.py::test_bad_t[data_lorenz_c_2d]` | pending implementation | intentional exclusion | candidate bug | same |
| `test_pysindy.py::test_fit_multiple_trajectories` | pending implementation | failure | compat gap | all model assertions pass up to the last one: t[0] = None in a per-trajectory t list raises TypeError (float(None) in _dt_of) instead of ValueError |
| `test_pysindy.py::test_simulate_discrete_time` | pending implementation | failure | candidate bug (numerical accuracy) | stop_condition np.isclose(x, 0.874363) is never met: the logistic map (mu=3.6, chaotic) is fitted with the STLSQ unbias solve on the Gram-Cholesky path (cond(Theta)=87); coefficients are off by ~1e-12 (bias -2.4e-13) vs ~1e-15 for |
| `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws8]` | pending implementation | failure | documented convention difference (needs documenting) | SavitzkyGolay(order=3, left=1, right=1) with t=arange: the native estimator refuses windows with fewer than order+1 points (ValueError 'window at sample 0 has 2 points'); upstream's derivative package fits an underdetermined polyn |
| `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws9]` | pending implementation | failure | documented convention difference (needs documenting) | same as kws8 |
| `test_pysindy.py::test_bad_multiple_trajectories` | pending implementation | failure | upstream internals | calls pysindy._core._check_multiple_trajectories (private); relink DAT-04 -> UTL-05 (omit-with-reason) |
| `test_differentiation.py::test_centered_difference_noaxis_vs_axis` | pending implementation | failure | out of scope (M5, DAT-09) | 4-D (8,8,1000,2) axis=-2 PDE layout; native raises NotImplementedError naming DAT-09/PR-04 (not logged as a compat touch, so it surfaces as a failure); add DAT-09 link |
| `test_differentiation.py::test_nd_differentiation[FiniteDifference-kwargs1]` | pending implementation | failure | out of scope (M5, DAT-09) / compat gap | 3-D (2,3,2) array with axis=-2: compat FiniteDifference takes x.shape[0] as the time axis; add DAT-09 link. Native (B,T,D) batching exists (PR-04), so a compat routing of axis=-2 on 3-D input is possible in M4 scope if wanted |
| `test_differentiation.py::test_nd_differentiation[SmoothedFiniteDifference-kwargs2]` | pending implementation | failure | out of scope (M5, DAT-09) / compat gap | same as FiniteDifference-kwargs1 |

Other M4-linked tests under pending implementation or intentional exclusion (status correct, or correct after the proposed link fixes):

- `test_differentiation.py::test_bad_t_values`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-12', 'DIF-14', 'DIF-15'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_centered_difference_hot`: pending implementation -> pending implementation after reclassification. raw failed; capabilities ['DIF-10'] are ['native-M5']; first placeholder/NYI: bridge placeholder pysindy.differentiation.SpectralDerivative._different
- `test_differentiation.py::test_centered_difference_hot_axis`: pending implementation -> pending implementation after reclassification. raw error; capabilities ['DIF-10'] are ['native-M5']
- `test_differentiation.py::test_centered_difference_xy_yx`: pending implementation -> pending implementation after reclassification. raw failed; compat NotImplementedError: FiniteDifference(axis=1) on (T, D) data -> DAT-09 is native-M5
- `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws0]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-11', 'DIF-12', 'DIF-17'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws4]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-15', 'DIF-16', 'DIF-17'] are ['benchmark-adapter-only']; first placeholder/NYI: compat NotImplementedError: SINDyDeriva
- `test_differentiation.py::test_derivative_output_shape[data_derivative_1d-derivative_kws6]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-11', 'DIF-12', 'DIF-17'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws1]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-11', 'DIF-12', 'DIF-17'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws5]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-15', 'DIF-16', 'DIF-17'] are ['benchmark-adapter-only']; first placeholder/NYI: compat NotImplementedError: SINDyDeriva
- `test_differentiation.py::test_derivative_output_shape[data_derivative_2d-derivative_kws7]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-11', 'DIF-12', 'DIF-17'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_nd_differentiation[SINDyDerivative-kwargs0]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-11', 'DIF-12', 'DIF-17'] are ['benchmark-adapter-only', 'omit-with-reason']; first placeholder/NYI: compat NotImplement
- `test_differentiation.py::test_spectral_derivative_1d`: pending implementation -> pending implementation after reclassification. raw failed; capabilities ['DIF-10', 'DIF-08'] are ['native-M5']; first placeholder/NYI: bridge placeholder pysindy.differentiation.SpectralDerivative
- `test_differentiation.py::test_spectral_derivative_2d`: pending implementation -> pending implementation after reclassification. raw failed; capabilities ['DIF-10', 'DIF-08'] are ['native-M5']; first placeholder/NYI: bridge placeholder pysindy.differentiation.SpectralDerivative
- `test_feature_library.py::test_generalized_library_pde`: pending implementation -> pending implementation after reclassification. raw error; capabilities ['PDE-01', 'PDE-02', 'DAT-09'] are ['native-M5']; first placeholder/NYI: compat NotImplementedError: FiniteDifference(axis=1) 
- `test_feature_library.py::test_generalized_library_weak_pde`: pending implementation -> pending implementation after reclassification. raw error; capabilities ['PDE-08'] are ['native-M5']
- `test_feature_library.py::test_parameterized_library`: pending implementation -> pending implementation after reclassification. raw error; capabilities ['LIB-17', 'PDE-01', 'PDE-08'] are ['native-M5']; first placeholder/NYI: bridge placeholder pysindy.differentiation.SpectralDe
- `test_pysindy.py::test_diffusion_pde`: pending implementation -> pending implementation after reclassification. raw error; capabilities ['PDE-01', 'PDE-08'] are ['native-M5']; first placeholder/NYI: bridge placeholder pysindy.differentiation.SpectralDerivative._
- `test_pysindy.py::test_integration_derivative_methods[derivative_kws3]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['DIF-15', 'DIF-16', 'DIF-17'] are ['benchmark-adapter-only']; first placeholder/NYI: compat NotImplementedError: SINDyDeriva
- `test_scikit_time.py::test_model_sindy_equivalence`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['INT-08', 'INT-09'] are ['omit-with-reason']; first placeholder/NYI: bridge placeholder pysindy.deeptime.SINDyEstimator.fit
- `test_sindyc.py::test_predict[data_lorenz_c_1d-optimizer6]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['OPT-29'] are ['benchmark-adapter-only']; first placeholder/NYI: compat NotImplementedError: optimizer of type ElasticNet
- `test_sindyc.py::test_predict[data_lorenz_c_2d-optimizer7]`: pending implementation -> intentional exclusion after reclassification. raw failed; capabilities ['OPT-29'] are ['benchmark-adapter-only']; first placeholder/NYI: compat NotImplementedError: optimizer of type ElasticNet

Recommendations:

1. At the M4 gate, treat native-M4 rows as implemented in the replay. Either update the capability dispositions, or add `native-M4` to the implemented set in `run_replay.py` and rename the stale "only M3/compat" subset. With the current table, the M4 replay understates failures (2 instead of 15).
2. Change the classifier's precedence. An excluded or benchmark-only capability (for example OPT-05, or the UTL-14/UTL-18 fixtures) should not turn a failure into `intentional exclusion` unless the failure touches that capability. Today `test_alternate_parameters[kwargs1]` and `test_sindyc.py::test_bad_t[*]` would be hidden this way.
3. Native errors that name a later-milestone capability are not logged as touches, for example the DAT-09/PR-04 NotImplementedError in `_validate`. Either log them, or add DAT-09 to the affected tests as proposed.

## 5. Candidate issues found (reproducers in the final report and the jsonl)

The replay runs 122105 and 122224 used committed HEAD 38c1fe5. The reproducers were re-checked on an export of HEAD and on the working tree; the working tree had an uncommitted change to `src/sindy/optimizers.py` at 12:30 (the D-0011 error-radius gate), made by another worker. CI-2, CI-3 and CI-5 behave identically on both trees.

- CI-1 (compat gap, OPT-07): the compat optimizers' `fit` does not accept `sample_weight`, although the native optimizers do. Four upstream tests fail.
- CI-2 (candidate bug, minor): `SINDy().fit(x, t="1")` is accepted, because `_dt_of` calls `float()` on the string.
- CI-3 (compat gap): a per-trajectory `t` list containing `None` raises TypeError instead of ValueError.
- CI-4 (compat gap): parameters changed after construction (`opt.max_iter = 0`, `opt.threshold = 100`, `opt.verbose = True`) are silently ignored, because the native object is built in `__init__`. `set_params` works. Two upstream tests pass only partly because of this.
- CI-5 (numerical accuracy, D-0011/C5): the STLSQ unbias solve on the Gram-Cholesky path loses about 3 digits against SVD at cond(Theta)=87, with a coefficient error of about 1e-12 against about 1e-15 for SVD. This is observable in `test_pysindy.py::test_simulate_discrete_time`, a chaotic logistic-map forecast with a stop condition, which passes with SVD and fails with Gram-Cholesky.
- CI-6 (undocumented convention difference): `SavitzkyGolay` refuses windows with fewer than order+1 points. Upstream's `derivative` package fits an underdetermined polynomial instead.

## 6. Negative-control observation

The replay's `coef-scale` break (all native coefficients x1.01) is detected by 0 upstream tests, at M3 (98 -> 98) and at M4 (209 -> 209). The upstream suite cannot see a 1% coefficient-scaling error. `fd-scale` is detected by 13 tests and `stlsq-threshold-x2` by 1. Coefficient-scale errors therefore need the project's own mathematical negative controls; the upstream replay does not provide them.

## Addendum (lead, after the independent M4 review: findings M-6, m-9)
The records above were written against runs 20261227-122105/122224, before the compat fixes
CI-1..CI-4 and the Gram refinement (CI-5). Every record in `replay_reconciliation_m4.jsonl` now
also carries `m4_outcome_20261227_124016`, `m4_outcome_20261227_131315` (final code, commit
a0e419e; identical outcomes test by test to 124016), the raw outcome, and `status_final`.

**The 59 M3-scope failures, final:** 55 pass; 4 fail, all classified:
- `test_polynomial_combinations[...]` ×2: upstream internals (private `_combinations`).
- `test_fit_warn[optimizer0/1]` ×2: were "fixed (partial)" above; after CI-4 the test's
  `opt.max_iter = 0` is honoured and the native validation rejects it (ValueError). Deliberate,
  documented compat difference: upstream validates `max_iter <= 0` only in the constructor
  (OPT-02 / OP-B-7); an assigned 0 only produces a non-convergence warning upstream.

**The 16 previously hidden failures, final:** 6 pass (`test_alternate_parameters[kwargs0/1]`,
`test_sample_weight_optimizers[SR3/STLSQ]`, `test_fit_multiple_trajectories`,
`test_simulate_discrete_time`); 6 fail as documented conventions (`test_bad_t` ×4: a Python list
of times is accepted, DAT-03; `test_derivative_output_shape[...kws8/9]`: SavitzkyGolay window
refusal, DIF-13); 1 intentional exclusion (`test_bad_multiple_trajectories`, upstream internals);
3 pending (M5, DAT-09: n-dimensional differentiation). Two link changes moved
`test_nd_differentiation` ValueError failures to pending: the error is the native DAT-09/PR-04
refusal of spatial layouts, i.e. genuinely M5 functionality.

**Negative controls, correction:** from run 124016 on, `coef-scale` (×1.01) **is** detected by
one upstream test (`test_pysindy.py::test_simulate_discrete_time`, 213 → 212); journal E0132
said "not detected", which was a misreading of the counts. The upstream suite is still nearly
blind to it (1 of 213 passing tests); the S5 oracles detect it in 11 of 14.
