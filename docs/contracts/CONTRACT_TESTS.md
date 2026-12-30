# Contract → test map (CONTRACTS-v0.4, M7 freeze)

Every clause of `docs/contracts/CONTRACTS-v0.md` (C1–C9) and the package tests that enforce it.
A test enforces contract item `Cn` when its `cap` marker names `Cn`; `tests/conftest.py` then adds
the `contract(Cn, ...)` marker, so all contract tests run with

```bash
~/anaconda3/envs/sindy-dev/bin/python -m pytest -m contract tests
```

`tests/sindy/test_contract_map.py` keeps this file and the markers consistent: every test listed
below must exist and carry the clause's contract ID in its `cap` marker, every test carrying a
contract ID must be listed under a clause of that item, and every item C1–C9 must have a test.
Edit the table, then the markers (or the reverse); never one alone.

Measured at the M7 audit (worktree of `work/m7`, 2026-12-28): `-m contract` selects 163 test cases
(parametrized cases counted), all passing in 8 s; they are all in the Quick suite.

| clause | requirement | enforcing tests |
|---|---|---|
| C1.1 | Canonical ODE shapes (T, D), (B, T, D) and ragged lists with aligned t / u lists | `tests/sindy/test_model.py::test_input_validation`<br>`tests/sindy/test_m4_multi.py::test_batched_array_equals_list`<br>`tests/sindy/test_m4_multi.py::test_all_modes_unequal_lengths_and_sampling`<br>`tests/sindy/test_m4_paths.py::test_multi_trajectory_controls_and_batched_controlled_forecast` |
| C1.2 | PDE shapes (B, T, X, D) (single (T, X, D) promoted) and (B, T, X, Y, D) with explicit grid metadata | `tests/sindy/test_m5b_derivatives.py::test_grid_validation_and_metadata`<br>`tests/sindy/test_m5b_derivatives.py::test_field_layout_errors_are_actionable`<br>`tests/sindy/test_m5b_libraries.py::test_2d_heat_equation_recovered_on_anisotropic_grid`<br>`tests/sindy/test_m5b_libraries.py::test_prediction_follows_input_shape` |
| C1.3 | Time axis -2 (ODE) / 1 (batched PDE); no differentiator infers time from axis 0 | `tests/sindy/test_m5b_model.py::test_space_time_swap_is_detected_or_visibly_wrong`<br>`tests/sindy/test_m5b_derivatives.py::test_three_d_array_without_grid_is_still_an_ode_batch`<br>`tests/sindy/test_differentiation.py::test_smoothed_fd_smooths_along_time_and_reports_state` |
| C1.4 | Boundary validation: finite values, sample count >= stencil, positive scalar dt or strictly increasing t | `tests/sindy/test_model.py::test_input_validation`<br>`tests/sindy/test_differentiation.py::test_bad_dt`<br>`tests/sindy/test_differentiation.py::test_too_few_samples`<br>`tests/sindy/test_model.py::test_time_arguments`<br>`tests/sindy/test_m4_multi.py::test_multi_input_errors`<br>`tests/sindy/test_m5b_derivatives.py::test_grid_validation_and_metadata` |
| C1.5 | Uniform sampling is never inferred from irregular t | `tests/sindy/test_model.py::test_time_arguments`<br>`tests/sindy/test_m4_paths.py::test_smoothing_refuses_irregular_grid`<br>`tests/sindy/test_m4_paths.py::test_irregular_fit_recovers_system_and_forecasts_on_requested_times` |
| C1.6 | Inputs are never mutated | `tests/sindy/test_contracts.py::test_inputs_never_mutated`<br>`tests/sindy/test_differentiation.py::test_standalone_and_input_not_mutated`<br>`tests/sindy/test_optimizers.py::test_inputs_not_mutated_and_validated` |
| C2.1 | Xi is P x D; the compatibility layer transposes it to upstream D x P | `tests/sindy/test_compat.py::test_coefficients_are_targets_by_terms_and_match_native`<br>`tests/sindy/test_contract_gaps.py::test_c2_intercept_is_the_constant_library_column` |
| C2.2 | independent mode returns B x P x D | `tests/sindy/test_m4_multi.py::test_independent_equals_scalar_loop` |
| C2.3 | Deterministic term order; polynomial order graded lexicographic = upstream (order-parity test) | `tests/sindy/test_libraries.py::test_polynomial_order_matches_upstream`<br>`tests/sindy/test_m5b_libraries.py::test_term_names_and_order_follow_pysindy_1d`<br>`tests/sindy/test_contract_gaps.py::test_c2_terms_are_canonical_and_names_are_derived_from_them` |
| C2.4 | Canonical machine form of terms (exponent tuples; PDE tuples); display names derived from it | `tests/sindy/test_libraries.py::test_polynomial_columns_match_exponents`<br>`tests/sindy/test_m5b_libraries.py::test_term_names_and_order_follow_pysindy_1d`<br>`tests/sindy/test_contract_gaps.py::test_c2_terms_are_canonical_and_names_are_derived_from_them` |
| C2.5 | Intercept is the constant library column; no separate intercept | `tests/sindy/test_contract_gaps.py::test_c2_intercept_is_the_constant_library_column` |
| C3.1 | shared (default): pooled residual = correctly stacked regression; equal sample weights (duplicate = weight 2); equal trajectory weights on request | `tests/sindy/test_m4_multi.py::test_shared_equals_correctly_stacked_regression`<br>`tests/sindy/test_m4_multi.py::test_duplicating_a_trajectory_equals_weight_two`<br>`tests/sindy/test_m4_multi.py::test_equal_trajectory_weights`<br>`tests/sindy/test_model.py::test_pooled_trajectories_equal_stacked_regression`<br>`tests/sindy/test_m4_multi.py::test_shared_permutation_invariance` |
| C3.2 | independent: equals individual fits; permutation permutes; one group cannot affect another | `tests/sindy/test_m4_multi.py::test_independent_equals_scalar_loop`<br>`tests/sindy/test_m4_multi.py::test_independent_permutation_and_isolation`<br>`tests/sindy/test_m5b_model.py::test_independent_equals_separate_fits_and_permutes` |
| C3.3 | shared_support: common support with separate amplitudes; violated assumption reported | `tests/sindy/test_m4_multi.py::test_shared_support_recovers_common_terms_with_different_amplitudes`<br>`tests/sindy/test_m4_multi.py::test_shared_support_with_identical_trajectories_equals_stlsq`<br>`tests/sindy/test_m4_multi.py::test_shared_support_violated_assumption_is_reported`<br>`tests/sindy/test_m4_multi.py::test_shared_support_permutation_and_errors`<br>`tests/sindy/test_m5b_model.py::test_shared_support_with_varying_viscosity` |
| C3.4 | Derivatives, delays, weak integrals and shifted targets formed within each trajectory before stacking | `tests/sindy/test_m4_multi.py::test_no_leakage_across_trajectory_boundaries`<br>`tests/sindy/test_m5b_weak.py::test_windows_never_cross_trajectory_boundaries`<br>`tests/sindy/test_m6a_forecasting.py::test_history_windows_never_cross_trajectories`<br>`tests/sindy/test_m4_paths.py::test_discrete_multi_trajectory_boundaries_and_modes` |
| C3.5 | Batch simulation matches the corresponding independent simulation | `tests/sindy/test_m4_multi.py::test_batch_forecast_equals_member_forecasts`<br>`tests/sindy/test_m6a_forecasting.py::test_history_batch_equals_per_member_loop_and_reports_divergence`<br>`tests/sindy/test_m4_fixes.py::test_m1_batch_member_isolation_any_library` |
| C4.1 | differentiate(X, t) -> dX callable on its own | `tests/sindy/test_differentiation.py::test_standalone_and_input_not_mutated` |
| C4.2 | library.transform(X) -> Theta with library.terms; a plain callable library without inheritance | `tests/sindy/test_libraries.py::test_function_library_duck_typed`<br>`tests/sindy/test_libraries.py::test_polynomial_columns_match_exponents` |
| C4.3 | optimizer.fit(Theta, Y) -> Xi, status callable on its own | `tests/sindy/test_optimizers.py::test_stlsq_exact_recovery`<br>`tests/sindy/test_model.py::test_pooled_trajectories_equal_stacked_regression` |
| C4.4 | simulate(rhs, x0, t) -> states, status callable on its own | `tests/sindy/test_model.py::test_simulate_non_finite_rhs_reports_failure_without_hanging`<br>`tests/sindy/test_model.py::test_simulate_propagates_user_rhs_errors` |
| C5.1 | Every fit and every rollout returns a status | `tests/sindy/test_contracts.py::test_status_on_every_result` |
| C5.2 | Integrator failure surfaced, never silently truncated | `tests/sindy/test_model.py::test_forecast_failure_is_reported_not_truncated`<br>`tests/sindy/test_model.py::test_simulate_non_finite_rhs_reports_failure_without_hanging`<br>`tests/sindy/test_m4_multi.py::test_batch_rk4_member_failure_is_isolated` |
| C5.3 | STLSQ stopping rule: support unchanged or max_iter | `tests/sindy/test_optimizers.py::test_stlsq_eliminates_everything_and_max_iter`<br>`tests/sindy/test_contract_gaps.py::test_c5_stlsq_stops_when_the_support_is_unchanged` |
| C5.4 | Near-threshold coefficients reported in diagnostics | `tests/sindy/test_contract_gaps.py::test_c5_near_threshold_coefficients_are_reported_in_diagnostics`<br>`tests/sindy/test_model.py::test_summary_reports_hidden_terms_and_status` |
| C5.5 | Rank-revealing solves; numerical rank and condition estimate in the status | `tests/sindy/test_optimizers.py::test_rank_deficiency_is_reported`<br>`tests/sindy/test_optimizers.py::test_svd_solve_accurate_when_normal_equations_fail`<br>`tests/sindy/test_optimizers.py::test_poly_plus_identity_reports_rank_deficiency`<br>`tests/sindy/test_m5c_sparse_ind.py::test_alpha_zero_and_all_columns_reduce_to_plain_stlsq` |
| C5.6 | Certified Gram/Cholesky gate (v0.3 D-0011, v0.4 D-0016); solve method per target | `tests/sindy/test_optimizers.py::test_gram_gate_uses_svd_when_ill_conditioned_and_matches_it_when_not`<br>`tests/sindy/test_optimizers.py::test_gram_gate_never_certifies_rank_deficient_ridge_block`<br>`tests/sindy/test_m4_fixes.py::test_d0011_rank_knife_edge_goes_to_svd`<br>`tests/sindy/test_m4_fixes.py::test_d0011_cond_knife_edge_goes_to_svd`<br>`tests/sindy/test_m4_fixes.py::test_d0011_well_conditioned_still_uses_cholesky`<br>`tests/sindy/test_m4_fixes.py::test_ci5_gram_path_accuracy_logistic_map` |
| C5.7 | Constrained-solver status: inconsistent or blown-up constraint solves are failed, not converged (M5c, M6.5c, M7-R5) | `tests/sindy/test_m5c_constrained.py::test_inconsistent_constraints_rejected_with_ranks`<br>`tests/sindy/test_m5c_constrained.py::test_wide_curvature_range_is_not_reported_singular`<br>`tests/sindy/test_m6_5c_correctness.py::test_n12_blow_up_below_the_old_threshold_is_failed`<br>`tests/sindy/test_m6_5c_correctness.py::test_n12_large_blow_up_still_reported_by_magnitude`<br>`tests/sindy/test_m6_5c_correctness.py::test_m7_r5_reviewer_probe_is_failed`<br>`tests/sindy/test_m6_5c_correctness.py::test_m7_r5_fit_clause_when_collinearity_inflates_the_scale` |
| C6.1 | float64 by default (float32 / integer input promoted; no float32 normal-equation fit exists) | `tests/sindy/test_contracts.py::test_float64_everywhere`<br>`tests/sindy/test_libraries.py::test_integer_input_promoted_to_float` |
| C6.2 | No global RNG mutation; randomness takes an explicit rng / seed | `tests/sindy/test_contracts.py::test_no_global_rng_use`<br>`tests/sindy/test_m5c_ensemble.py::test_seeded_reproducible_and_no_global_rng` |
| C7.1 | Unsupported combinations raise ValueError / NotImplementedError naming the capability ID | `tests/sindy/test_contracts.py::test_unsupported_requests_name_capability`<br>`tests/sindy/test_contracts.py::test_sparse_input_refused`<br>`tests/sindy/test_compat.py::test_unavailable_upstream_names_name_their_capability`<br>`tests/sindy/test_m5b_model.py::test_unsupported_combinations_raise_actionable_errors`<br>`tests/sindy/test_m5c_constrained.py::test_inequality_constraints_name_the_adapter`<br>`tests/sindy/test_m5c_weighted.py::test_weight_checks`<br>`tests/sindy/test_m5c_ensemble.py::test_checks_and_round_trip`<br>`tests/sindy/test_m5c_sparse_ind.py::test_sparse_ind_checks_and_round_trip` |
| C7.2 | No silent fallback between devices, backends or algorithms | `tests/sindy/test_m4_paths.py::test_smoothing_refuses_irregular_grid`<br>`tests/sindy/test_compat.py::test_verbose_warns_instead_of_silently_ignoring`<br>`tests/sindy/test_compat.py::test_v1_keywords_raise_with_hint` |
| C8.1 | Versioned JSON format (terms in canonical form, Xi, configuration, time unit, status); round-trip prediction and term order | `tests/sindy/test_model.py::test_save_load_round_trip`<br>`tests/sindy/test_m4_paths.py::test_tensor_library_fit_forecast_and_round_trip`<br>`tests/sindy/test_m4_fixes.py::test_m6_reads_format_v1_written_by_m3` |
| C8.2 | Loading never substitutes components; unsupported saves are actionable errors | `tests/sindy/test_model.py::test_load_never_substitutes_differentiation_and_checks_shapes`<br>`tests/sindy/test_model.py::test_load_custom_library_requires_library`<br>`tests/sindy/test_m6_review_fixes.py::test_m6rr_n2_saving_an_unsupported_forecaster_is_an_actionable_error` |
| C9.1 | Runtime dependencies are numpy>=2.0 and scipy>=1.11 only; import sindy pulls no optional package | `tests/sindy/test_contracts.py::test_import_pulls_no_optional_dependencies`<br>`tests/sindy/test_contract_gaps.py::test_c9_declared_runtime_dependencies_are_numpy_and_scipy_only`<br>`tests/sindy/test_contract_gaps.py::test_c9_no_module_imports_an_optional_backend_at_import_time` |
| C9.2 | Optional extras imported lazily (scikit-learn in the compat layer only) | `tests/sindy/test_compat.py::test_compat_sklearn_conformance_is_optional` |
| C9.3 | The package does not set BLAS thread counts | `tests/sindy/test_contract_gaps.py::test_c9_package_never_sets_blas_threads` |

## Clauses without a test (contract coverage gaps)

| clause | text | why there is no test |
|---|---|---|
| C6 (float32 rollout) | float32 rollout and prediction allowed on request | permission, not obligation: no `dtype=` option exists; every path computes in float64 (C6.1). Nothing to test until such an option is added. |
| C9 (devices) | CPU only; requesting an unavailable device raises; optional accelerated paths behind an explicit `device=` with an equivalence test | no `device=` argument exists in the frozen API (Torch backend deferred, D-0026), so the clause is vacuous; a test is required when the argument is introduced. |
| C9 (missing extra) | a missing extra raises an actionable error naming the extra | no extra is declared in pyproject.toml (`[project.optional-dependencies]` absent); scikit-learn is optional in the compat layer and its absence is not an error (C9.2). |

Clauses C2.5 (intercept), C5.3 (support-unchanged stop), C5.4 (near-threshold diagnostics), C9.1
(declared dependencies, static import scan) and C9.3 (BLAS threads) had no enforcing test before
the M7 audit; `tests/sindy/test_contract_gaps.py` adds one each. No contract test revealed a
package defect.

## Contract text that no longer matches the implementation (wording only)

- **C2, PDE term form.** The contract says 1-D PDE terms are `("pde", a, k)` = uᵃ·∂ₓᵏu. Since M5 the
  canonical form is `("pde", exponents | None, ((axes), channel) | None)` (for example
  `("pde", (1,), ((1,), 0))` = u·u_x), which also covers several channels and 2-D grids
  (`tests/sindy/test_m5b_libraries.py::test_term_names_and_order_follow_pysindy_1d`). The
  contract text should be updated by a version bump (v0.5) at the M7 freeze.
- **C2, order-parity test** (*provisional* at M2: "an order-parity test is required at M3"): it
  exists (`tests/sindy/test_libraries.py::test_polynomial_order_matches_upstream`, and the upstream
  replay passes the upstream feature-name tests); the *provisional* label can be removed.
- **C6, "float32 fitting via normal equations is refused".** It is not refused with an error: every
  input is promoted to float64 and no float32 fitting path exists (C6.1). The behaviour satisfies
  the intent; the wording should say "promoted".
- **C8** is still marked *provisional*; format version 2 is read and written and version 1 is read
  (`test_m6_reads_format_v1_written_by_m3`). Freezing it is a decision for the M7 gate.

## Related freeze artefacts

- Public API snapshot: `docs/contracts/API_v1.json`, generated by `sindy-bench/tools/api_snapshot.py`,
  checked by `tests/sindy/test_api_frozen.py` (names, kinds, signatures, defaults, dataclass fields,
  bases, public members, docstring first lines, compat refusals).
