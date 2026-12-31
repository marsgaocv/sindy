# Public contracts: CONTRACTS-v0.9 (frozen at M2; C9 frozen under D-0009; C5 clarified by D-0011, amended by D-0016; wording aligned and C8 frozen at M7 by D-0031; API v2 amendments by D-0039; M8d usability amendments by D-0041; M8f Phase A amendments by D-0045; E1 tuning defaults by D-0046)

Status: frozen at the M2 gate (plan §4 M2: "Freeze first public contracts and dependency policy").
Changing a frozen item requires a new decision record (D-xxxx) and a version bump here. M3 implements
against this document. Items marked *provisional* may change at M3 without a new decision, but
each change must be logged here.

Source of requirements: MASTER_PLAN.md §6.1–6.4. Backend and dependency evidence: docs/backend/M2_DECISION.md.

## C1. Array shapes and axes
| Input | Canonical shape |
|---|---|
| Single ODE | `(T, D)` |
| Batched ODE | `(B, T, D)` |
| 1-D PDE | `(B, T, X, D)` (single trajectory `(T, X, D)` is accepted and promoted) |
| 2-D PDE | `(B, T, X, Y, D)` |
| Ragged | `list` of per-trajectory arrays, with aligned `t` / `u` lists |

- Time is axis `-2` for ODE input and axis `1` for batched PDE input. Coordinates are always last.
  No differentiator infers the time axis from position 0 (REF-0001 / F-0007: the upstream
  `FiniteDifference` defaults to `axis=0`, which silently differentiates in space for PDE data).
- Inputs are validated at the boundary: finite values, sample count ≥ stencil width, positive
  scalar `dt` or a strictly increasing `t` per trajectory. Uniform sampling is never inferred from
  irregular `t`. Inputs are never mutated (upstream `FiniteDifference` mutates its axis; see
  docs/reference/audit/core_api.md).

## C2. Coefficients and terms
- Ξ has shape **P × D** (features × outputs). This is the transpose of upstream `coef_` (D × P);
  the compatibility shim transposes it explicitly.
- `independent` mode returns `B × P × D`.
- Term order is deterministic and documented. For polynomial libraries it is graded
  lexicographic, the same as upstream `PolynomialLibrary`. *Provisional*: the M2 differential
  comparator matches terms in canonical form and ignores order, so exact order parity is still
  untested. An order-parity test is required at M3.
- Terms have a canonical machine form: ODE terms are exponent tuples, 1-D PDE terms are
  `("pde", a, k)` = uᵃ·∂ₓᵏu. Display names are derived from it, never the other way round.
- Intercept is the constant library column (when included); there is no separate sklearn intercept.

## C3. Trajectory modes
`shared` (default; pooled residual, equal sample weights, optional equal trajectory weights),
`independent`, `shared_support`. Verification requirements as in MASTER_PLAN §6.2. Derivatives,
delays and shifted targets are formed within each trajectory and split before stacking.

## C4. Operations are independently callable
`differentiate(X, t) -> dX`, `library.transform(X) -> Θ` with `library.terms`,
`optimizer.fit(Θ, Y) -> Ξ, status`, `simulate(rhs, x0, t) -> states, status`. A library may be a
plain callable `f(X) -> Θ` plus `names` and an output width; inheritance is not required.

## C5. Solver and integration status
Every fit and every rollout returns a status (converged / max_iter / failed, plus a message).
Integrator failure is surfaced, never returned as silently truncated output (the upstream
`simulate` ignores `solve_ivp` failure; see core_api.md). STLSQ stopping rule: support unchanged
between iterations, or `max_iter`. Near-threshold coefficients are reported in diagnostics.
Linear solves are rank-revealing (QR, or SVD with an explicit rcond). Numerical rank and condition
estimates are part of the status (M2_DECISION item 5, H-0003). LU-only solves are not used, because they do not
flag rank deficiency.
*v0.3 clarification (D-0011):* a Cholesky solve of a Gram block G_S + αI is admitted only when an
eigendecomposition of that block (the SVD of a symmetric positive semidefinite matrix) certifies full
rank (λmin ≥ 1e-8·λmax, `RANK_CERT`) and cond(G_S + αI) ≤ 1e6 (`sindy.optimizers.GRAM_COND_MAX`). Every other block, and every
rank-deficient or underdetermined one, is solved by the SVD of the design submatrix with an explicit
rcond. The method used is reported per target (`SolverStatus.solve_method`).
*v0.4 amendment (D-0016, under the conditions of D-0013):* (1) the two certificate inequalities
are decided on the computed eigenvalues widened by an error radius
E = γ_N·tr(G_S) + 8(k+2)·eps·λmax, γ_N = N·eps/(1 − N·eps), of the **unregularized** block G_S:
Cholesky iff λmin − E > 0, λmin − E ≥ 1e-8·(λmax + E) and λmax + E + α ≤ 1e6·(λmin − E + α);
any block whose decision is uncertain under ±E goes to the SVD. (2) The Cholesky solution gets one
step of corrected semi-normal-equation refinement (residual formed from Θ_S). (3) Reported rank
and cond are those of the unregularized Θ_S. **Acceptance criterion** (written before the
verification runs; `research/m4/D0011_CRITERION.md`), checked in exact rational arithmetic on the
stored float64 data: A soundness (no exactly rank-deficient block and no block with exact
cond(Θ_S) > 1.01e4 takes Cholesky); B accuracy (Cholesky error ≤ max(10·SVD error,
10(k+√N)·eps·cond(G_S+αI)) and ≤ 1e-8); C diagnostics consistent with the unregularized Θ_S and
independent of α; D no Cholesky block fails the gate exactly or lies in the undecidable band;
E STLSQ supports identical to an SVD-only reference. Verified on the original 500 p01(b)
rank-deficiency blocks and 2094 adversarial blocks (families F1–F12, N up to 1e7) plus 254
end-to-end fits: 0 violations (`results/reports/m4_d0011_verify.md`, run 4 of record).

## C6. Precision and determinism
float64 by default. float32 *fitting* via normal equations is refused, because M2 measured 1.7e-4 to 1.8e-3
coefficient error from the squared condition number. An f32 QR path may be admitted only once validated. The reviewer probe gives 6.5e-8 on lor_T2048
but 1.7e-4 on another cell, so f32 QR is not established (review N-4). float32 rollout and prediction are allowed on request (1.8e-5 measured). No global RNG mutation: randomness takes an explicit `rng` / seed (upstream
TrappingSR3 reseeds the global RNG).

## C7. Errors
Unsupported combinations raise an actionable `ValueError` or `NotImplementedError` that names the
capability ID in FEATURE_MATRIX.md. There are no silent fallbacks between devices, backends or
algorithms.

## C8. Serialization (*provisional*)
A versioned, JSON-plus-arrays format (`format_version`). It holds terms in canonical form, Ξ,
normalization transforms, time units, configuration and status. Round-trip prediction and term
order are tested.

## C9. Backend and dependency policy (frozen v0.2, D-0009)
Decision: option (B) of docs/backend/M2_DECISION.md, chosen by the project lead as a post-experiment
engineering decision. The preregistered rule's Torch-first outcome is preserved unchanged in that record.

- **Required runtime dependencies:** `numpy>=2.0`, `scipy>=1.11`. Nothing else. `import sindy` must
  work in an environment that has only these two (tested by a clean-install check).
- **Not dependencies:** `pysindy` (benchmark adapter only), `scikit-learn`, `torch`, `cvxpy`,
  `derivative`. Package code never imports them at module import time.
- **Optional extras** (introduced only when a native capability needs them, never before):
  `sindy[torch]` from M4 for batched GPU fitting and rollout where a measured gain exists;
  solver extras (e.g. cvxpy) for solver-specific variants. Each extra is imported lazily, and a
  missing extra raises an actionable error naming the extra. No silent fallback.
- **One implementation per operation.** The NumPy/SciPy code is the reference implementation.
  There is no backend-dispatch layer in M3. The extension path for M4 is: operations are plain
  functions on arrays (C4), so an optional path can supply alternative functions for named
  hot spots (batched Gram/solve, batched RHS evaluation) behind an explicit `device=` argument,
  each with an equivalence test against the NumPy path.
- **Devices:** CPU only in M3. Device moves are explicit; requesting an unavailable device raises.
- **Threads:** the package does not set BLAS thread counts; benchmarks pin them explicitly.

C1–C8 are unchanged by this version.

## v0.5 amendments (M7, D-0031) — these supersede the corresponding sentences above; the original text is kept
- **C2 term order:** no longer *provisional*. The order-parity test exists and passes
  (`tests/sindy/test_libraries.py::test_polynomial_order_matches_upstream`, docs/contracts/CONTRACT_TESTS.md C2.3).
- **C2 PDE term form:** since M5 the canonical PDE term is `("pde", exps, ((axes), channel))`
  (state exponents, then the derivative's axis multi-index and the differentiated channel), which
  generalises `("pde", a, k)` to several channels and dimensions. Display names are still derived
  from the machine form.
- **C6 float32:** float32 and integer inputs are promoted to float64; no float32 fitting path
  exists (so nothing needs refusing). float32 rollout/prediction "on request" is a permission, not an
  obligation; no `dtype=` option exists and every path computes in float64.
- **C8 serialization:** frozen at format version 2 (version 1 still read). Models that are not
  serialized (fields/PDE, HistoryModel, DirectForecaster, baselines, `model.selection`) raise an
  actionable error naming FEATURE_MATRIX PR-17.
- **C9 devices/extras:** no `device=` argument and no optional extras exist in v1; the clauses about
  them apply when such options are introduced.

## v0.6 amendments (M8b, D-0039): API v2. These supersede the corresponding sentences above; the original text is kept
- **Public API snapshot:** docs/contracts/API_v2.json replaces API_v1.json as the checked snapshot
  (API_v1.json is kept unchanged as the M7 record). The top level is 20 names plus the submodules
  `select`, `forecasting` and `pde`; the other v1 top-level names import with a FutureWarning for one
  release (docs/MIGRATION_v2.md). `sindy.simulate` is the module (the v1 function is
  `sindy.simulate.simulate`).
- **C2 accessors:** `coefficients()` and `support()` are methods (Ξ shape P × D unchanged).
- **C4 operations:** `model(x)` evaluates the right-hand side; `model.simulate(x0, t)` integrates
  from initial states (row 0 is x0); `model.forecast(steps=N)` / `model.forecast(x, steps=N)`
  continues observations from their last raw sample and returns only future rows. The v1
  `model.forecast(x0, steps)` initial-condition meaning moves to `simulate`.
- **C5 status:** `SolverStatus` gains a last field `duality_gap` (Lasso's per-output gap, which v1
  stored in `objective`). It is written to saved files only when non-empty, so format version 2 is
  unchanged and v1 files still load.
- **C7 errors:** a tuning specification (`"auto"` or a list) used outside `sindy.fit` raises an
  actionable error; the 3-D state error names `grid=` and keeps its FEATURE_MATRIX id.
- **Benchmark identity:** the frozen M7 adapters keep the v1 call forms and are not edited; v2
  copies (`sindy_candidate_v2.py`, `m6c_pilot_v2.py`) under protocols `m8b-identity-*-v2` must
  reproduce the M7 baseline outputs bitwise.

## v0.7 amendments (M8d, D-0041): usability fixes. These supersede the corresponding sentences above; the original text is kept
- **C2 display:** native `equations()`/`print()` join terms by their sign (`a x0 - b x1`) and print
  the constant term as a bare number; the PySINDy compat layer keeps PySINDy's format
  (`' 1.000 x0 + -0.500 1'`). Machine term names (`"1"`) are unchanged.
- **C5 status (diagnostics):** a `SelectionReport` gains `checks` (diagnostic messages, distinct from
  `warnings`): the discovery and rollout criteria prefer different supports (U1); a tuned
  discrete/delay map diverges when simulated across the whole validation block (U3). `sindy.fit`
  raises each as a `UserWarning`. Checks never change the selection and are not part of
  `as_dict()` (frozen adapters serialize it). PDE fits warn when an unscaled ridge `alpha`
  exceeds 1 % of the squared norm of a penalized library column that contributes at least 1 % of
  the target norm (U2); the fit is unchanged.
- **C8 serialization:** documents may carry the optional key `library_probe` (library values on a
  fixed probe input); `load(..., library=)` refuses a library whose values differ. Format version
  stays 2; documents without the key load unchecked.
- **Results:** `Forecast`, `BatchForecast`, `ContextForecast` and `BatchContextForecast` support
  `np.asarray(result)` (the states); `ContextForecast`/`BatchContextForecast` gain `.x`.
- **C9 extras:** unchanged; no `examples` extra was added (matplotlib for the example scripts is
  installed separately).

## v0.8 amendments (M8f Phase A, D-0045): usability features. These supersede the corresponding sentences above; the original text is kept
- **C2 accessors:** `coefficients(as_dict=False)` gains `as_dict=True`, giving
  `{equation: {term: value}}` with the nonzero coefficients (state names and term names as
  printed); `coefficient(equation, term)` returns one value (equation: a state name or the printed
  left-hand side such as `y'` / `y[k+1]`; term: a `term_names` entry, whitespace-normalized).
  Unknown or duplicate names raise a ValueError listing the valid names; per-trajectory models
  are looked up per member, `model[i]`. Without arguments `coefficients()` is unchanged. Delay
  models have the same two methods.
- **C4 operations:** delay models take `lag_step=s` (`sindy.fit(..., lags=L, lag_step=s)`,
  `HistoryModel(L, ..., lag_step=s)`): inputs y_k, y_{k-s}, ..., y_{k-(L-1)s}; windows passed to
  `simulate`, `predict_next` and `forecast(x)` hold `window_rows = (L-1)s + 1` rows. The default
  `s = 1` is the previous behaviour bit for bit; `lags="auto"` tunes only L. PDE models fitted on
  a grid gain `simulate(u0, t)` / `simulate(u0, steps=)` (method of lines with the library's
  spatial derivatives; every spatial axis periodic unless the library has no spatial derivative;
  weak-form models integrate the identified strong-form equation). `forecast`, `rhs` and rollouts
  of PDE models still raise.
- **C5 status:** PDE simulation reports integrator failure and divergence through the same
  `RolloutStatus` as ODE models (NaN after the last valid time). `simulate`'s `method`, `rtol`,
  `atol` defaults are written as None: "LSODA", 1e-12, 1e-12 for ODE models (unchanged) and
  "RK45", 1e-6, 1e-8 for PDE models.
- **C8 serialization:** format version 3 (versions 1 and 2 still read). Plain continuous and
  discrete models keep writing version 2 (no `pde` key), so older releases can still read them;
  version 3 is written only for delay and PDE models. It adds delay models
  (`kind: "delay"`, a `delay` block with lags, lag_step, the window convention, sampling, names
  and fitted window ends) and PDE models (a `pde` block with the grid coordinates, periodic flags
  and axis names, and the field form; PDE and weak-form libraries serialize their parameters,
  including the spatial derivative method and order). The library probe check covers PDE
  libraries (evaluated on a small field with the fitted grid's axis names and periodic flags).
  DirectForecaster, baselines and `model.selection` are still not serialized.
- **Selection report (display only):** `summary_lines()` adds a candidate table
  (`SelectionReport.candidate_lines()`): the chosen candidate and the best by the criterion, one
  column per setting that varies over the pool. `as_dict()`, `warnings` and `checks` are
  unchanged.

## v0.9 amendments (E1, D-0046): tuning defaults. These supersede the corresponding sentences above
- **Selection defaults:** with `criterion=None` both objectives score candidates by validation
  simulation error (`"rollout"`); `horizons=None` means 10/25/50 steps for `objective="discovery"`
  and 100/250/500 for `objective="forecasting"`; delay and discrete tuning and the v1 context path
  (`sindy.select.tune_context`, `sindy.forecasting.forecast(..., tune=True)`) keep 10/25/50. A
  default forecasting horizon h is kept only if h <= (validation length) - 1 - n_origins; if none is
  kept, 10/25/50 are used; either reduction is reported in `checks`. Explicit horizons that do not
  fit are reported in `warnings`. Untuned fits and every explicitly given setting are unchanged.
- **Selection report:** `SelectionReport.as_dict()` gains `"schema": 2`; all other keys unchanged.
  `summary_lines()` names the criterion in words and the horizons used.

## Changelog
- **v0 → v0.1 (2026-12-26, D-0007).** These are edits after the M2 freeze, made from the M2 review (M-3, m-12, N-4):
  - C5 now requires rank-revealing solves and rank in the status.
  - C6 narrows the float32 rule to the normal-equation solver.
  - C9 is marked not frozen, pending OD-1.

  C1–C4, C7 and C8 are unchanged.
- **v0.1 → v0.2 (2026-12-27, D-0010).** C9 frozen under D-0009 (option B). C1–C8 unchanged.
- **v0.2 → v0.3 (2026-12-27, D-0011).** C5 clarified: certified-well-conditioned Gram/Cholesky
  blocks are admitted (evidence: results/reports/m3_numerics_class2.json, m3_a003_gram_gate.json).
  C1–C4, C6–C9 unchanged.
- **v0.3 → v0.4 (2026-12-27, D-0016).** C5 amended under the user's D-0013 conditions: the
  Gram certificate is decided with an eigenvalue error margin (SVD whenever uncertain), the
  Cholesky solution is refined once, diagnostics come from the unregularized block, and the
  acceptance criterion and its verification are recorded. The v0.3 text above is kept unchanged.
  C1–C4, C6–C9 unchanged.
- **v0.4 → v0.5 (2026-12-28, D-0031, M7 freeze).** Wording aligned with the implementation (C2
  term order no longer provisional; C2 PDE term form; C6 float32 promotion) and C8 frozen at format
  version 2; C9 device/extra clauses scoped. No behaviour change. Clause → test map:
  docs/contracts/CONTRACT_TESTS.md; public API snapshot docs/contracts/API_v1.json.
- **v0.5 → v0.6 (2026-12-29, D-0039, M8b).** API v2 (see the v0.6 amendments): new snapshot
  API_v2.json, accessor methods, `simulate`/`forecast` semantics, `SolverStatus.duality_gap`,
  tuning-specification errors. Numerical algorithms and defaults unchanged; C1, C3, C6, C8 (format
  version) and C9 unchanged.
- **v0.6 → v0.7 (2026-12-29, D-0041, M8d).** Usability fixes (see the v0.7 amendments): readable
  native equation format, selection `checks`, PDE ridge warning, `library_probe` load check,
  array protocol on results. Numerical algorithms, selection and defaults unchanged; C1, C3, C6,
  C8 (format version) and C9 unchanged.
- **v0.7 → v0.8 (2026-12-30, M8f Phase A, D-0045).** Usability features (see the
  v0.8 amendments): coefficient lookup by name, delay spacing `lag_step`, PDE simulation, saving
  delay and PDE models (format version 3), candidate table in the selection summary. Defaults
  and existing outputs unchanged (default `lag_step=1` and ODE simulation bit for bit); C1, C3,
  C6, C7 and C9 unchanged.
- **v0.8 → v0.9 (2026-12-30, D-0046).** E1 tuning defaults (simulation error for discovery,
  horizons 100/250/500 for forecasting) and report schema 2. Untuned fits, explicit settings, file
  formats and C1–C9 otherwise unchanged.
