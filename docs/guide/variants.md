# Selected SINDy variants (M5c)

This page covers equality-constrained SR3, weighted SR3, selective STLSQ thresholding,
ensembles and the parameterized library. All of them use NumPy/SciPy only and float64 only.
Coefficients are `Ξ` with shape `(n_features, n_targets)`, as everywhere else in `sindy`.

## Equality-constrained SR3 (OPT-17, UTL-11)

```python
import numpy as np, sindy

# Constraints C · vec(Ξ) = d. With "feature" order (default), vec(Ξ) = Ξ.ravel(),
# so entry (p, j) is column p * n_targets + j.
P, D = 10, 3                      # e.g. polynomial degree 2 on (x, y, z)
C = np.zeros((1, P * D)); d = np.zeros(1)
C[0, 1 * D + 0], C[0, 2 * D + 1] = 1.0, -1.0       # Ξ[1,0] == Ξ[2,1]
opt = sindy.ConstrainedSR3(lam=0.1, nu=1.0, regularizer="l0",
                           constraint_lhs=C, constraint_rhs=d)
model = sindy.SINDy(library=sindy.Polynomial(2), optimizer=opt).fit(x, t=t)
model.solver_status.constraint_residual            # ||C vec(Ξ) - d||_inf
```

- Constraints act on the coefficients in physical units, also with `normalize_columns=True`
  (PySINDy constrains the normalized ones; class 3).
- `constraint_order="target"` takes upstream's default layout (index `j * P + p`);
  `sindy.reorder_constraints(C, n_features, output_order)` converts between the two.
- The relaxed step is a closed-form KKT solve: the constraint rows are orthonormalized by
  SVD, and the Schur complement `A (H⁻¹ ⊗ I) Aᵀ` is solved by symmetric eigendecomposition.
  Its eigenvalues are bounded below by `1 / (σ_max² + 1/ν)`. A Schur complement below half of
  that bound means the solve is numerically singular and is reported as an error. This check
  follows C5.
- Feasibility checks: when `rank [C | d] > rank C`, the constraints are inconsistent and the
  solve raises a `ValueError` that gives both ranks and the least-squares misfit. Redundant
  rows (rank deficiency of C) emit a `UserWarning`, and the system is replaced by an
  orthonormal basis of its rows. Nearly dependent rows (condition number of the retained
  rows above 1/√eps ≈ 6.7e7) emit a `UserWarning`. With `project_output=True`, a returned
  `Ξ` is reported as `state="failed"` in two cases (review M5-R3, re-reviews N-3 and R2-3):
  (a) some row i has |C_i ξ - d_i| > 1e-8·(|d_i| + Σ_j |C_ij ξ_j|) + 64·eps·κ·‖C_i‖·‖ξ‖
  in the units of the solve (κ the condition number of the projection's Schur complement);
  every term scales with a row of C and its d_i and with Ξ and d together, so the test does not
  depend on row scaling or on the units of the data; a support of the sparse variable whose
  projection fails the test is replaced by the larger support (the constrained coefficients
  added); (b) the rows are nearly dependent and the constraints force a blow-up (M6.5c
  correction; evidence `research/m6_5/constraint_check.md`). With the rows normalized and
  `C = U Σ Vᵀ`, call a direction *nearly dependent* when σ_i < σ_max·√eps (the warning gate,
  condition above 1/√eps ≈ 6.7e7). Every `Ξ` that satisfies the constraints has, along those
  directions, at least the component `F = ‖Σ_w⁻¹ U_wᵀ d‖` (the constraints alone set it).
  Let `S` be the norm of the minimum-norm least-squares solution of Θξ ≈ y (numerical rank of
  Θ, no ridge term, so it scales with the data like `Ξ` and does not depend on ν) plus the
  norm of the well-conditioned part of `C⁺d`. The fit is `failed` when
  **cond > 1/√eps, F > S, and either ‖Ξ‖ > S/√eps or ‖y − ΘΞ‖ > ‖y‖** (the constrained fit is
  worse than `Ξ = 0`). All norms are Frobenius norms in solve units. The message gives F, F/S,
  which clause fired, and the remedy (drop near-duplicate rows or check `constraint_rhs`).
  Why this rule: a consistent system with nearly dependent rows forces F no larger than the
  weak part of its consistent solution, so it is not flagged when that solution fits the data;
  a nearly inconsistent one (rows that differ by ε with right-hand sides that differ by δ)
  forces F ≈ δ/ε. Such a solution is backward stable, so (a) cannot see it.
  **Correction (M6.5c, re-review n-11, n-12).** Until M6 the rule was cond > 1/√eps and
  ‖Ξ‖ > 1/√eps·‖least-squares fit‖. Blow-ups below that bound (for example |Ξ| ≈ 1.8e6 with
  true coefficients ≈ 2) were reported as `converged`, and with y ≡ 0 every nearly dependent
  system, even a consistent one, was `failed` with the message "inf x larger". On the M6.5c
  grid (Θ scale 1e-8 to 1e6, y scale 1e-6 to 1e6, ν 1e-12 to 1e6, both `normalize_columns`
  settings, well-posed, consistent, near-inconsistent, y ≡ 0 and rank-deficient-Θ null-space
  pins; 3,726 fits) the old rule had 612 true positives, 576 false negatives and 213 false
  positives; the new rule has 1,188, 0 and 0. Tests: `tests/sindy/test_m6_5c_correctness.py`
  (both boundaries of every clause and of the σ gate), `tests/sindy/test_m6d_numerics.py`,
  `tests/sindy/test_m6_review_fixes.py`.
  **Not covered.** Below the gate (cond ≤ 1/√eps, no warning) nothing is checked: the
  constraints are then determined to at least about 8 digits, and the coefficients are what
  they ask for, however large (for example 1.8e6 at cond ≈ 1e7). A blow-up along the null
  space of a rank-deficient Θ is caught only by the magnitude clause, because it does not
  change the fit.
- `project_output=True` (default, a class-3 change) returns a final constrained least-squares
  solve on the support of the sparse variable, so the returned `Ξ` satisfies the constraints
  to rounding. Upstream returns the sparse variable, which does not satisfy them in general.
  Set `project_output=False` to get upstream's output.
- Inequality constraints (OPT-18) are not native: `inequality_constraints=True` raises an
  error that points to the PySINDy reference adapter (`sindy-bench/adapters/pysindy_ref.py`).

## Weighted SR3 (OPT-13)

```python
w = np.ones((P, D)); w[0] = 0.0                   # never penalize the constant term
opt = sindy.SR3(lam=0.1, regularizer="weighted_l1", weights=w)
```

`regularizer` is one of `weighted_l0`, `weighted_l1` or `weighted_l2`, and `weights` must
be a non-negative `(n_features, n_targets)` array. The effective threshold is `lam * weights`.
Uniform weights reproduce the unweighted solver bitwise. Weights also work with
`ConstrainedSR3`.

## Selective STLSQ thresholding (OPT-10)

```python
opt = sindy.STLSQ(threshold=0.1, alpha=0.05, sparse_ind=(4, 5, 6, 7, 8, 9))
```

Only the listed feature columns are thresholded; the other columns are always kept and are
not ridge-penalized. The ridge applies to the sparse columns only, as in upstream, and is
implemented with augmented design rows. The D-0016 gated solve is unchanged, and `alpha=0` or
`sparse_ind=None` gives plain STLSQ bitwise. In `shared_support` (group) mode, the kept
columns are in the shared support for every target. Native output is the full `Ξ`; upstream
splits it into `coef_` (sparse columns) and `optvar_non_sparse_`.

## Ensembles (ENS-01..03)

```python
ens = sindy.Ensemble(sindy.STLSQ(threshold=0.1), bagging=True, n_models=50,
                     n_subset=None, with_replacement=True, seed=0, aggregator="median")
model = sindy.SINDy(library=sindy.Polynomial(2), optimizer=ens).fit([x1, x2], t=dt)
model.ensemble.coef_list    # (n_models, P, D)
model.ensemble.inclusion    # (P, D) fraction of models with a nonzero entry
```

- **Bagging** resamples rows within each trajectory. Each trajectory contributes a share of
  `n_subset` proportional to its length (largest-remainder rounding). Rows never cross a
  trajectory or split boundary. The default `n_subset` is N with replacement and `int(0.6 N)`
  without; asking for more rows than exist without replacement is an error.
- **Library ensemble** (`library_ensemble=True`) drops `n_candidates_to_drop` random columns
  for each model; a dropped column has a zero coefficient.
- `aggregator` is `"median"`, `"mean"` or a callable `f(coef_list) -> (P, D)`.
  With a `ConstrainedSR3` base optimizer only `"mean"` preserves the linear equality
  constraints (every member satisfies them, so their average does); the median in general does
  not. The ensemble status reports `constraint_residual` of the aggregate and warns when the
  aggregate violates the constraints by the per-row test (a) (review M5-R4).
- `seed` seeds a fresh `numpy.random.default_rng` on every fit, and the global RNG is not
  touched. With `seed=None` the entropy drawn is recorded in the solver message.
- The trajectory modes: `shared` and `independent` work with any base optimizer.
  `shared_support` needs a base optimizer with group fitting (STLSQ); the shared support is
  then the union over trajectories of the aggregated nonzeros.

## Parameterized library (LIB-17)

```python
lib = sindy.parameterized(sindy.Polynomial(3), sindy.Polynomial(1),
                          n_states=2, n_parameters=1)
model = sindy.SINDy(library=lib).fit(xs, t=dt, u=mus)  # parameters passed as controls
```

This is `Tensor((parameter_library.on(params), feature_library.on(states)))`. Its term set
and names match PySINDy's `ParameterizedLibrary`, including the constant products.
To forecast at a new parameter value, pass that value as a constant control.

## Unsupported combinations

| combination | behaviour |
|---|---|
| `ConstrainedSR3(..., unbias=True)` | `ValueError` (unbiasing would break the constraints) |
| `inequality_constraints=True` (OPT-18) | `NotImplementedError` naming the reference adapter |
| `regularizer="weighted_*"` without `weights` | `NotImplementedError` (kept for existing tests) |
| `weights` with an unweighted regularizer | `ValueError` |
| `library_ensemble=True` with a base that has per-column settings (`weights`, `constraint_lhs`, `sparse_ind`, `initial_guess`) | `ValueError` (the column indices would no longer match) |
| `Ensemble` in `shared_support` mode with a base optimizer that has no group fitting (SR3, Lasso, ConstrainedSR3) | `NotImplementedError` |
| Callable `aggregator` | fits work, but `params()` cannot restore it after save/load |
| `model.ensemble` after `load` | `None`: the per-model coefficients are not saved |
| `parameterized` with weak-form libraries | not supported |
| PySINDy `sparse_ind` forecasts (reference side) | not available upstream, so the benchmark skips them |
