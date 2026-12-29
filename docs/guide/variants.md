# Selected SINDy variants (M5c)

This page covers equality-constrained SR3, weighted SR3, selective STLSQ thresholding,
ensembles and the parameterized library. All of them use NumPy/SciPy only and float64 only.
Coefficients are `Ξ` with shape `(n_features, n_targets)`, as everywhere else in `sindy`.

The examples on this page share this setup (Lorenz, two trajectories):

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

def lorenz(_, v):
    return [10 * (v[1] - v[0]), v[0] * (28 - v[2]) - v[1], v[0] * v[1] - 8 / 3 * v[2]]

dt = 0.002
t = np.arange(0, 10, dt)
x1 = solve_ivp(lorenz, (0, t[-1]), [-8.0, 8.0, 27.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T
x2 = solve_ivp(lorenz, (0, t[-1]), [5.0, -5.0, 20.0], t_eval=t, rtol=1e-12, atol=1e-12).y.T
```

## Equality-constrained SR3 (OPT-17, UTL-11)

```python
# Constraints C · vec(Ξ) = d. With "feature" order (default), vec(Ξ) = Ξ.ravel(),
# so entry (p, j) is column p * n_targets + j.
P, D = 10, 3                      # e.g. polynomial degree 2 on (x, y, z)
C = np.zeros((1, P * D)); d = np.zeros(1)
C[0, 1 * D + 0], C[0, 2 * D + 1] = 1.0, -1.0       # Ξ[1,0] == Ξ[2,1]
opt = sindy.ConstrainedSR3(lam=0.1, nu=1.0, regularizer="l0",
                           constraint_lhs=C, constraint_rhs=d)
model = sindy.fit(x1, t, library=sindy.Polynomial(2), optimizer=opt)
model.status.solver.state                          # 'converged'
model.status.solver.constraint_residual            # ||C vec(Ξ) - d||_inf, here 5e-13
```

- Constraints act on the coefficients in physical units, also with `normalize_columns=True`
  (PySINDy constrains the normalized ones; class 3).
- `constraint_order="target"` takes upstream's default layout (index `j * P + p`);
  `sindy.optimizers.reorder_constraints(C, n_features, output_order)` converts between the two.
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
  added); (b) the rows are nearly dependent and the constraints force a blow-up (M7-R5
  rule; evidence `research/m6_5/constraint_check_v2.md`, history in
  `research/m6_5/constraint_check.md`). The check works in **column-normalized units**
  (ξ̃_p = ξ_p·‖θ_p‖, the units of `normalize_columns=True`, whatever the setting), so it does
  not depend on the scale of a library column, of Θ or of y. With the rows of C̃ normalized and
  `C̃ = U Σ Vᵀ`, call a direction *nearly dependent* when σ_i < σ_max·√eps (condition above
  1/√eps ≈ 6.7e7, the warning gate). Every `Ξ` that satisfies the constraints has, along those
  directions, at least the component `F = ‖Σ_w⁻¹ U_wᵀ d‖` (the constraints alone set it); ρ is
  its rounding uncertainty (8·m·eps·‖d‖/σ_min). Let `S` be the norm of the minimum-norm
  least-squares solution of Θ̃ξ ≈ y (numerical rank, no ridge term, independent of ν) plus the
  norm of the well-conditioned part of `C̃⁺d`, and let m_R and m_all be the best attainable
  misfits ‖y − Θξ‖ under the well-conditioned directions only and under all constraints. The
  fit is `failed` when **cond > 1/√eps and (F − ρ > S, or F > ρ and m_all > 2·m_R + ‖y‖)**
  (plus a √eps rounding allowance on the second comparison). The decision depends on the
  problem (Θ, y, C, d) only, never on the returned coefficients, and changes only the state and
  the message. The message gives F and F/S (or the misfits), which clause fired and the remedy:
  drop near-duplicate rows or check `constraint_rhs`; if the large value is intended, state the
  difference of the nearly equal rows as its own unit-norm row.
  Why this rule: a consistent system with nearly dependent rows forces F no larger than the
  weak part of its consistent solution; a nearly inconsistent one (rows that differ by ε with
  right-hand sides that differ by δ) forces F ≈ δ/ε. Such a solution is backward stable, so
  (a) cannot see it. The second clause catches the case where a nearly collinear Θ inflates S
  while the forced component lies in a direction that Θ represents well.
  **Correction (M7 review M7-R5).** The M6.5c rule required, besides F > S, either
  ‖Ξ‖ > S/√eps or a fit worse than `Ξ = 0`. A blow-up along a direction that Θ almost
  annihilates (two nearly collinear library columns) passed both: the reviewer's probe gave
  max|Ξ| = 5e5 (truth ≈ 2) reported `converged`. On the v2 evaluation (27,918 fits: the 3,726
  v1 fits plus near-collinear columns, a polynomial library on a narrow range, columns scaled
  1e-6..1e6, redundant constraints and large well-conditioned demands, each over Θ scale, y
  scale, ν, `normalize_columns` and lam) the M6.5c rule had 16,302 true positives, 2,611 false
  negatives and 12 false positives; the M7-R5 rule has 18,913, 0 and 408. The 408 (4 design
  cases × 102 settings) sit exactly at the edge of the label: the forced component is 1.014×
  the largest legitimate scale, which here is the noise-inflated least-squares fit of a
  nearly collinear Θ (see the report). Coefficients are byte-identical in all 27,918 fits.
  Tests: `tests/sindy/test_m6_5c_correctness.py` (clause boundaries, the reviewer's probe),
  `tests/sindy/test_m6d_numerics.py`, `tests/sindy/test_m6_review_fixes.py`.
  **Correction (M6.5c, re-review n-11, n-12).** Until M6 the rule was cond > 1/√eps and
  ‖Ξ‖ > 1/√eps·‖least-squares fit‖; it missed blow-ups below that bound and flagged every
  nearly dependent system with y ≡ 0 ("inf x larger"). See `constraint_check.md`.
  **Not covered.** Below the gate (cond ≤ 1/√eps, no warning) nothing is checked: the
  constraints are then determined to at least about 8 digits, and the coefficients are what
  they ask for, however large (for example 1.8e6 at cond ≈ 1e7; 396 such fits in the v2 grid,
  none flagged). Whether these should get a non-`converged` state is an open user
  decision (M7-R5); C5 allows only `converged`, `max_iter` and `failed`.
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
model = sindy.fit(x1, t, optimizer=opt)
```

`regularizer` is one of `weighted_l0`, `weighted_l1` or `weighted_l2`, and `weights` must
be a non-negative `(n_features, n_targets)` array. The effective threshold is `lam * weights`.
Uniform weights reproduce the unweighted solver bitwise. Weights also work with
`ConstrainedSR3`.

## Selective STLSQ thresholding (OPT-10)

```python
opt = sindy.STLSQ(threshold=0.1, alpha=0.05, sparse_ind=(4, 5, 6, 7, 8, 9))
model = sindy.fit(x1, t, optimizer=opt)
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
model = sindy.fit([x1, x2], dt, library=sindy.Polynomial(2), optimizer=ens)
model.ensemble["coef_list"]   # (n_models, P, D) = (50, 10, 3)
model.ensemble["inclusion"]   # (P, D) fraction of models with a nonzero entry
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
def van_der_pol(mu):
    tt = np.arange(0, 10, 0.01)
    return solve_ivp(lambda _, v: [v[1], mu * (1 - v[0] ** 2) * v[1] - v[0]], (0, tt[-1]),
                     [1.0, 0.0], t_eval=tt, rtol=1e-12, atol=1e-12).y.T

mus = [0.5, 1.0, 1.5]
xs = [van_der_pol(mu) for mu in mus]
us = [np.full((len(xi), 1), mu) for xi, mu in zip(xs, mus)]   # parameters passed as inputs
lib = sindy.libraries.parameterized(sindy.Polynomial(3), sindy.Polynomial(1),
                                    n_states=2, n_parameters=1)
model = sindy.fit(xs, 0.01, library=lib, u=us, optimizer=sindy.STLSQ(threshold=0.05))
print(model)        # x1' = -1.000 1 x0 +  1.000 u0 x1 + -1.000 u0 x0^2 x1
new = model.simulate([1.0, 0.0], steps=100, u=lambda _: np.array([1.2]))   # new parameter
```

This is `sindy.libraries.Tensor((parameter_library.on(params), feature_library.on(states)))`. Its term set
and names match PySINDy's `ParameterizedLibrary`, including the constant products.
To simulate at a new parameter value, pass that value as a constant input.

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
