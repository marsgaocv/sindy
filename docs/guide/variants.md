# Selected SINDy variants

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
  rows above 1/√eps ≈ 6.7e7) emit a `UserWarning`.
- With `project_output=True`, a returned `Ξ` is reported as `state="failed"` when it violates
  the constraints beyond rounding, or when nearly dependent constraint rows force a blow-up. The
  message says which check fired and how to fix the constraints. Exact rule and review history:
  `docs/reviews/variants_history.md`.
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
  aggregate violates the constraints by the per-row test (`docs/reviews/variants_history.md`).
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
