# First public contracts: CONTRACTS-v0.1 (frozen at M2; C9 pending OD-1)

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

## C9. Backend and dependency policy (**not frozen; blocked on OD-1**)
The M2 decision record presents two options (docs/backend/M2_DECISION.md §Options for OD-1):
- **(A) Torch-first single backend.** This is the preregistered rule outcome.
- **(B) NumPy/SciPy core with an optional Torch GPU batch path** (`sindy[torch]`, from M4). This is recommended.

Common to both options:
- `pysindy` is a benchmark adapter only and never a dependency.
- `scikit-learn` is not a dependency.
- Solver-specific packages, such as cvxpy, are optional extras.
- Device moves are explicit, with no silent device or backend fallback.

Under (A), fit threads default to 1 until H-0002 is cleared. C9 is frozen as v0 once OD-1 is decided. C1–C8 are backend-independent and frozen now.

## Changelog
- **v0 → v0.1 (2026-12-26, D-0007).** These are edits after the M2 freeze, made from the M2 review (M-3, m-12, N-4):
  - C5 now requires rank-revealing solves and rank in the status.
  - C6 narrows the float32 rule to the normal-equation solver.
  - C9 is marked not frozen, pending OD-1.

  C1–C4, C7 and C8 are unchanged.
