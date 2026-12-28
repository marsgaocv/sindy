# M6.5c: ConstrainedSR3 check for nearly dependent constraints (re-review n-11, n-12)

Status: correction to the `failed` state of `ConstrainedSR3` with `project_output=True`.
Nothing else changes: the coefficients, the iterations, the warnings and every other optimizer
are as before. Only `status.state` and `status.message` change, and only when the constraint
rows are nearly dependent (row condition number above 1/√eps).

Evidence:
- `research/m6_5/probes/constraint_check_grid.py` (probe; the labels come from the design,
  not from the solver).
- `constraint_check_before.json`: the probe run on the `checkpoint/m6-verified` sources
  (2642ffe1; `src/` is identical at ea76d846).
- `constraint_check_after.json`: the probe run on this change.
- Tests: `tests/sindy/test_m6_5c_correctness.py`.

## 1. What the old rule did

When the constraint rows were nearly dependent (cond > 1/√eps ≈ 6.7e7, the level at which a
`UserWarning` is already emitted), the old rule set `failed` iff
‖Ξ‖ > 1/√eps · ‖Ξ_ref‖. Here Ξ_ref is the minimum-norm least-squares solution of Θξ ≈ y.

Two problems:
- **n-12 (false negatives).** The rule is a fixed threshold on the amplification. Blow-ups
  between about 1e2× and 6.7e7× were reported as `converged` or `max_iter`, for example
  |Ξ| = 1.84e6 when the generating coefficients are about 2.
- **n-11 (false positives and wording).** With y ≡ 0, Ξ_ref = 0, so the amplification is
  infinite for any nonzero Ξ. Even consistent systems were then `failed`, with the message
  "inf x larger". The same rule also failed rank-deficient-Θ null-space pins (‖Ξ‖ ≈ 1e10)
  that carry a consistent near-copy row, because the pinned null-space component is not part
  of Ξ_ref.

## 2. Analysis

Normalize the rows of C (this does not change the constraint set) and write C = UΣVᵀ over its
numerical rank. Call direction i *nearly dependent* (weak) when σ_i < σ_max·√eps. Any ξ with
Cξ = d satisfies Vᵀξ = Σ⁻¹Uᵀd. Its component along the weak directions is therefore fixed by
the constraints alone:

    F = ‖Σ_w⁻¹ U_wᵀ d‖   (exact lower bound on the weak part of every feasible ξ)

The rest of C⁺d, along the well-conditioned directions, has norm F_s.

- **Consistent system.** Suppose a solution ξ* exists with modest size (for example a near-copy
  row with the matching right-hand side). Then U_wᵀd = Σ_w V_wᵀξ*, so F = ‖V_wᵀξ*‖ ≤ ‖ξ*‖.
- **Nearly inconsistent system.** Take two rows that differ by ε·g, with right-hand sides that
  differ by δ. Then F ≈ δ/(ε‖g‖/√2). This grows without bound as ε → 0, and it does not
  depend on the data.

So a blow-up is attributable to the near dependence exactly when F is large compared with the
scale that the rest of the problem sets, S = ‖Ξ_ref‖ + F_s. That is the data fit plus what the
well-conditioned constraints demand. This scale has the units of Ξ and does not depend on ν
(Ξ_ref has no ridge term; M6-R5).

F > S alone is not sufficient. A consistent nearly dependent system that pins a null-space
component of a rank-deficient Θ legitimately has F > S, and it does not affect the fit. The
new rule therefore also requires evidence that the coefficients are unusable. Either they are
astronomically large (the old magnitude clause, kept unchanged), or the constrained fit
explains the data worse than Ξ = 0. Both are threshold-free statements, except for the 1/√eps
gate that is shared with the existing warning.

### The rule

    failed  ⇔  cond(C_normalized) > 1/√eps
               and F > S
               and ( ‖Ξ‖ > S/√eps   or   ‖y − ΘΞ‖ > ‖y‖ )

All norms are Frobenius norms in solve units. The message reports the condition number, F,
F/S, which clause fired, the maximum constraint residual and the remedy ("drop near-duplicate
rows or check constraint_rhs"). When S = 0 the message says so in words instead of printing
"inf x" (n-11).

Why the gate stays at 1/√eps: below it, a relative perturbation of C at the √eps level cannot
make the system rank-deficient. The weak part of the solution is then determined to a relative
accuracy of about eps·cond ≤ √eps (≥ 8 digits). The coefficients are what the constraints ask
for, however large, so this is a modelling question, not a numerical failure. For example, at
ε = 1e-7 the constraints themselves demand g·ξ = 1e7.

## 3. Grid and results

The design is the R3 problem of tests/sindy/test_m6d_numerics.py: 200 × 6 Θ, 2 targets,
Ξ_true entries 1, −1, 2, noise 1e-3. The grid covers:
- Θ scale a ∈ {1e-8, 1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6};
- y scale b ∈ {1e-6, 1, 1e6}, with d scaled by b/a and lam = 1e-4·b²;
- ν ∈ {1e-12, 1e-6, 1, 1e6};
- normalize_columns ∈ {False, True}.

That is 192 settings. Each setting is run with the following systems:

| family | systems | label |
|---|---|---|
| well-posed | plain; rows scaled 1e8 vs 1; homogeneous 1e10 row | negative |
| consistent | near-copy row (ε = 1e-13, 1e-9), d₃ = d₀ | negative |
| truth-consistent | near-copy row, d₃ = (row₃)·vec(Ξ_true) | negative |
| near-inconsistent | near-copy row (ε = 1e-13, 1e-9), d₃ = d₀ + δ, δ ∈ {1e-6, 1e-2, 1} | positive |
| below gate | ε = 1e-7 (cond ≈ 1e7, no warning), δ ∈ {1e-2, 1} | out of scope |
| pin | Θ with column 5 = column 4; ξ₄₀ − ξ₅₀ = 1e3 or 1e10, alone or with a consistent near-copy row | negative |

The y ≡ 0 cases (n-11) use the same systems at a = 1, with ν ∈ {1e-12, 1, 1e6} and both
normalize settings.

The labels are set independently of the solver. B is the ratio of ‖C⁺d‖ (np.linalg.lstsq) to
‖Ξ_true‖. A case is positive if cond > 1/√eps and B ≥ 10. It is negative if B ≤ 2, or if it is
legitimate by construction (the pins). No case fell between 2 and 10. There are 3,726 fits in
total.

Detection means `state == "failed"`. `max_iter` is not counted as detection, because it says
nothing about the blow-up.

| | TP | FN | FP | TN | raised | below gate (not flagged) |
|---|---|---|---|---|---|---|
| before (2642ffe1) | 612 | 576 | 213 | 1,914 | 15 | 396 |
| after | **1,188** | **0** | **0** | 2,127 | 15 | 396 |

- **Before, false negatives.** There were 576 false negatives: 235 `converged` and 341
  `max_iter`. All were near-inconsistent systems with δ/ε below about 1e8 (ε = 1e-13 with
  δ = 1e-6; ε = 1e-9 with δ = 1e-6 or 1e-2). Their returned max |Ξ| ranged from 1.7e2 to 1.8e6
  in units of b/a. This is n-12.
- **Before, false positives.** There were 213 false positives:
  - 189 `pin1e+10_nearcopy`: a rank-deficient-Θ null-space pin with a consistent near-copy
    row. The pinned component is not in the least-squares reference.
  - 24 cases with y ≡ 0 and consistent or truth-consistent near-copy rows, all with the
    message "inf x larger" (n-11).
  - The probe counted 60 "inf x" messages in total: 24 false positives and 36 true
    positives.
- **After.** No false positives and no false negatives over the grid. No message contains
  "inf". The y ≡ 0 consistent fits return the constrained coefficient 2 and are `converged`
  or `max_iter`.
- **Raised (unchanged, pre-existing).** 15 pin fits raise `FloatingPointError: constraint
  Schur complement below its certified bound`. They have a rank-deficient Θ, ν = 1e6, Θ scale
  ≥ 1e4 and no column normalization. H = ΘᵀΘ + I/ν then has a condition number of about
  1e19, so the computed Schur complement loses its positive lower bound. The error is loud,
  not silent. This is outside n-11 and n-12 and is not changed here. It is recorded as an
  open item, and the remedy for users is `normalize_columns=True` or a smaller ν.
- **Below the gate.** All 396 fits are unflagged before and after, by design (§2). The
  docs say so (`docs/guide/variants.md`, "Not covered").

### Boundary tests (`tests/sindy/test_m6_5c_correctness.py`)

- `test_blown_up_boundaries`: each clause at its boundary. The first comparison is strict at
  F = S (one ulp either way). ‖Ξ‖ is tested at S/√eps and one ulp above. ‖y − ΘΞ‖ is tested
  at ‖y‖ and one ulp above. The S = 0 case is also covered.
- `test_forced_split_gate_is_one_over_sqrt_eps`: a 2 × 2 system bisected so that cond is
  1.01 or 0.99 × 1/√eps. The second direction moves between the weak and strong parts, and
  their total is always ‖C⁺d‖.
- n-12 reproducer: δ = 1e-6, ε = 1e-13 gives |Ξ| ≈ 1.8e6. It is now `failed` through the
  misfit clause. δ = 1 is still `failed` through the magnitude clause.
- n-11: y ≡ 0 with consistent rows is not failed, and the message has no "inf".
- Below-gate (ε = 1e-7): no warning and not failed.
- Units and ν invariance: 4 extreme (a, b, ν, normalize) settings.
- The earlier tests (R2-3 at four scales, the M6-R5 120 + 120 grid and the reviewer's p7
  probe) still pass unchanged.

## 4. Default behaviour

The check runs only when cond(C) > 1/√eps, inside `SR3.fit` for `ConstrainedSR3`. Every
other optimizer and every well-conditioned constrained fit follows the same code path as at
`checkpoint/m6-verified`. Bitwise-identity evidence for representative default fits against `checkpoint/m6-verified`
is in `research/m6_5/evidence/default_fits_*.npz`, produced by
`research/m6_5/probes/default_fits_bitwise.py`. It covers STLSQ, SR3, Lasso, Ensemble(seed), a
well-posed ConstrainedSR3, DiscreteSINDy and context forecasts, comparing coefficients,
forecasts, summaries, states and messages. All 33 arrays are byte-identical.
