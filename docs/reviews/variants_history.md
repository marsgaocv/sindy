# Selected SINDy variants: review history of the ConstrainedSR3 failure check

Moved verbatim from `docs/guide/variants.md` (section "Equality-constrained SR3") in M8d (U15).
The user guide keeps a one-line summary.

With `project_output=True`, a returned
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
