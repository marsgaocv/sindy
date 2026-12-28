# M6.5c v2: ConstrainedSR3 blow-up check (M7 review M7-R5)

Status: **acceptance criterion and candidate rule, written before any measurement of the
candidate rule** (this section is committed before the evaluation grid is run; results are
appended below it in §R, with every deviation from this text disclosed there).

Before this text was written, only the reviewer's probe was run (to reproduce the finding). The v1 grid (`constraint_check.md`, 3,726 fits) was used to
design the v1 rule, so it is development data here. The new structured families (§2.2) are the
evaluation data; they were designed from the failure mechanism, not from runs.

## 1. Finding being fixed

Reviewer probe (M7-R5; R3 design, 200×6 Θ, Ξ_true entries 1, −1, 2, noise 1e-3), column 5 =
column 4 + c·noise, constraints row0·ξ = 0, row1·ξ = 2, (row0 + ε(e₄₀ − e₅₀))·ξ = δ.
Reproduced on 0de3901c4 (`src/` unchanged since):

| c | ε | δ | state | max\|Ξ\| | ‖y − ΘΞ‖ | ‖y‖ | F | S |
|---|---|---|---|---|---|---|---|---|
| 1e-3 | 1e-10 | 1e-6 | failed | 5e3 | 75.1 | 33 | 7.1e3 | 4.5 |
| 1e-6 | 1e-10 | 1e-6 | converged | 5e3 | 0.081 | 33 | 7.1e3 | 311 |
| 1e-6 | 1e-10 | 1e-4 | converged | 5e5 | 7.52 | 33 | 7.1e5 | 311 |
| 1e-6 | 1e-12 | 1e-6 | converged | 5e5 | 7.52 | 33 | 7.1e5 | 311 |

F > S holds in every row, but the v1 rule also requires ‖Ξ‖ > S/√eps or a fit worse than Ξ = 0.
Neither holds when the forced direction lies near the null space of Θ.

## 2. Acceptance criterion

### 2.1 Labels (from the design, computed with NumPy, never with `sindy`)

All coefficient norms are in **column-normalized units**: ξ̃_pd = ξ_pd·‖θ_p‖ (zero column: 1),
C̃ = C·diag(1/‖θ_p‖ ⊗ 1_D). These are the units of `normalize_columns=True`; they make the label
invariant to the scale of each library column, of Θ and of y. Frobenius norms throughout.

- cond: condition number of the row-normalized C̃ over its numerical rank.
- Each system declares which rows are the *designed nearly dependent* rows; C̃_s, d̃_s are the
  system without them.
- Δ = ‖C̃⁺d̃ − C̃_s⁺d̃_s‖ (minimum-norm solutions by `np.linalg.lstsq`): the coefficient norm the
  nearly dependent rows add.
- T = max(‖Ξ̃_true‖, ‖Ξ̃_LS‖, ‖C̃_s⁺d̃_s‖), Ξ̃_LS = `np.linalg.lstsq(Θ̃, Y, rcond=None)`: the
  largest legitimate scale (truth, what the data alone give, what the well-conditioned
  constraints ask for).
- damage = m_all − m_s, with m_all, m_s the minimum of ‖Y − Θ̃ξ‖ under all constraints and
  under C̃_s only (null-space parametrization, `scipy.linalg.null_space`, `np.linalg.lstsq`).

| label | condition |
|---|---|
| positive | cond > 1/√eps and (Δ ≥ 10·T or damage ≥ 2‖Y‖ + 1e-6·m_s) |
| negative | (Δ ≤ 2·T and damage ≤ 0.5‖Y‖ + 1e-6·(m_s + ‖Y‖)), or legitimate by construction (pins of a null-space direction of a rank-deficient Θ by a well-conditioned row) |
| below gate | cond ≤ 1/√eps and the positive condition otherwise holds (not scored; see §2.4) |
| grey | everything else (reported, not scored) |

`failed` counts as detection. `max_iter` and `converged` do not. Fits that raise are counted
apart.

### 2.2 Grid

- **v1 grid** (development): the 3,726 fits of `constraint_check.md`, scored with both the v1
  labels and the v2 labels.
- **v2 structured families** (evaluation), each over Θ scale a ∈ {1e-6, 1, 1e6}, y scale
  b ∈ {1e-6, 1, 1e6} (d scaled consistently), ν ∈ {1e-6, 1, 1e6}, normalize_columns ∈ {F, T},
  lam ∈ {1e-4, 1}·b²:
  - N1 near-collinear pairs: column 5 = column 4 + c·noise, c ∈ {1e-2, 1e-4, 1e-6, 1e-8,
    1e-10}; the reviewer's system (weak direction e₄₀ − e₅₀, near null of Θ) and the same with
    the weak direction e₀₀ − e₂₀ (well represented by Θ), ε ∈ {1e-10, 1e-12, 1e-13},
    δ ∈ {0, 1e-8, 1e-6, 1e-4, 1e-2, 1}.
  - N2 polynomial library on a narrow range: monomials of degree ≤ 4 of one state on
    x ∈ [1, 1 + w], w ∈ {1e-1, 1e-2}, y from a known polynomial plus noise; a near-copy of a
    constraint row, ε ∈ {1e-10, 1e-13}, δ ∈ {0, 1e-6, 1e-2, 1}.
  - N3 scaled columns: the R3 design with columns scaled by 10^k, k = (−6, −3, 0, 0, 3, 6)
    (truth rescaled so each term's contribution is unchanged); near-copy rows on the 1e-6 and on
    the 1e6 column, ε ∈ {1e-10, 1e-13}, δ ∈ {0, 1e-6, 1e-2, 1} in column-normalized units.
  - N4 redundant constraints: an exact duplicate row; row₃ = row₀ + row₁ with d₃ = d₀ + d₁;
    the same plus ε·g with d₃ + δ (ε ∈ {1e-10, 1e-13}, δ ∈ {0, 1e-6, 1}).
  - N5 strong demands: the R3 design with a well-conditioned row pinning a coefficient at 1e3
    times the truth (legitimate), with and without a consistent near-copy row.

### 2.3 Pass conditions

- **A1** FN = 0 on the positives of every family (v1 grid and v2 families), including the four
  reviewer-probe rows of §1 (regression tests).
- **A2** FP = 0 on the negatives of every family.
- **A3** Well-conditioned problems unchanged: the change may alter only `status.state` and
  `status.message`, and only when cond > 1/√eps. Coefficients bitwise identical (or ≤ 1e-12
  relative, reported) on the existing ConstrainedSR3 tests and on the m5c presets
  (csr3_raw, csr3_raw_feature, csr3_projected, csr3_pin_raw, csr3_pin_projected; lorenz seeds
  29, 37, 41, noise 0 and 0.01); states and messages identical there.
- **A4** Invariance: for each design case, the decision is the same at every (a, b, ν,
  normalize, column scaling) setting unless a fit raised or the label changes; any exception
  is listed.
- **A5** The full test suite (`./h ci`) and the earlier ConstrainedSR3 tests pass, with test
  changes limited to the clause-boundary tests of the replaced clauses.

### 2.4 Out of scope (recorded, not decided here)

Below the gate (cond ≤ 1/√eps) the constraints are determined to ≥ 8 digits and the
coefficients are what they ask for. Whether such forced blow-ups should get a non-`converged`
state is a user decision (M7-R5 asks for it explicitly). This change does not alter them; the
count is reported. C5 allows only `converged`, `max_iter` and `failed` as states, so a new
`ill_conditioned` state would be a contract change; detection therefore reports `failed` with an
actionable message.

## 3. Candidate rule (fixed before measurement)

Computed only when `project_output=True`, the row-normalized C̃ (column-normalized units) has
cond > 1/√eps, and the fit did not already fail the per-row violation test:

- C̃ = UΣVᵀ over its numerical rank; weak directions σ_i < σ_max·√eps; F = ‖Σ_w⁻¹U_wᵀd̃‖,
  F_s the same over the strong directions (as v1, in column-normalized units).
- ρ = 8·m·eps·‖d̃‖/σ_min: the rounding uncertainty of F (m rows, σ_min the smallest retained σ).
- ref = minimum-norm least-squares solution of Θ̃ξ ≈ Y at the C5 rcond; S = ‖ref‖ + F_s
  (as v1).
- ξ_R = minimizer of ‖Y − Θ̃ξ‖ under the strong directions only (V_sᵀξ = Σ_s⁻¹U_sᵀd̃),
  rank-revealing (SVD of Θ̃, then SVD of the reduced problem, explicit rcond); m_R its misfit.

    failed ⇔ F − ρ > S                                   (coefficient clause)
             or ( F > ρ and ‖Y − ΘΞ‖ > m_R + ‖Y‖ + ρ_fit )   (fit clause)

with ρ_fit = √eps·(m_R + ‖Y‖ + ‖Θ̃‖₂‖Ξ̃‖) (rounding allowance of the misfit comparison).
The coefficient clause says the constraints alone force more along their nearly dependent
directions than the data fit and the well-conditioned constraints together set; it replaces the
v1 conjunction "F > S and (‖Ξ‖ > S/√eps or ‖Y − ΘΞ‖ > ‖Y‖)", so every v1 detection remains a
detection (up to ρ and the column-normalized units). The fit clause catches the case where the
data-fit scale is inflated by a nearly collinear Θ (S large) while the forced component lies in
a direction that Θ represents well: the nearly dependent rows then move the predictions by more
than the size of the data, compared with the best fit that honours only the well-conditioned
constraints.

The message names the clause, F, S (or m_R), cond, the maximum constraint residual, and the
remedies: drop near-duplicate rows, check constraint_rhs, or, if the large value is intended,
state the difference of the nearly equal rows as its own (unit-norm) row.

## D. Deviations found before the evaluation grid was run

Found on the existing v1 tests (`tests/sindy/test_m6_5c_correctness.py`, development data)
while implementing §3; recorded here before any run of the §2.2 grid.

1. **Fit clause compared the returned Ξ.** The candidate compared ‖Y − ΘΞ‖ of the sparse SR3
   output with m_R. With Y ≡ 0 and consistent nearly dependent rows (n-11 test), the
   well-conditioned row ξ₁₁ = 2 forces predictions, the other coefficients are thresholded to 0,
   and ‖ΘΞ‖ = 28.1 > m_R = 27 + ‖Y‖ = 0: a false positive caused by sparsity, not by the
   constraints. The clause now compares two least-squares optima: m_all (all constraints) with
   m_R (well-conditioned directions only). The decision then depends on the problem only, not
   on Ξ.
2. **Fit threshold.** Even between optima, the consistent row g·ξ = 0 removes freedom that
   compensated the forced predictions (m_all = 28.1 vs m_R = 27 with Y ≡ 0). The threshold
   ‖Y‖ alone is then zero. It is now ‖Y‖ + m_R:

       fit clause:  F > ρ and m_all > 2·m_R + ‖Y‖ + ρ_fit,
       ρ_fit = √eps·(m_R + ‖Y‖ + ‖Θ̃‖₂·‖C̃⁺d̃‖).

3. **Label, same reason.** The fit-damage label is changed accordingly (damage relative to
   ‖Y‖ + m_s): positive if damage ≥ 2(‖Y‖ + m_s); negative needs damage ≤ 0.5(‖Y‖ + m_s).
   With the §2.1 wording the n-11 consistent case (labelled negative in v1) would have been grey.

The coefficient clause and the A1–A5 pass conditions are unchanged.

## R. Results (run after §D was committed)

Runs: `research/m6_5/probes/constraint_check_grid_v2.py` on the 0de3901c4 sources (before:
the M6.5c rule) and on this change (after), single-threaded. Compact outputs:
`constraint_check_v2_before.json.gz`, `constraint_check_v2_after.json.gz` (27,918 fits each;
every row carries the label quantities and a sha256 prefix of the returned coefficients).
No fit was labelled grey.

TP / FN / FP / TN (v2 labels; `failed` = detection; raised fits and below-gate fits apart):

| family | fits | before (M6.5c rule) | after (M7-R5 rule) | raised (both) | below gate (both, unflagged) |
|---|---|---|---|---|---|
| v1 grid | 3,726 | 1,188 / 0 / 0 / 2,127 | 1,188 / 0 / 0 / 2,127 | 15 | 396 |
| N1 near-collinear columns | 19,440 | 12,630 / **2,184** / 12 / 4,182 | 14,814 / **0** / **408** / 3,786 | 432 | 0 |
| N2 polynomial, narrow range | 1,728 | 1,188 / 0 / 0 / 540 | 1,188 / 0 / 0 / 540 | 0 | 0 |
| N3 columns 1e-6..1e6 | 1,728 | 648 / **427** / 0 / 366 | 1,075 / **0** / 0 / 366 | 287 | 0 |
| N4 redundant constraints | 864 | 432 / 0 / 0 / 432 | 432 / 0 / 0 / 432 | 0 | 0 |
| N5 large well-conditioned demands | 432 | 216 / 0 / 0 / 216 | 216 / 0 / 0 / 216 | 0 | 0 |
| **all** | 27,918 | 16,302 / 2,611 / 12 / 7,863 | 18,913 / 0 / 408 / 7,467 | 734 | 396 |

The v1 grid scored with its own v1 labels gives the same 1,188 / 0 / 0 / 2,127 before and after.
The before false negatives were 1,391 `converged` and 1,220 `max_iter` fits (N1: 1,337 and 847;
N3: 54 and 373).

Reviewer probe (§1): before, rows 2–4 `converged`; after, all four `failed` by the coefficient
clause (regression test `test_m7_r5_reviewer_probe_is_failed`).

**A1 (FN = 0): met** in every family.

**A2 (FP = 0): not met.** 408 false positives, all in N1: 4 design cases
(`c1e-08_null_eps1e-10_d1e-06`, `c1e-08_null_eps1e-12_d1e-08`, `c1e-10_null_eps1e-10_d0.0001`,
`c1e-10_null_eps1e-12_d1e-06`) × the 102 settings that did not raise. In every one Δ/T = 1.014:
the forced component is 1.4 % larger than the largest legitimate scale T, which here is the
noise-inflated least-squares fit of the nearly collinear pair (c = 1e-8, 1e-10). The coefficient
clause fires at F − ρ > S ≈ T, while the label calls Δ ≤ 2T negative: the candidate rule's
threshold sits inside the label's negative band, so cases at ratio 1–2 are false positives by
construction. 108 other negatives with Δ/T between 1.00 and 1.013 are not flagged. The before rule
had 12 false positives in one of the same cases (`c1e-10_null_eps1e-12_d1e-06`).
These fits are not well posed: the returned coefficients are about 1e5 × the truth both with
and without the nearly dependent row, so reporting them `failed` is arguably right. But the
criterion was written the other way and this report does not re-define it after the fact.
A coefficient threshold of 2·S would separate these cases (positives have Δ ≥ 10T ≥ 5S). That
is a post-hoc change and is **not adopted**: it is left to the lead or the user.

**A3 (well-conditioned problems unchanged): met.** Coefficients are byte-identical in all
27,918 fits (sha256 per fit, before vs after). The m5c presets (csr3_raw, csr3_raw_feature,
csr3_projected, csr3_pin_raw, csr3_pin_projected; lorenz 29/37/41; noise 0 and 0.01) give
90 of 90 arrays byte-identical, coefficients, states and messages
(`probes/m5c_presets_bitwise.py`). The M6.5c default-fit probe gives 33 of 33
(`probes/default_fits_bitwise.py`). The existing ConstrainedSR3 tests pass unchanged apart from
the A5 changes.

**A4 (one decision per design case): met after, not before.** After: no design case has mixed
decisions across its 102–108 settings. Before: 27 N1 design cases had mixed decisions (the
M6.5c clauses read ‖Ξ‖ and ‖y − ΘΞ‖ of the returned coefficients, which depend on ν, lam and
normalize_columns). The M7-R5 decision depends on (Θ, Y, C, d) in column-normalized units only.

**A5 (tests): met.** `tests/sindy/test_m6_5c_correctness.py`: the clause-boundary test was
rewritten for the new clauses (`_blown_up(forced, rho, scale, misfit, m_r, y_norm, slack)`), two
message assertions changed (the coefficient clause replaces the v1 magnitude and misfit clauses),
and three tests were added (the reviewer's probe, the fit clause with an inflated scale, column
scales 1e-6..1e6 with and without `normalize_columns`). `./h ci` result: see the commit.

**Raised fits (734, identical before and after).** `FloatingPointError: constraint Schur
complement below its certified bound`, raised in `_EqualityKKT` before the check runs: N1 432
(near-collinear Θ with ν = 1e6), N3 287 (columns 1e-6..1e6 without normalization), v1 15 (as
reported in `constraint_check.md`). Loud, not silent; unchanged by this work.

**Below the gate (396, all v1).** Unflagged before and after (§2.4, user decision pending).

**Cost.** The check adds one SVD of the m × P·D constraint matrix to every projected
ConstrainedSR3 fit. Only when cond > 1/√eps does it add an SVD of Θ (normalize_columns=False)
and two small least-squares solves.
