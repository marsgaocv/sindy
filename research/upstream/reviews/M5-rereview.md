# Independent re-review: milestone M5 (review fixes)

Reviewer: independent agent (Claude). Date: 2026-12-27.
Reviewed commit: `bb4190cd1351e4201a913b09a5811592967ba1b9` (HEAD, work/m5), diff `ab42bcd9..bb4190cd`.
I read: M5.md (original review), M5-response.md, D-0024, F-0015, F-0016,
results/reports/m5_review_errata.md, the addendum in m5_paired_regressions.md, AGENTS.md and
M5_DISPATCH.md §2–§5.
Probes are in `/tmp/claude-1038/s/872701439633/scratchpad/rereview_m5/` (q1–q8, c1–c3, t1,
dshift, q08b, diff/, neg/). `old/` and `head/` there are `git archive` copies of ab42bcd9 and bb4190cd.
I changed no repository file except this one.

## Verdict: **NOT VERIFIED**

The original findings are fixed or honestly dispositioned, with the caveats below. The default-window
quadrature fix (M5-R1) is correct for the default `p = 4` and for every column type.

The fix also adds a new major defect. Its exact moments are computed in the monomial power
basis, which loses all precision for larger `p`:
- From p ≈ 16 the weak rows amplify noise.
- At p = 20–24 the weak rows are O(1) wrong.
- `p` is a free, legal parameter, and WSINDy practice often uses p ≥ 10.

A second new issue: the weak fit is 6–17× slower, and no record mentions it.
Both have simple fixes (N-1, N-2). The remaining new items are minor or nits.

## What I re-ran

| check | result |
|---|---|
| `pytest -q -p no:cacheprovider` (whole suite) at HEAD | 715 passed, 1 skipped (sklearn absent) |
| `tests/sindy/test_m5_review_fixes.py` against a `git archive` of ab42bcd9, run with its own pytest.ini so `pythonpath = src` resolves to the old tree (checked: `sindy.__file__` is in the archive) | **18 failed, 2 passed**. The 2 passes are the intended controls (`test_r3_well_posed_constraints_unchanged` and `test_r1_short_window_quadrature_is_accurate[21-0]`). The failures have the intended causes: DID NOT RAISE/WARN, spurious `u` / `x0: 0.6374`, residual 0.056, ∑w = −0.082 |
| mutations of the fix: drop the correction / K = 1 / wrong moment sign / disable the cond warning | caught by the new tests (12 / 6 / 22 / 1 failures) |
| `negative_controls_m5.py` at HEAD, output in scratch | 29/29 oracles pass, 28/28 defects detected; M4 14/14 and 15/15 |
| `examples/pde_burgers.py` at HEAD | PDE EXAMPLE OK |
| `./h diff` (rtol 1e-6, atol 1e-9, `--out` scratch) for all 5 pairs in the addendum | c431→f322 104 agree; 0923→f322 104 agree; 57de→d056 216 agree / 36 output_mismatch; a86e→d056 252 agree; 1ea2→799c 75 agree / 75 coef_mismatch, 0 support diffs. **All as claimed** |
| weak shift numbers (dshift.py, from output.npz) | max \|Δcoef\| 2.713e-3; deriv_pred relative-norm shift median 2.34e-5, max 6.02e-3. **Match D-0024** |
| run provenance | 799c, f322 and d056: `code.commit` = 15aac422, `dirty` False, created 19:39:15 and 19:48:47, after the commit (19:39:02). The next commit is at 20:04:11. Replay 200415: commit d2d5f73d, dirty False |
| replay 200415 vs 190323 | 671 = 671 nodeids; 0 differences in replay_outcome, candidate_raw_outcome or reference_outcome; 323/14/295/0/17/22; 6 `via_compat_label` flags |
| Q-08b per cell (q08b_analysis.load/headline_values on bbad) | lorenz/10 47.9/43.8/1.0; lorenz/1 40.6/29.2/32.3; lorenz/0.1 43.8/38.5/42.7; hopf/0.1 37.5/41.7/22.9. R2−R1 −1.19, R2−A0 −2.28; without lorenz/10 +1.02 and −0.27; R2 at the λ floor in 46/96. **All match errata E-1** |
| reconciliation status_final_m5 | the 81 records match replay 200415 (0 mismatches) |
| patch base (n-6) | `git apply --check` succeeds on an archive of 66f034eb |
| reviewer probe p4 (old vs HEAD) | irregular t, 41-point windows: 0.164 → 4.0e-10; mild non-uniform t, default windows: 1.38 → 6.1e-8 |

## Per original finding

| id | disposition | evidence / reservation |
|---|---|---|
| M5-R1 | **accepted** (for the reported defect) | **Column types (q8.py):** manufactured travelling field, default windows (9, 9), analytic Gauss–Legendre reference. Relative error per column type, old → new: weak u_xx 0.17 → 7e-7; u_x 4.4e-3 → 1.9e-6; conservative u u_x 4.1e-3 → 1.3e-5; semi-weak u u_xx 4.8e-3 → 4.9e-5 (FD-limited); target 4.5e-3 → 5e-10. Integration by parts holds for the target and all column types. **Accuracy against trapezoid (q2.py):** better or equal on uniform grids for p = 2–8 on short and resolved windows. **Moments:** ∑w = 0 to 1e-16. **Weight norms:** within 1 % of trapezoid on uniform grids for p ≤ 12. **Defaults:** 2-D heat recovered, compat 1-D heat gives `0.300 x0_11`. **Reservations:** new defects N-1 and N-2. Two further observations: for p = 1 the corrected rule is uniformly about 5× less accurate than trapezoid on long windows (same order, larger constant), and on windows spanning several field wavelengths it is 2–6× worse (q2.py). This agrees with F-0015's "within a small factor", but the docstring's "the correction vanishes as the trapezoid rule converges" does not hold in floating point (N-1) |
| M5-R2 | **accepted** | All numbers reproduced. The "grid edge" sentence is withdrawn, and the leave-one-cell-out and test-power notes are added. Small gap: the review asked for the effective-penalty floor **per cell**, but E-1 gives it only for lorenz/10. hopf/0.1 (R2 22.9 % against R1 41.7 %) is tabulated without comment |
| M5-R3 | **accepted** for the reproducer | The warning and the `failed` state fire on the review case and not on the well-posed test case. The new checks are not scale-invariant, though: there are false positives on well-posed problems (N-3) |
| M5-R4 | **accepted** | Median: residual 1.56e-3 plus a warning. Mean: 2.2e-16 and no warning. `constraint_residual` is now populated, and variants.md is updated. Nit N-7 |
| M5-R5 | **accepted** | ValueError below 2p+1 points, including a default on a short axis. Compat widens H_xt with a warning, using `p` after it is raised to the derivative order. The example and the m5b protocol windows are unaffected. This rejects an 8-point axis with p = 4 that used to run, but that configuration was meaningless before, and it is documented |
| M5-R6 | **accepted** | Re-runs exist, have clean provenance, and their diffs reproduce exactly (table above) |
| M5-R7 | **accepted** | `provenance()` records commit and dirty. The final replay is clean at d2d5f73d with 0 per-test differences. The dirty check covers only src/ and sindy-bench/, which is adequate for the replay |
| M5-R8 | **accepted** | 81/81 `status_final_m5` values match. The diagnostic text is corrected |
| M5-R9 | **accepted** (flagged) | 6 `via_compat_label` rows, each in its own REPLAY.md section. Reservation: by the lead's own account, 4 of them (`test_fit[STLSQ\|SR3\|ConstrainedSR3\|DummyLinearModel]`) are a compat gap and not a scope decision. Classifying them as "intentional exclusion" therefore understates the failure count (14 → 18). This is disclosed in the response, so it is acceptable, but the M5 status note should state the 18-failure reading |
| M5-R10 | **accepted** | E-2 and the D-0024 deviation are recorded. The patch applies on 66f034eb |
| M5-R11 | **accepted** | E-3 gives the range 0.69–1.65× and the replication statement. D-0024 amends D-0022 |
| M5-R12 | **accepted** | E-4 is accurate and does not overclaim ("cannot be proven from the records") |
| S-1 | **not dispositioned** | The response does not mention it. It is a suspicion only, but the response should record a line for it |
| S-2 | **not dispositioned** | Same as S-1 (thin upstream evidence; LIB-17 has no functional pass) |
| S-3 | **not dispositioned** | Same as S-1 (two OPT-18 bad-parameter tests count as unchanged passes) |
| S-4 | **accepted** (resolved by R1) | Reproduced: 0.16 → 4e-10. The docs caveat on irregular grids is too optimistic (N-6) |
| n-1 | accepted (kept, reasoned) | |
| n-2 | accepted (deferred to M6 in NEXT.md) | |
| n-3 | accepted | `window_extent` is per window. Its only consumer (the sindy_candidate adapter) copies it through |
| n-4 | accepted | Dates corrected in place with a note |
| n-5 | accepted | |
| n-6 | accepted | Verified with `git apply --check` |
| n-7 | accepted | |
| n-8 | accepted (unchanged, same as M4) | |
| n-9 | accepted | |

## New findings

### Confirmed defects

**N-1 (major) — the moment correction is numerically unstable for larger p.** src/sindy/weak.py:82
(also :76–85).
- **Mechanism.** The exact moments ∫ P_k ∂^m ψ (k ≤ K = 2p+1) are formed by converting P_k to a
  power series (`leg2poly`), multiplying by (1−s²)^p and integrating.
- **Size of the error** (q3.py, against Gauss–Legendre), relative to ∫|∂^m ψ|:

  | p | moment error |
  |---|---|
  | 8 | 1e-9 |
  | 12 | 1e-5 |
  | 16 | 0.2 |
  | 24 | 4e8 |

- **The least-norm correction turns this error into weights** (q4.py, ‖w‖ / ‖w_trapezoid‖ on
  uniform grids with n = 101):

  | p | ratio |
  |---|---|
  | 16 | 1.8–2.8 |
  | 20 | about 1e4 |
  | 24 | about 1e9 |

- **End to end** (q5.py): exact 1-D heat, 201 × 201 points, windows (101, 101), relative
  exact-equation residual:

  | p | old clean | new clean | old, 0.1 % noise | new, 0.1 % noise |
  |---|---|---|---|---|
  | 16 | | | 7.4e-4 | 2.2e-3 |
  | 20 | | | 9.6e-4 | **1.79** |
  | 24 | 1.2e-8 | **2.0** | 1.0e-3 | **1.72** |

  There is no warning. The old trapezoid rule was fine at these p.
- **Reproducer:**
  `python q4.py <src>` prints the weight-norm ratios; `python q5.py <src>` prints the residuals.
- **Fix:** compute the moments in the Legendre basis by Gauss–Legendre quadrature with
  ≥ (2p + K)/2 + 1 nodes: `mom = Vg @ (wg * bump(xg, p, m))`. I checked this in scratch (q6.py,
  monkeypatched). It restores p = 24 to 1.4e-8 clean and 1.0e-3 noisy, and p = 16 noisy to 7.4e-4
  (equal to old).
  - Add a regression test over p ∈ {8, 16, 24}: weight norm within a few percent of trapezoid,
    and residual on an exact solution.
  - Optionally cap K or fall back to trapezoid when the correction norm exceeds that of w.
- **Records.** docs/pde.md:140 ("on uniform grids the weights' norm stays within a few percent")
  and the axis_vector docstring are false for p ≥ 16.

**N-2 (minor, performance; undisclosed) — the weak fit is 6–17× slower.**
- **Mechanism.** `axis_vector` builds K+1 Legendre polynomials, their products and integrals and
  a small lstsq in Python, about 2 ms per call. `weak_rows` calls it per window, per axis and per
  derivative order. `vec_cache` keys on the window index, so identical uniform windows share
  nothing.
- **Measurements:**
  - t1.py: 1-D Burgers-like case with 200 windows of (31, 51): `weak_rows` takes 0.15 s at
    ab42bcd9 and 2.57 s at HEAD.
  - m5b_pde_after_review.md against m5b_pde.md, weak fit time in s:

    | case | before | after | PySINDy |
    |---|---|---|---|
    | burgers_nu | 0.77 | 10.4 | 1.64 |
    | burgers_pde | 0.55 | 3.3 | |
    | λ–ω | 0.54 | 3.9 | |

  - The weak form was faster than PySINDy and is now 3–10× slower.
- **Records.** Neither M5-response.md, D-0024, F-0015 nor the paired addendum mentions runtime. The
  original m5b_pde.md runtime statement (hypothesis/runtime block) is now stale, and the
  after-review report has no hypothesis or runtime section.
- **Fix:** cache the moments by (p, m, K), and cache the weights by the normalized node vector
  (all windows on a uniform axis share one vector). Record the runtime change in D-0024.

**N-3 (minor) — the ConstrainedSR3 "failed" state and the cond warning are not scale-invariant.**
- **Where:** optimizers.py:595 (tolerance 1e-8·(1+max|d|)), optimizers.py:642 (cond of the raw
  rows) and ensemble.py:243.
- **Reproducer** (c1.py): well-posed systems with correct coefficients.

  | case | state / warning | residual (tolerance) |
  |---|---|---|
  | two orthogonal rows, ξ00+ξ10 = 0 scaled by 1e8 and ξ11 = 2 | "nearly dependent" warning and `state="failed"` | 4.5e-8 (3e-8) |
  | homogeneous constraint, \|Ξ\| ≈ 2e8 | `failed` | 1.5e-8 (1e-8) |
  | homogeneous constraint, C·1e10, d = 0 | `failed` | 2.7e-6 |

  The residual is rounding-level, about eps·‖C_i‖·‖ξ‖. SINDy.fit then emits a
  ConvergenceWarning whose message says that C "is nearly rank-deficient or inconsistent", which
  is false here.
- **Fix:**
  - Equilibrate the rows of [C | d] to unit norm before the SVD and the cond test.
  - Use a residual tolerance per row, e.g. 1e-8·(|d_i| + ‖C_i‖₁·max|ξ|).
  - Add a test with a scaled well-posed system.

**N-4 (minor, records) — a mislabelled metric in D-0024 and the paired addendum.**
- **The mislabel.** "The clean Burgers median coefficient error goes 0.00125 → 0.00127" quotes the
  PySINDy-parity column ("median max abs coef diff" against the reference, m5b_pde*.md lines 107
  and 119). That column is not a coefficient error.
- **The real change.** The candidate's clean coefficient relative error improved by about three
  orders of magnitude:
  - burgers_pde: 2.3e-5 → 4.3e-8;
  - burgers_nu/independent: 2.3e-5 → 2.8e-8;
  - λ–ω: 1.6e-4 → 1.3e-6.
- **Stale statements.**
  - m5b_pde.md H4 attributes the candidate's lower weak error to "trapezoid quadrature". The
    errata do not cover this.
  - The note in negative_controls_m5.py ("the package integrates with the composite trapezoid
    rule … 2.7e-3 on the u_xx column") is also stale.

  The preregistered H1–H4 verdicts still hold on 799c (recovery columns unchanged; parity
  ≤ 1.96e-3 ≤ 0.05), but no record re-states them.
- **Fix:** correct the D-0024 wording, and add an erratum line for the H4 explanation and the
  runtime.

**N-5 (minor, evidence) — no clean test-suite or negative-control record at the final code.**
- **Test suites.** The only suite run after the fixes is the quick run E0281, at 15aac422 with
  dirty=True (it includes the d2d5f73d compat test). Standard and full (E0265–E0270) predate the
  fixes.
- **Negative controls.** The post-fix run went to scratch. results/reports/m5_negative_controls.*
  are pre-fix.
- **My re-runs at HEAD pass:** 715/1 skip, and 29/29 + 28/28, M4 14/14 + 15/15. Record a clean
  suite and the controls before tagging.

### Nits

- **N-6.** docs/pde.md:141–142: "prefer windows of 21 points or more" on strongly irregular grids is
  not enough. q7.py, p = 4, uniformly random nodes, weight-norm ratio against trapezoid:

  | points | p99 | max |
  |---|---|---|
  | 21 | 8.7× | 38× |
  | 41 | | 3.6× |
  | 101 | | 1.05× |

  Jittered grids (±30 % of h) stay ≤ 1.2×. Suggest "41 or more", or report the ratio in `field_info`.
- **N-7.** ensemble.py:246: with a base `ConstrainedSR3(project_output=False)` (compat's default),
  the mean aggregate also violates the constraints (c2.py: 2.45e-3). The warning still says
  "linear constraints are preserved by aggregator='mean'". Condition the advice on
  `project_output`.
- **N-8.** The response does not disposition S-1 to S-3 (see the table above).

### Suspicions (not confirmed)

- The cond warning uses `stacklevel=5`. I did not check that it points at user code on every path
  (native, SINDy, compat, Ensemble).
- 799c, f322 and d056 were clean at start. Their timestamps do not overlap the later code commit
  (d2d5f73d, 20:04), but no record proves the tree was untouched during the runs (the harness
  checks only at start). This is consistent with F-0016's lesson and is not contradicted by anything.

## Gate impact (M5_DISPATCH.md)

- **§3 weak libraries "names, signs, units, windows":** met for the defaults and p ≤ 12. Not met for
  large p (N-1).
- **§3 "runtime":** reported in the table but not acknowledged (N-2).
- **§4 "Quick, Standard, M5 milestone suite" at the final code:** not recorded (N-5).
- **§4 "independent re-review before tagging":** this review, not verified.
- **§2 and §5:** the errata are correct, and the decisions D-0021 and D-0022 still follow.

## Required before verification

1. **N-1:** compute the Legendre moments stably, add a test for large p, and correct the docstring
   and docs/pde.md.
2. **N-2:** cache the weights and moments, then re-measure the weak runtime; or record the slowdown
   in D-0024 and the M5b report.
3. **N-3:** make the constraint checks scale-invariant, or document their scale assumptions.
4. **N-4:** fix the D-0024 wording, and add the erratum line for H4 and the runtime.
5. **N-5:** run a clean Standard/full suite and the M5 negative controls at the final commit, and
   commit their reports. After the N-1 and N-2 code changes, re-run m5b (protocol windows, p = 4: the
   weights change only at rounding level, about 1e-14) and confirm agreement with 799c.
