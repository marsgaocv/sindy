# M5 paired regressions (frozen M3/M4 protocols re-run on work/m5)

Code: work/m5 at 4c2c6675 (after the Q-08b, M5a and M5b merges and the carry-over fixes); comparator
`./h diff` (rtol 1e-6, atol 1e-9).

| protocol | base run | M5 run | classes |
|---|---|---|---|
| m4-differential-v1 | M4 candidate R20261227-123839-…-c431 | R20261227-174756-…-0923 | **104 agree** |
| m4-differential-v1 | PySINDy reference R20261227-124129-…-f27f | R20261227-174756-…-0923 | 85 agree, 19 output (forecast) mismatch, 0 support/coef (identical to M4) |
| m3-differential-v1 | M3 final candidate R20261227-033152-…-57de | R20261227-175046-…-a86e | 216 agree, 36 output mismatch, **0 support or coefficient mismatch** |
| m3-differential-v1 | PySINDy reference R20261227-023628-…-70d4 | R20261227-175046-…-a86e | 210 agree, 42 forecast-only (M3: 207 / 45), 0 support/coef |
| m5b-pde-v1 | M5b candidate R20261227-171555-…-1ea2 | R20261227-174046-…-533a | **150 agree** (inputs and outputs bitwise identical) |

M3 → M5 output mismatches (36): Lorenz 20 (max coef diff 8.5e-11), Rössler 13 (2.5e-13), cubic oscillator
3 (9.5e-15); supports identical; forecasts differ through chaotic or near-threshold amplification. They
are the documented consequence of D-0016 (M4: Cholesky refinement and margin gate; "bitwise identity
with the M3 STLSQ no longer holds, ≤ ~1e-12 relative"), not an M5 change: the M4 protocol is bitwise
stable from M4 to M5, and agreement with PySINDy improved slightly (45 → 42 forecast-only).

## Addendum: re-run at the M5 review-fix commit 15aac422 (review M5-R6)

The table above was produced at 4c2c6675, before the M5c optimizer changes (5b30f068) and the
review fixes. Re-run on the clean commit 15aac422 (`./h diff`, rtol 1e-6, atol 1e-9):

| protocol | base | new run | result |
|---|---|---|---|
| m4-differential-v1 | M4 candidate R20261227-123839-…-c431 | R20261227-194847-…-f322 | **104 agree** |
| m4-differential-v1 | M5 run R20261227-174756-…-0923 | R20261227-194847-…-f322 | 104 agree |
| m3-differential-v1 | M3 final candidate R20261227-033152-…-57de | R20261227-194847-…-d056 | 216 agree, 36 output mismatch (the same D-0016 forecast-only cases as above), 0 support/coef |
| m3-differential-v1 | M5 run R20261227-175046-…-a86e | R20261227-194847-…-d056 | **252 agree** |
| m5b-pde-v1 | M5b candidate R20261227-171555-…-1ea2 | R20261227-193915-…-799c | 75 strong agree; 75 weak `coef_mismatch` (M5-R1 quadrature change, F-0015), 0 support mismatch |

So the M5c and review changes leave every M3/M4 path unchanged. The weak-form coefficients move by
the quadrature correction only: at most 2.7e-3 absolute, with derivative predictions a median of 2.3e-5 and at most 6.0e-3
relative in norm. The `./h diff` column `deriv` reports a pointwise max relative difference,
which reaches about 2 at zero crossings and is not a size measure here (for example, clean shared Burgers: weak median coefficient error 2.3e-5 → 4.3e-8; median difference from
PySINDy 0.00125 → 0.00127; `results/reports/m5b_pde_after_review.md`). The quadrature-only errors in
`m5b_verification.json` drop from 1e-4–3e-4 to 1e-8–1e-10, except the semi-weak `u u_xx`
column, which is limited by its pointwise finite difference (9.1e-3, unchanged). The
abandoned re-run R20261227-193019-…-2771 is not evidence (F-0016).
