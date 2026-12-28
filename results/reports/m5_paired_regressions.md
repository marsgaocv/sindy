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
