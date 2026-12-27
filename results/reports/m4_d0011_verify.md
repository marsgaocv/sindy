# m4-d0011: verification of the D-0011 Gram/Cholesky fast path (D-0013 conditions)

- Criterion: `research/m4/D0011_CRITERION.md`. It was fixed before the first run. Two clarifications were added later; neither changed a threshold.
- Script: `research/m4/d0011_verify.py`.
- Data:
  - `results/reports/m4_d0011_verify.json` (run 2, the result of record);
  - `m4_d0011_verify_run1.json` (run 1, kept).
- Proposal evidence: `research/m4/d0011_proposed_gate.py` and `results/reports/m4_d0011_proposed_gate.json`.

**Code under test:** `sindy.optimizers._solve_block` at commit 02ed4f4, with `RANK_CERT=1e-8` and `GRAM_COND_MAX=1e6`. `_solve_block`, `_gram` and `lstsq_svd` are byte-identical in the main checkout at the time of the run. `src/` was not modified.

**Environment:** sindy-dev, numpy 2.x, BLAS pinned to 1 thread. Run 2 had 2594 block cases and 254 end-to-end STLSQ fits, and took 407 s on 48 workers.

**References are exact.** Exact here means exact rational arithmetic on the stored float64 data, with no mpmath (the env has none):
- G\* and Θᵀy come from TwoProduct plus iterated `fsum`. This was checked against brute-force `Fraction` sums.
- The exact rank comes from fraction-free elimination.
- The eigenvalues are bracketed to a relative width of 1e-14 by Sylvester inertia, using Bareiss leading minors in integers.
- x\* is solved in rationals.

## Verdict: criterion **NOT MET**, procedurally and only at knife edges

| criterion | result |
|---|---|
| A1: no exactly rank-deficient block takes Cholesky | **pass**: 0 of 630 exactly rank-deficient blocks; the pre-M3-M-1 gate would take 70 |
| A2: Cholesky only when κ\*(Θ_S) ≤ 1.01e4 | **pass**: 1938 blocks have κ\* > 1.01e4 and none take Cholesky; the largest κ\* on the Cholesky path is 10000.00001 |
| B1: e_C ≤ max(10·e_S, 10(k+√N)·eps·κ\*_R) | **pass**: largest e_C/bound is 0.0145 |
| B2: e_C ≤ 1e-8 | **pass**: largest e_C is 5.1e-9 (N = 1e7, κ_R = 9.96e5); the margin is only about 2× |
| C1–C4: diagnostics agree with the unregularized Θ_S | **pass**: 0 violations, 0 excused. Largest cond error is 4.9e-8 on the Cholesky path and 2.8e-9 on the SVD path |
| D1: no Cholesky block fails the gate in exact arithmetic | **FAIL: 10 blocks**, all knife-edge (see below) |
| D2: no Cholesky block inside the uncertainty band U | **FAIL: 53 blocks** |
| E: STLSQ supports are identical to the SVD-only reference | **pass**: 254/254 identical. Largest coefficient difference is 1.4e-11. 349 distinct Cholesky blocks were checked exactly, with 0 violations. `rank_deficient` is consistent in every fit |
| positive control | 120/120 well-conditioned blocks take Cholesky, so the gate is not vacuous |

**Reading.** The fast path is numerically sound on everything tested:
- No rank-deficient or ill-conditioned block took Cholesky.
- The accuracy bounds held.
- The diagnostics are correct and come from the unregularized design.
- Fit results are identical to the SVD-only reference.

It fails the lead's condition (4), "SVD whenever the Gram decision is uncertain". The gate compares point estimates of the eigenvalues with no error margin. Blocks that sit exactly at a threshold can therefore be admitted when the exact data is a hair on the wrong side:
- **D1 severity:** the worst excess is 2.0e-9 relative in λmin/λmax against `RANK_CERT`, and 3.0e-14 relative in cond(G+αI) against `GRAM_COND_MAX`.
- **D1 impact:** those blocks still meet B (worst e_C = 2.6e-10).

### Per-family results (run 2)

| family | blocks | Cholesky | SVD | violations | Cholesky in U / SVD in U | max e_C | max e_C/B1 bound |
|---|---|---|---|---|---|---|---|
| F1 p01(b) ×2 α | 1000 | 0 | 1000 | – | 0 / 0 | – | – |
| F2 exact dependence | 360 | 0 | 360 | – | 0 / 0 | – | – |
| F3 near-dependence + knife edges | 270 | 109 | 161 | D2 32, D1 4 | 32 / 30 | 2.6e-10 | 0.0145 |
| F4 Poly+Identity duplicates | 264 | 48 | 216 | – | 0 / 0 | 5.6e-15 | 9e-4 |
| F5 column scaling 1e-8..1e8 | 90 | 25 | 65 | – | 0 / 0 | 3.1e-14 | 1e-4 |
| F6 narrow-range Vandermonde | 100 | 36 | 64 | – | 0 / 0 | 1.0e-11 | 3e-3 |
| F7 large N (1e5, 1e6) | 30 | 12 | 18 | D2 1 | 1 / 2 | 4.1e-9 | 9e-3 |
| F8 tiny α 1e-12..1e-6 | 60 | 24 | 36 | – | 0 / 0 | 1.2e-10 | 2e-3 |
| F9 constant + nearly constant | 80 | 20 | 60 | – | 0 / 0 | 1.1e-10 | 4e-3 |
| F10 N ≈ k, N < k | 216 | 99 | 117 | D2 18, D1 6 | 18 / 9 | 6.0e-11 | 1e-2 |
| F11 positive control | 120 | 120 | 0 | – | 0 / 0 | 3.5e-15 | 1.4e-2 |
| F12 N = 1e7 | 4 | 4 | 0 | D2 2 | 2 / 0 | 5.1e-9 | 3e-3 |

### p01(b) exact reproduction (500 blocks, seeds 0..499, N=100, α=0.05)
- Current gate: Cholesky **0/500**. The pre-fix gate (`lam[0] > 0` only), evaluated on the same eigenvalues, gives **235/500**, the number reported in review M3-M-1.
- **New fact:** in stored float64 these blocks are **not** exactly rank-deficient. All 500 have exact rank 5, because the 5th column `x[:, :2] @ w` is rounded.
  - Their exact κ(Θ_S) is ≥ 2.5e16, and their exact ε-rank at τ = eps·N is 4.
  - The SVD path reports rank 4 for all 500, which is correct by C2.
  - Truly exact dependence is covered by F2 (integer data, duplicates, power-of-two multiples) and by the F4 duplicates.

### Violations, with minimal reproducers
Each of the two reproducers below returns `gram-cholesky` on the current code.

D1, rank test. The exact κ(Θ_S) is 10000.00001 (it should be ≤ 1e4). The computed rank margin is +7.3e-9 and E/λmax is 7.4e-14.
```python
import numpy as np, sys; sys.path.insert(0, "src"); from sindy import optimizers as O
rng = np.random.default_rng(100)
u, _ = np.linalg.qr(rng.standard_normal((300, 6))); v, _ = np.linalg.qr(rng.standard_normal((6, 6)))
A = (u * np.r_[np.logspace(0, -3, 5), 1e-4 / (1 + 1e-9)]) @ v.T; y = A @ np.ones((6, 1))
O._solve_block(A, y, O._gram(A, y), np.ones(6, bool), [0], 0.05)   # rank 6, 'gram-cholesky'
```
D1, cond test (α = 0, N = k = 3). The exact cond(G) is 1e6·(1 + 1e-14).
```python
rng = np.random.default_rng(0)
u, _ = np.linalg.qr(rng.standard_normal((3, 3))); v, _ = np.linalg.qr(rng.standard_normal((3, 3)))
B = (u * np.logspace(0, -3, 3)) @ v.T; y = B @ np.ones((3, 1))
O._solve_block(B, y, O._gram(B, y), np.ones(3, bool), [0], 0.0)    # 'gram-cholesky'
```
The other 51 D2 cases are the same mechanism: the margin is smaller than the eigenvalue uncertainty E.
- They are mostly F3 and F10 knife edges at δ ≤ 1e-3.
- At N = 1e6–1e7, E/λmax reaches 2.8e-9, so the band in U widens. This produces the F7 and F12 cases at κ_Θ = 9091–9980 with α = 0.05, and at cond(G) = 0.9996e6.

### Finding on the criterion itself: the 4k·eps eigensolver term is too small
The criterion assumed |λ̂ − λ\*| ≤ E = γ_N·tr(G_S) + 4k·eps·λ̂max. Measured exactly, this is violated on 50 blocks, all F10 blocks with k = 3 and N = 2–3:
- The largest ratio |λ̂ − λ\*|/E is 1.22. On blocks that took the Cholesky path it is 1.13.
- The largest absolute error is 17.8·eps·λ̂max.

E was meant as a valid bound, so U as defined is slightly too narrow at k ≤ 5. The D2 count is a lower bound for this reason. The proposal below uses 8(k+2)·eps·λ̂max. Over all 2594 blocks its largest ratio is 0.41.

### Accuracy observations (informative)
- e_C/e_S reaches 4e5, at N = 1e6 and κ_R ≈ 1e6, where e_S ≈ 1e-14 and e_C ≈ 4e-9. This is the expected normal-equation penalty at the accuracy edge.
- e_C/(eps·κ\*_R) is ≤ 88 everywhere: at most 14 for N ≤ 1e4, and 88 at N = 1e6–1e7.
- **Hypothesis, not confirmed:** B2 (1e-8) would be violated beyond N = 1e7 at κ_R ≈ 1e6. The measurement at 1e7 does not support it: e_C = 5.1e-9 at 1e7 against 4.1e-9 at 1e6, which is far below √N growth.
- **SVD path, outside the criterion:** for [1, x, x²] with x ∈ [1000, 1001] and α = 0, the exact κ_Θ is 1.3e13, above 1/τ. The SVD path truncates to ε-rank 2 and returns the minimum-norm solution, whose relative error against the exact full-rank least-squares solution is 1.0. This is the documented rcond behaviour, not a fast-path issue.

## Proposed gate change (not applied; `research/m4/d0011_proposed_gate.py`)
This is the smallest change. The two comparisons are decided on the intervals λ̂ ± E:
```python
e  = N*eps/(1 - N*eps) * trace(g) + 8*(k + 2)*eps*lam[-1]
lo, hi = lam[0] - e, lam[-1] + e
cholesky iff lo > 0 and lo >= RANK_CERT*hi and hi + alpha <= GRAM_COND_MAX*(lo + alpha)
```
- The reported rank and cond are unchanged and still come from the unregularized G_S or Θ_S.
- E is justified by ‖ΔG‖₂ ≤ ‖ΔG‖_F ≤ γ_N·tr(G_S) for any summation order, plus the eigvalsh backward error and Weyl's inequality.

Results with the same families, criterion and end-to-end set:
- **0 violations of any criterion.** This includes D2 evaluated with the larger E. The largest |λ̂−λ\*|/E_new is 0.41.
- Adversarial blocks still on Cholesky: **444 of 497** that the current gate admits. The 53 lost are exactly the 53 D2 blocks of run 2, which include all 10 D1 blocks; this was checked set-wise. No block moves from SVD to Cholesky.
- End-to-end: 254/254 supports identical, with the same 385 Cholesky blocks.
- **Benchmark grids:** a003 (N 1e3–1e5, P 10/35/84) plus p13 (Lorenz, N 2e3/2e4, degrees 2–4).
  - Cholesky share of block solves: 91.1% under the current gate, 91.1% under the proposal. No block on these grids changes path.
  - STLSQ fit time, proposal/current (median of 7, single thread): median 1.016, range 0.97–1.07. This is within run-to-run noise.
  - Supports and coefficients are bit-identical to the current gate.
  - For scale, SVD-only is up to 63× slower (N = 1e5, P = 84: 3844 ms against 61 ms).
- **Cost of the proposal at very large N:** because γ_N is the worst case, E/λmax ≈ 2.8e-9·(tr/λmax) at N = 1e7.
  - Blocks with κ_Θ ≳ 8e3 then go to the SVD; two of the four F12 blocks did.
  - With BLAS-realistic error (√N·eps) instead of N·eps the band would be about 3000× narrower. That would be a probabilistic, not rigorous, bound, so I did not propose it.

If adopted, the proposal needs:
- the gate change in `_solve_block`;
- an update to the comment block above it;
- C5 v0.4 text: "admitted only when the certificate holds with the a-priori eigenvalue error margin E";
- regression tests from the two reproducers above (expect `svd`).

## Attempts log (including failed or abandoned ones)
1. **mpmath reference.** Abandoned before writing code: sindy-dev has no mpmath. I did not borrow it from sindy-ref, so the script runs in one env as required. I replaced it with exact rationals, which is stronger.
2. **Exact Gram by Python-int matmul.** Rejected because it would take about 10–20 s per case at N = 1e6. I replaced it with vectorized TwoProduct plus iterated `math.fsum`. This is exact, and was verified against brute-force `Fraction` sums on a 50×4 block whose column scales span 1e-8..1e8.
3. **Eigenvalue bisection to relative width 1e-9.** This is too coarse to measure |λ̂−λ\*| at the eps level (the first smoke test showed a spurious 5e-10 "error"). I tightened it to 1e-14 before the first full run. The criterion text was updated to match; this is a method detail, not a threshold.
4. **Run 1 (full).** Same verdict as run 2, with D1 10 and D2 51. I kept it as `m4_d0011_verify_run1.json`.
   - It lacked a count of exactly-checked end-to-end blocks.
   - It suggested B2 might fail at larger N. **F12 (N = 1e7) was added** for that, flagged in the criterion as added after run 1. No threshold changed.
5. **Run 2 (result of record).** D2 rose to 53 because of the two F12 cases. Everything else is unchanged.
6. **Accidental knife edges.** `design()` with cond = 1e3 gives cond(G) = 1e6 to the last bit. The F3 sweep at exactly 1e3 and the F10 cond = 1e3 cases therefore landed on the accuracy threshold unintentionally. They are kept as valid adversarial cases; they make up 6 of the 10 D1 cases.
7. **Proposal with the criterion's 4k·eps term.** Considered and rejected: run 1 had shown that radius is exceeded by up to 1.22× (above). The proposal uses 8(k+2)·eps instead.

## Limitations
- BLAS ran single-threaded. Multi-threaded Gram formation changes rounding but not the bound E.
- The eigvalsh constant 8(k+2) is empirical. LAPACK states only "p(n)·eps".
- N = 1e7 has only 4 cases.
- In the end-to-end checks, exact checks cover only Cholesky blocks with N·k² ≤ 3e6: 349 distinct blocks. The large-N Lorenz blocks with P = 35 were checked only for path and the band U.
- Timings are single-thread medians of 7 runs.

## Lead's follow-up (after this report): adopted gate, refinement and runs 3–4
- The proposed margin-aware gate was adopted in `src/sindy/optimizers.py` (`_gram_radius`,
  `_solve_block`) as D-0016 (CONTRACTS v0.4, C5). Regression tests: the two reproducers above
  (`tests/sindy/test_m4_fixes.py`) now return `svd`.
- Independently, the replay reconciliation found CI-5 (Gram path ~1e-12 off on the upstream
  logistic-map test). One step of corrected semi-normal-equation refinement was added on the
  Cholesky path.
- `d0011_verify.py` re-run unchanged on the production code (threshold-free, same families):
  - run 3 (gate only, commit e168f8d + working-tree gate): 0 violations, 444 Cholesky blocks,
    worst Cholesky error 5.1e-9, end-to-end max coef diff vs SVD-only 1.4e-11;
  - **run 4 (gate + refinement, commit 05d2566) — result of record**: 0 violations, 444 Cholesky
    blocks, worst Cholesky error 1.0e-14 (B1 ratio ≤ 0.32), 254/254 supports identical, max coef
    diff vs SVD-only 2.8e-14.
- `m4_d0011_verify.json` = run 4; earlier runs kept as `_run1`, `_run2`, `_run3`.
- Refinement cost (single thread, Lorenz, median of 7): N=2e3 P=10 2.75 → 3.23 ms; N=2e4
  P=20 41.9 → 45.4 ms; N=1e5 P=35 618 → 605 ms (noise).

## Scope note (independent review m-4)
All accuracy families use targets with small residuals (noise 1e-3 of the signal). The reviewer's
probe with residuals up to 10× the signal (258 Cholesky-path blocks, κ_Θ ≤ 1e4) found refined
Cholesky error up to 96× the SVD error (worst 1.7e-11, κ_Θ = 3245), the expected semi-normal
κ²‖r‖ term. This is inside criterion B1, so not a violation, but "worst Cholesky error 1.0e-14"
and "≈ SVD accuracy" hold for small-residual targets only. A large-residual family is a
recorded follow-up for the verifier.
