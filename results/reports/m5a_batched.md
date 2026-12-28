# M5a: batched certified NumPy STLSQ vs the scalar M4 loop

**Verdict under the preregistered rule (research/m5/M5A_PROTOCOL.md §7): not promoted.**
The batched path is numerically equivalent (P1 holds: 0 mismatches, every compared quantity
bitwise identical), but the gain does not meet P2. End-to-end it is 1.2–1.65× at B ≥ 128, and
≥ 1.5× only for well-conditioned batches. The scalar M4 path stays the default
(`sindy.optimizers._BATCHED = False`). The batched code and its tests are kept behind the
private switch.

| | |
|---|---|
| Change class | 1, implementation (MASTER_PLAN §6.4): formulas, D-0016 gate, refinement, SVD fallback, STLSQ iteration and diagnostics unchanged |
| Protocol | `experiments/m5a-batched-v1.yaml` (frozen, committed in a8a8d926 before any measured run), sha256 `65d754cc254364828d056776bf8c751ea39fa99a134e4cc9f81d68e7356517cd` |
| Decisional run | `R20261227-171046-m5a-batched-v1-m5a_batched-bed6`: 21/21 cases completed, code 10954361 (clean), env sindy-dev (NumPy 2.4.6, SciPy 1.17.1), 1 thread, 8 concurrent jobs |
| Supplementary (Addendum A) | `m5a-tb-v1` (sha256 `bc665152885a3995…`), run `R20261227-171548-m5a-tb-v1-m5a_batched-f280`, 1/1 completed; code 10954361 + an untracked report tool, so marked dirty. That tool is not imported by the worker. |
| Informative replication (Addendum B) | `m5a-timing-rep-v1` (sha256 `4849fd14bd3bff1a…`), run `R20261227-171713-m5a-timing-rep-v1-m5a_batched-3224`, 8/8 completed, code 2d1c43ae (clean), 2 concurrent jobs. It cannot change the decision. |
| Machine data | `results/reports/m5a_batched.json` (`sindy-bench/tools/m5a_report.py` over the three runs' verified records) |

## 1. What was built

`sindy.optimizers._solve_stacked` is a drop-in replacement for the per-member `_solve_grouped`
calls inside `_stlsq`. It is used when `_BATCHED` is on and all B ≥ 2 problems have the same
shape: `mode="independent"` via `STLSQ._fit_batch`, and `mode="shared_support"` via
`fit_group`. Each STLSQ phase (initial solve, every iteration, unbias) works like this:

* member × target blocks are grouped by (column support, set of targets sharing it), so members
  whose supports differ are simply in different groups;
* for each group: one gather of the Gram sub-blocks, one stacked `eigvalsh`, then the D-0016
  radius E = γ_N·tr(G_S) + 8(k+2)·eps·λmax and both margin inequalities **per member**,
  vectorized;
* per member: Cholesky (SciPy `dpotrf`, the routine `cho_factor` calls), `dpotrs`, the corrected
  semi-normal refinement step with the residual formed from Θ_S, and the SVD solve
  (`lstsq_svd`) for exactly the members the gate rejects. All of these run on the scalar path's
  own arrays. Reported rank and cond are those of the unregularized block, as in the loop;
* the bookkeeping (thresholding, stopping rule, statuses) is the existing `_stlsq` code, shared
  by both paths.

Not batched: ragged input (unequal row counts), B = 1, `mode="shared"`, SR3 and Lasso, and the
library and derivative computation (still one call per trajectory).

**Why only the gate is stacked (failed attempt a001, kept in
`research/attempts/m5a-a001-fully-stacked.py` with a reproducer).** The first implementation
stacked everything: Θ as a C-ordered (B, N, P) array, the stacked Gram, `numpy.linalg.cholesky`
and stacked refinement products. It was 1–2 ulp off in Cholesky-path coefficients, and further
off for exactly rank-deficient SVD members, which amplify ulp differences. That breaks the
preregistered criterion, under which identical supports are required even at ulp-level
threshold ties. There are two causes:

1. NumPy returns the boolean gather `theta[:, cols]` as F-contiguous, so BLAS receives other
   transpose flags than for a C-ordered stack, and the rounding differs.
2. `numpy.linalg.cholesky` links a different OpenBLAS than SciPy (0.3.31 vs 0.3.30) and differs
   from `cho_factor` in the last bits on 13/16 normalized Gram matrices.

The committed version stacks only the layout-independent gate, and is bitwise identical by
construction.

## 2. Equivalence (P1): 0 mismatches

The criteria were fixed in §5 of the protocol. The comparison is between the loop
(`_BATCHED = False`, one `STLSQ.fit` per trajectory, i.e. the M4 code) and the batched path. For
every member and every STLSQ phase it checks: support; raw and final coefficients; rank;
n_columns; cond; solve path (`gram-cholesky` / `svd`); state, iterations, message and
near-threshold list; the full `FitStatus`, including the shared-support group diagnostics;
`ConvergenceWarning`s; and `predict_derivative` per member. **Every compared quantity was bitwise
identical in every cell**, so the tolerance branch of §5 was never needed.

| cell | content | compared | mismatches |
|---|---|---|---|
| timing cells (complete `SINDy.fit`) | wc / ns / rd / mx × B = 1, 32, 128, 1024 | 4740 members (4 × 1185), 20102 per-iteration records | 0 |
| — wc, B = 1024 | 2809 Cholesky / 2785 SVD block records, 0 rank-deficient | | 0 |
| — ns, B = 1024 | 0 Cholesky / 3913 SVD; 449/1024 members rank-deficient | | 0 |
| — rd, B = 1024 | 0 Cholesky / 4167 SVD; 1024/1024 rank-deficient | | 0 |
| — mx, B = 1024 | 956 Cholesky / 3694 SVD; 487 rank-deficient; mixed paths within a block group | | 0 |
| `eq_adv_blocks` | full D-0011 suite (F1 500 p01(b) blocks at α = 0.05 and 0, F2–F12 up to N = 1e7), 167 stacked groups | 2594 blocks (444 Cholesky, 2150 SVD): path, solution, rank, cond | 0 (2594 bitwise) |
| `eq_adv_fits` | complete STLSQ fits on every D-0011 design (2 optimizers) + all `e2e_cases()` E1–E7 | 5442 fits | 0 |
| `eq_variants` | 4 classes × {default, normalize, normalize+physical units, unbias off, α = 0, threshold 0, max_iter 2, sample weights, shared_support, shared_support+physical}, B = 32 | 40 combinations, 1280 member fits, 4912 records | 0 |
| `eq_perm` | batched(πX) = π·batched(X) and = loop, 4 classes, B = 128 | 512 members | 0 |
| `eq_tb` (as preregistered) | 64 members, smallest coefficient ≥ 1e-3 moved towards τ | only 1/64 got within ±3 ulps (Addendum A) | 0 |
| `m5a-tb-v1` `eq_tb_largest` | largest coefficient moved to τ ± o ulps | 51/64 within ±3 ulps, 9 exactly at τ; unbias on and off | 0 |

Unit tests (`tests/sindy/test_m5a_batched.py`, 59 tests, part of `./h ci`) cover the same
comparisons at small sizes. They also cover:

* failure isolation: a non-finite member and a zero column under normalization raise the same
  exception, with the same message and member order, as the loop. This test caught an ordering
  bug in the first `_fit_batch` (fixed before measurement);
* per-member `max_iter` and rank-deficiency reporting in mixed batches;
* the absence of cross-member influence;
* the ragged/B = 1 fallback to the loop;
* NumPy/SciPy-only imports.

**Mutation checks.** Each mutation is applied to the batched path only, and each one makes the
equivalence fail:

| mutation | detected by |
|---|---|
| gate margin E removed | 32 adversarial blocks (path, cond, solution) |
| refinement disabled | 197 blocks and 7 complete-fit records |
| group-level instead of per-member SVD fallback | LinAlgError on a singular block (the loop never raises) |
| regularized cond reported | 197 blocks and 6 fit records |

The existing 485 `tests/sindy` tests also pass with `_BATCHED` forced on.

## 3. Timing (P2)

All times are end-to-end `SINDy(Polynomial(2), STLSQ(0.1, α = 0.05), FD(2)).fit(list,
mode="independent")` on T = 1000, 1 thread. The columns are:

* **pair**: median over 7 alternating paired repeats of loop/batched, with [min, max] and IQR;
* **opt**: optimizer only (`STLSQ.fit` loop vs `_fit_batch` on precomputed Θ), median pair ratio.

**Decisional run** (`…-bed6`, 8 concurrent jobs, host load ≈ 20 from other users):

| class | B | loop median (IQR) s | batched median (IQR) s | pair median [min, max] (IQR) | opt |
|---|---|---|---|---|---|
| wc | 1 | 0.0033 (0.0062) | 0.0034 (0.0062) | 0.97 [0.20, 4.74] (2.15) | 1.02 |
| wc | 32 | 0.117 (0.033) | 0.072 (0.036) | **1.60** [1.21, 1.67] (0.05) | 1.92 |
| wc | 128 | 0.998 (0.054) | 0.621 (0.025) | **1.64** [1.17, 1.75] (0.14) | 2.09 |
| wc | 1024 | 4.66 (2.16) | 4.54 (0.61) | 1.24 [0.80, 1.53] (0.39) | 2.18 |
| ns | 1 | 0.0034 (0.0001) | 0.0034 (0.0001) | 0.99 [0.99, 1.02] (0.01) | 1.01 |
| ns | 32 | 0.182 (0.012) | 0.149 (0.008) | 1.22 [1.05, 1.31] (0.11) | 1.25 |
| ns | 128 | 0.836 (0.050) | 0.713 (0.024) | 1.21 [0.88, 1.29] (0.08) | 1.37 |
| ns | 1024 | 3.18 (1.15) | 5.17 (0.72) | 0.69 [0.50, 1.22] (0.21) | 1.46 |
| rd | 1 | 0.0031 (0.0001) | 0.0032 (0.0001) | 0.99 [0.93, 1.02] (0.04) | 1.00 |
| rd | 32 | 0.198 (0.056) | 0.170 (0.044) | 1.17 [1.12, 1.23] (0.04) | 1.23 |
| rd | 128 | 0.805 (0.210) | 0.638 (0.087) | 1.25 [0.75, 1.33] (0.11) | 1.38 |
| rd | 1024 | 5.54 (2.08) | 3.32 (2.21) | 1.39 [0.93, 1.83] (0.28) | 1.35 |
| mx | 1 | 0.0035 (0.0002) | 0.0034 (0.0061) | 1.04 [0.22, 4.80] (0.46) | 1.04 |
| mx | 32 | 0.212 (0.012) | 0.167 (0.001) | 1.27 [1.19, 1.32] (0.08) | 1.35 |
| mx | 128 | 0.877 (0.015) | 0.643 (0.006) | 1.35 [0.92, 1.41] (0.04) | 1.51 |
| mx | 1024 | 3.26 (0.95) | 4.75 (2.78) | 0.81 [0.60, 2.36] (0.75) | 1.65 |

The B = 1024 end-to-end cells of this run were perturbed by outside load. For example, the `ns`
optimizer-only loop (3.97 s) took longer than the whole end-to-end loop fit (3.18 s), which is
impossible without interference. The 0.69× and 0.81× there are therefore not evidence of a
slowdown: optimizer-only is 1.46–1.65× in the same cells.

**Informative replication** (`…-3224`, 2 concurrent jobs; same cells, data and method):

| class | B | loop median s | batched median s | pair median [min, max] (IQR) | opt |
|---|---|---|---|---|---|
| wc | 128 | 0.436 | 0.272 | **1.65** [1.60, 1.72] (0.04) | 1.98 |
| wc | 1024 | 8.52 | 3.73 | **1.67** [0.94, 3.22] (0.97) | 2.02 |
| ns | 128 | 0.909 | 0.734 | 1.24 [1.21, 2.25] (0.05) | 1.34 |
| ns | 1024 | 6.09 | 5.31 | 1.39 [0.86, 2.26] (0.69) | 1.38 |
| rd | 128 | 0.271 | 0.215 | 1.26 [1.24, 1.26] (0.01) | 1.45 |
| rd | 1024 | 2.54 | 2.30 | 1.12 [0.56, 2.05] (0.50) | 1.43 |
| mx | 128 | 0.715 | 0.461 | 1.39 [1.26, 1.55] (0.15) | 1.51 |
| mx | 1024 | 2.32 | 1.69 | 1.41 [1.16, 1.77] (0.05) | 1.54 |

Absolute times on this shared host move by up to 2× between runs. The paired ratios are the
comparable quantity.

**H2 (≥ 1.5× at B ≥ 128) is only partly supported.** Well-conditioned batches gain 1.6–1.7× end
to end (2× in the optimizer). Batches dominated by nearly singular or rank-deficient members gain
1.1–1.4×, because their solves are per-member SVDs whose cost is arithmetic, not call overhead.
The S3 8–16× is not reproduced, and could not be. That kernel:

* skipped the certificate, the refinement and the SVD fallback;
* batched the library and derivatives (≈ 25–35 % of the end-to-end fit here);
* had no bitwise requirement forcing per-member LAPACK and products.

The B = 1 cells use the loop (dispatch check only) and are within noise of 1.0.

## 4. Memory (H3, part of P3)

Each path was measured in a fresh child process (`tracemalloc` peak of the fit; peak RSS):

| B | loop tracemalloc peak | batched tracemalloc peak | child peak RSS (both paths) |
|---|---|---|---|
| 32 | 4.2 MB | 4.3 MB | 85–86 MB |
| 128 | 16.1 MB | 16.6 MB | 100–102 MB |
| 1024 | 127.1 MB | 131.4 MB (+3.4 %) | 245–247 MB |

The values are the same for every class. H3 holds. The only extra allocation is the (B, P, P)
Gram stack and per-group sub-block gathers.

Deviation: the protocol's "peak RSS minus RSS after data generation" was implemented with
`ru_maxrss` (the peak so far) as the baseline instead of current RSS. Because the
data-generation peak dominates, the "fit raised the peak by" figure is 0 for both paths
everywhere. So the RSS evidence reduces to "neither fit raised the process peak", and the
`tracemalloc` peak is the discriminating measure.

## 5. Added complexity (P3)

Counted with `sindy-bench/tools/code_counts.py` against 1b590191.

* **SLOC:** `src/sindy/optimizers.py` 436 → 503 (+67) and `src/sindy/model.py` 747 → 751 (+4),
  so **+71 SLOC** (limit 150). No new dependency, no public-API change: `_BATCHED`,
  `_fit_batch`, `_solve_stacked` and `_TRACE` are private.
* **Cyclomatic complexity:** `_stlsq` 38 → 48, which includes the `solve` closure shared by both
  paths. New `_solve_stacked` is 14, `_fit_batch` 5, `_batchable` 7. `_fit_rows` 31 → 36.

P3 holds.

## 6. Promotion rule

| criterion | result |
|---|---|
| P1 numerical | **pass**: 0 mismatches in 21 + 1 cells, all unit and mutation tests pass |
| P2 gain | **fail**: B = 128 and 1024 need median ≥ 1.5× and min pair ≥ 1.3× for every class. Fails for wc/B128 (min 1.17), wc/B1024, ns/B128 (1.21), ns/B1024, rd/B128 (1.25), rd/B1024, mx/B128 (1.35), mx/B1024. The replication agrees: only wc passes. B = 32 (no class slower than 1/1.05) and B = 1 pass. |
| P3 cost | pass (+71 SLOC, +3.4 % peak traced memory) |

**Decision: the scalar M4 path stays the default** (`_BATCHED = False`; asserted by
`test_default_dispatch`). The batched path remains selectable for tests through the private
switch and is fully tested.

`shared_support`: group selection is identical (bitwise, including `status.group`) under both
threshold unit systems. It would therefore be eligible under the same rule, but its timing was
not measured separately and it is not promoted either.

## 7. Limitations and notes

* **`ns` class never reached Cholesky.** The protocol says the δ range 1e-7…1e-2 makes the `ns`
  class span the certificate edge, but the gate sent every block to SVD. The edge itself is
  covered by the D-0011 F3 knife-edge blocks and by the `mx` class, where Cholesky and SVD
  members share block groups.
* **Original `eq_tb` was ineffective.** It reached only 1/64 members within ±3 ulps. Addendum A
  and `m5a-tb-v1` (committed before any measured run) supply the effective boundary test.
* **Measurement noise.** The machine was shared with other agents throughout (load ≈ 20).
* **Bitwise identity holds in this environment.** It was established with NumPy 2.4.6 / OpenBLAS
  0.3.31 and SciPy 1.17.1 / OpenBLAS 0.3.30. The stacked `eigvalsh`/`trace` gather is
  layout-independent (gufunc linearization), and the factorization and products are the scalar
  path's own calls. A different BLAS build could in principle differ for the stacked `eigvalsh`
  only; the unit tests would detect that.
* **Possible further speedups (not done):** batching the polynomial library and the finite
  differences over equal-length trajectories would remove the remaining per-trajectory cost
  outside the optimizer. It is a separate class 1 change, with its own equivalence test.
