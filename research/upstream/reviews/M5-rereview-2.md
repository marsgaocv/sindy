# Independent re-review 2: milestone M5 (fixes for re-review findings N-1 to N-8)

Reviewer: independent agent (Claude). Date: 2026-12-27.

- **Reviewed:** fix commit `c6deec59` and evidence commit `e6082435` (HEAD). The src, tests and
  sindy-bench trees are identical between them.
- **Diffs:** `bb4190cd..c6deec59` for the code, `bb4190cd..e6082435` for the records.
- **I read:** "Response to the re-review" in M5-response.md, F-0017, the D-0024 note, and errata E-7.
- **Scratch:** `/tmp/claude-1038/s/872701439633/scratchpad/rereview_m5/`
  - probes: r1–r6, earlier q4/q5/q7/c1/c2/t1/t2;
  - recomputed diffs: diff2/;
  - negative-control re-run: neg2/;
  - `git archive` copies: bb/ (bb4190cd) and c6/ (c6deec59).
- **Changes:** I changed no repository file except this one.

## Verdict: **VERIFIED** (no blocker, no major; 3 minor and 2 nits remain open, listed below)

N-1 to N-8 are fixed or dispositioned honestly. The numbers and provenance claims reproduce. None of
the remaining items gates M5. They should go into NEXT.md or a later errata, or be fixed before
tagging if convenient.

## What I re-ran

| check | result |
|---|---|
| whole suite at HEAD (`pytest -q -p no:cacheprovider`) | 724 passed, 1 skipped |
| new tests `test_n1_*`, `test_n2_*`, `test_n3_*` against a bb4190cd archive (own pytest.ini, old src on the path) | **8 failed**, as the lead claims. `test_n1_…[12]` passes on bb4190cd too, which is expected (the p = 12 weights were still fine there) |
| `negative_controls_m5.py` at HEAD (scratch) | 29/29 oracles pass, 28/28 defects detected; M4 14/14 and 15/15. Matches the committed `results/reports/m5_negative_controls.*` |
| `./h diff` (rtol 1e-6, atol 1e-9, `--out` scratch) | 799c→9de5: **150 agree**; f322→49b5: 104 agree; d056→3c35: 252 agree; 1ea2→9de5: 75 agree / 75 coef_mismatch; c431→49b5: 104 agree |
| run provenance | 9de5, 49b5 and 3c35 have `code.commit` c6deec59 and dirty False. They were created at 20:34:32 and 20:39:47, after the commit at 20:34:21, and completed by 20:49:40, before the evidence commit at 20:52 |
| full-suite record | E-log test_start: commit c6deec59, dirty False; junit 20261227-204941-full.xml: 725 tests, 0 failures, 1 skip |
| replay 20261227-203946 | commit c6deec59, dirty False. 323 / 20 / 289 / 0 / 17 / 22. Against 200415, exactly 6 outcomes differ: the 6 `via_compat_label` tests, exclusion → failure. Nothing else changed |
| N-1: probes q4/q5 at c6deec59 | weight norm ÷ trapezoid = 1.00 for p = 4–24 (m = 0, 1, 2). Exact-heat residual at p = 24: 5.6e-9 clean, 1.0e-3 with 0.1 % noise (bb4190cd: 2.0 and 1.72). At p = 20 with noise: 9.6e-4 |
| N-1: exact rational moments (r1.py, Fractions) | `_moments` relative error for m ≤ 2: 7e-16 at p = 4; 6.5e-13 at p = 12; 4.6e-10 at p = 24; 2.2e-7 at p = 32 |
| N-2: timing (t1.py, 200 windows of (31, 51)) | `weak_rows` takes 0.16 s at ab42bcd9, 2.79 s at bb4190cd and **0.07 s** at c6deec59. With a 1.7e9 time offset, where every time window misses the cache, it still takes 0.07 s. In m5b_pde_final.md the weak fits take 0.10–0.38 s, against 1.0–1.6 s for PySINDy |
| N-2: cache correctness (r6.py, 400 random non-uniform windows, cache cleared and re-filled in reverse order) | max difference 0. The key includes p, m and the rounded nodes, and K follows from the node count. Callers receive fresh writable arrays: writing into one does not change the cache. A shifted or scaled copy of a window gives consistent weights (1e-16 at offset 1e2). At offsets ≥ 1e5 it misses the cache, which costs performance only. The node error at those offsets (s computed with round-off of eps·\|a\|/(b−a)) is unchanged from earlier code |
| Collisions | The key rounds s ∈ [−1, 1] to 1e-12, so two windows share a key only if every normalized node agrees within 5e-13. The weights are then equal to that order, so no stale or wrong weights are possible |
| N-3: probe c1 at c6deec59 | every earlier false positive is gone: orthogonal rows scaled 1e8 against 1, coefficients 2e8 and 2e10, homogeneous C scaled 1e10, and normalize_columns. No warning, `converged` |
| N-3: R3 reproducer across ε (r4.py) | warns for ε ≤ 1e-8, and fails for ε ≤ 1e-10 (rhs 1) and ε ≤ 1e-12 (rhs 1e-3). That is essentially the same as bb4190cd. At ε = 1e-8 with rhs 1 it is now `converged` (bb4190cd: failed), with \|Ξ\| about 1.8e7 and the warning still emitted |
| N-4 | D-0024, the paired addendum and E-7 now separate the coefficient error (2.3e-5 → 4.3e-8) from the difference to PySINDy. The numbers match my earlier extraction |
| N-6 | docs/pde.md: "41 points or more", "up to about 40× at 21 points" (I measured a 38× maximum) |
| N-7 | the hint now depends on `project_output` (c2.py: the mean with project_output=False gets the project_output hint) |
| N-8 / S-1..S-3 / R2 / R9 reservations | all dispositioned. R9 is fixed properly: the 6 compat-label outcomes are now failures (5 compat gaps, 1 upstream-internals case), so the replay reports 20 failures |

## Per finding

| id | disposition |
|---|---|
| N-1 | **accepted**: stable through p ≈ 32 for the derivative orders used in practice (m ≤ 4). Residual limit for very large p: see R2-1 |
| N-2 | **accepted**: 40× faster than bb4190cd and faster than ab42bcd9. Cache memory: see R2-2 |
| N-3 | **accepted** for the false positives. The failure detection still depends on the problem's units: see R2-3 |
| N-4 | accepted |
| N-5 | accepted: a clean full suite, negative controls and reruns at c6deec59 are committed |
| N-6 | accepted |
| N-7 | accepted |
| N-8 (S-1, S-2, S-3) | accepted (recorded) |
| R2 reservation | accepted (a per-cell table is deferred to a v2) |
| R9 reservation | accepted (now counted as failure) |

## Remaining findings (none gating)

**R2-1 (minor) — the quadrature degrades again for p ≳ 40, or for m close to p at large p.**
- **Where:** src/sindy/weak.py:84–100.
- **Measurement** (r1.py, r2.py; uniform n = 2p+41; weight-norm ratio against trapezoid):

  | case | ratio |
  |---|---|
  | m = 4, p = 40 | 6.6 |
  | m = 3, p = 48 | 1.0e4 |
  | m = 4, p = 48 | 1.4e4 |
  | m = p = 24 | 59 |
  | m = p = 32 | 533 |

- **Two causes:**
  - `bump(·, p, m)` evaluates ∂^m (1−s²)^p in the power basis, both at the Gauss nodes and on the
    grid. Its moment error reaches 3e-2 at m = p = 40.
  - K = min((n−1)/2, 2p+1) Legendre polynomials on equispaced nodes become ill-conditioned at
    degree ≈ 60 and above.
- **Assessment:** p ≥ 40 is rare and was never in the tested range (the tests go to 24), so this is
  not gating.
- **Suggested fix:**
  - Cap K (e.g. ≤ 40), or fall back to plain trapezoid when ‖correction‖ > ‖w‖.
  - Evaluate ∂^m ψ with a stable formula (Leibniz on (1−s)^p(1+s)^p, or Gegenbauer/Jacobi).
  - Bound p in the docs.

**R2-2 (minor) — the weight cache holds memory at module level, bounded by entry count, not by bytes.**
- **Where:** weak.py:89, `lru_cache(maxsize=4096)`, keyed on a tuple of n Python floats.
- **Measurement** (r3.py): irregular time grid (4001 random times), 1001-point time windows. With
  3000 windows the cache holds **153 MB after the fit returns** (3803 entries; 37 MB with 500
  windows).
- **Scaling:** at the cap this grows to about 165 MB for 1001-point windows and in proportion for
  longer ones. It persists across fits until the process exits.
- **Assessment:** on uniform grids it is negligible (a handful of entries).
- **Suggested fix:**
  - Skip caching when the axis is non-uniform, or use a smaller maxsize.
  - Or key on the window's uniformity plus n rather than on every node.

**R2-3 (minor) — `state="failed"` for numerically inconsistent constraints still depends on units.**
- **Where:** optimizers.py:783–790 (`_violated`).
- **Reproducer** (r5.py): the R3 case (third row = row 0 + 1e-13 noise, inconsistent rhs) with y and
  d multiplied by a scale factor.

  | scale | state | \|Ξ\| | residual |
  |---|---|---|---|
  | 1 | **failed** | 1.8e12 | 1.1e-3 |
  | 1e6 | **failed** | | |
  | 1e-6 | **converged** | 1.8e6, against true values ~1e-6 | 1.4e-9 |
  | 1e-10 | **converged** | 1.8e2, against true values ~1e-10 | 1.1e-13 |

  In the 1e-10 case the residual is about 1e-3 of \|d\|. bb4190cd behaves the same, so this is not a
  regression.
- **Why:**
  - The per-row relative test scales with Σ\|C_ij ξ_j\|, so it cannot see blown-up coefficients
    whose residual is at rounding level relative to their own size.
  - The absolute ‖C_i‖ term makes the test insensitive when \|Ξ\|, \|d\| ≪ 1.
  - The docstring's claim that the test is "scale-invariant … in Ξ" is therefore not true.
- **What still protects the user:** the "nearly dependent" warning, which is now row-normalized
  and fires at every scale.
- **Suggested fix:**
  - Drop the absolute ‖C_i‖ term, or replace it with eps·‖C_i‖·max\|ξ\|.
  - With project_output=True, also report `failed` when the cond warning fired and ‖Ξ‖ exceeds
    the unconstrained least-squares norm by a large factor.
  - Add a test of the R3 case at two unit scales.

**R2-4 (nit) — docs/guide/variants.md:37 and :91 still give the old tolerance "1e-8·(1 + max|d|)".**
The implementation now uses the per-row relative test with row normalization.

**R2-5 (nit) — "within a few percent" is now only conditionally true.**
- **Where:** docs/pde.md:140 ("on uniform grids the weights' norm stays within a few percent of
  trapezoid's").
- **Scope:** it holds for p ≲ 32 with m ≤ 4, not in general (R2-1). State that range.

### Suspicions (not confirmed)

- The cache is process-global and not cleared between fits. I found no correctness consequence
  (keys are complete), only the memory point in R2-2.

## Gate impact (M5_DISPATCH.md §2–§5)

- **§3 weak libraries:** met for the defaults, the protocol windows and p ≤ about 32.
- **§3 runtime:** reported and now favourable.
- **§4:** suites, negative controls, paired regressions and replay are clean at c6deec59.
  The independent re-review is this document.
- **§5:** unchanged.

The open items R2-1 to R2-5 are minor or nits and do not block the M5 verification.
