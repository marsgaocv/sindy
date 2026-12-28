# Lead response to the M5 review (research/upstream/reviews/M5.md, reviewed at ab42bcd9)

Fix commits: 8e812e84 (R1, R5, n-3, n-4), 15aac422 (R3, R4, R7, R9), then the evidence and
records commit(s) after the reruns listed below. Each code fix has a regression test in
`tests/sindy/test_m5_review_fixes.py` that fails on the reviewed code and passes after the fix.
This was checked by running the test file against a `git archive` copy of the earlier commit,
with its own `pytest.ini` so that the repository `src/` is not on the path.

| id | disposition | change | evidence |
|---|---|---|---|
| M5-R1 | fixed | `weak.axis_vector`: trapezoid plus least-norm moment correction (exact for Legendre P_0..P_K, K = min((n-1)//2, 2p+1)). Two alternatives were measured and rejected: exact integration against the piecewise-linear interpolant (PySINDy's method) is O(h²) and 10²–10⁹× worse than trapezoid on long windows for m = 0; an uncapped K = n-1 amplifies weight norms up to 1e7× on irregular 9-point grids. docs/pde.md accuracy note rewritten. | F-0015; tests `test_r1_*` (quadrature at 9/11/21 points to 1e-5 relative; moments and weight norms; default-window 2-D heat recovery; exact-equation residual < 1e-5, previously 1.38; compat 1-D heat = `0.300 x0_11`, matching PySINDy 2.1.0). Reviewer probes p3/p4/p5/p7/p8 re-run: default residual 1.38 → 4.6e-7, irregular t (41) 0.16 → 4e-10, λ–ω default windows exact to 3 digits. M5b protocol re-run: see "Reruns". |
| M5-R2 | erratum | `results/reports/m5_review_errata.md` E-1. The "grid edge is not limiting" sentence is withdrawn, with per-cell numbers (recomputed by the lead; they match), leave-one-cell-out numbers and the test-power note. D-0021 is unchanged. | lead re-run of probe `lor.py` |
| M5-R3 | fixed | `_row_basis` warns when the retained rows have cond > 1/√eps; `ConstrainedSR3` with `project_output=True` reports `state="failed"` when the residual exceeds 1e-8·(1+max\|d\|). docs/guide/variants.md updated. | `test_r3_*` (also checks that well-posed constraints give no warning and no failure) |
| M5-R4 | fixed (documented, default kept) | The ensemble status now carries `constraint_residual` for a `ConstrainedSR3` base and warns when the aggregate violates the constraints. variants.md documents that only `mean` preserves linear constraints. The median default is kept (it is upstream's default and its documented semantics). | `test_r4_*` |
| M5-R5 | fixed | Windows need at least 2p+1 points per axis (ValueError). This includes a default on an axis shorter than 2p+1. | `test_r5_*`; docs/pde.md table row |
| M5-R6 | re-run | Paired regressions re-run at the fix commit (m4-differential, m3-differential, m5b). | addendum in `m5_paired_regressions.md` |
| M5-R7 | fixed | `run_replay.provenance` records `commit` and `dirty` (uncommitted changes under src/ or sindy-bench/). The replay is re-run on a clean tree. | new replay run (see "Reruns") |
| M5-R8 | fixed | The 81 superseded reconciliation records get `status_final_m5` from the final replay. The stale diagnostic-run text is corrected in run_replay.py. | `replay_reconciliation_m5.jsonl` |
| M5-R9 | fixed (flagged, classification kept) | Outcomes that rest only on a compat refusal label are flagged `via_compat_label` / `needs_review` and listed in their own REPLAY.md section, each with the reason. | new replay |
| M5-R10 | erratum + deviation recorded | errata E-2; D-0024 records the removal as a deviation from M5A_PROTOCOL §7 | |
| M5-R11 | erratum | errata E-3 (range 0.69–1.65×; no class passes in the replication) | |
| M5-R12 | erratum | errata E-4 | |
| S-4 (irregular t) | resolved by R1 | The 16 % residual on uniformly random t came from the trapezoid moments; it is now about 4e-10 with 41-point windows. docs/pde.md describes the weight-norm caveat on strongly irregular grids. | reviewer probe p4 |
| n-1 | not changed (documented) | A duplicated periodic endpoint is already documented. A heuristic warning (f[0] ≈ f[-1]) would also fire on legitimate fields, so it was not added. | |
| n-2 | deferred | The parameterized-library column checks are recorded as an M6 candidate in NEXT.md. | |
| n-3 | fixed | `field_info["weak"]["window_extent"]` is now per window | |
| n-4 | fixed | D-0020..D-0023 and F-0014 dates corrected in place, with a note | |
| n-5 | fixed | docs/guide/controls.md wording; errata E-5 | |
| n-6 | fixed | errata E-2 states the patch base (applies on 66f034eb; checked) | |
| n-7 | accepted | The reviewer re-did the mutation check (5/5 caught). The lead's record is this line. | |
| n-8 | not changed | Same practice as M4: per-row status is in the M5 status note | |
| n-9 | fixed | docs/pde.md cites replay 20261227-190323 | |

## Process failure during the fixes (F-0016)

The first M5b re-run (R20261227-193019-…-2771) was stopped and abandoned. The lead had edited
the optimizer code and used `git stash` while its workers were importing the package. All
evidence reruns were then made from the clean commit 15aac422, with no edits to code paths
while they ran.

## Reruns (all from clean commits, no edits during the runs)

| what | run | result |
|---|---|---|
| M5b protocol (m5b-pde-v1) | R20261227-193915-m5b-pde-v1-candidate-799c at 15aac422 | 150/150 completed; vs 1ea2: 75 strong agree, 75 weak coef_mismatch, 0 support mismatch; report `results/reports/m5b_pde_after_review.md` (original `m5b_pde.md` kept) |
| M5b verification | `m5b_verification.json` regenerated | weak quadrature errors 1e-4 → 1e-8–1e-10; semi-weak `u u_xx` 9.1e-3 (FD-limited, unchanged) |
| negative controls M5 + M4 | negative_controls_m5.py at 15aac422 (scratch output) | 29/29 oracles pass, 28/28 defects detected; M4 14/14, 15/15 (the chain-rule mutation is retargeted to the new `axis_vector` line) |
| paired m4-differential | R20261227-194847-…-f322 | 104 agree vs M4 c431 and vs M5 0923 |
| paired m3-differential | R20261227-194847-…-d056 | 252 agree vs M5 a86e; vs M3 57de 216 agree / 36 forecast-only (unchanged) |
| replay | results/replay/20261227-194846 at 15aac422 | 322 pass / 15 failure: `test_1D_weak_pdes` became a failure because of the new 2p+1 minimum (H_xt=2 on a 10-point grid) → compat now widens with a warning (d2d5f73d) |
| replay (final) | results/replay/20261227-200415 at d2d5f73d, dirty False | 671 = 323 pass, 14 failure, 295 exclusion, 0 pending, 17 missing env, 22 upstream failure; **0 per-test differences from 190323**; 6 outcomes listed under "resting only on a compat refusal label" |

Open after the review: 4 of the 6 compat-label outcomes (`test_fit[STLSQ|SR3|ConstrainedSR3|DummyLinearModel]`)
are `WrappedOptimizer` wrapping a native or plain linear model. That is a compat gap (upstream
supports it), not a scope decision. It is reported as a remaining M5 gap and an M6 candidate. It stays
classified as an exclusion via OPT-29 and is flagged.
