# Response to the independent M6 review (research/upstream/reviews/M6.md)

- **Lead:** main agent. **Date:** 2026-12-28.
- **Reviewed commit:** 236f4b76. **Fixes up to:** HEAD of work/m6 at the re-review request.
- **Who fixed what:**
  - Evidence and documentation: the lead (6cb02cac, plus the M6c Addendum B commit).
  - Code findings: a fix agent in a worktree (4a8d809d, merged as e535b40f).
  - Regression tests: in `tests/sindy/test_m6_review_fixes.py` and
    `tests/bench/test_m6c_scoring.py`. They were checked to fail on the parent commit (a
    `git archive` copy) and to pass after the fix.

| finding | status | what changed | evidence |
|---|---|---|---|
| M6-R1 (major) | fixed | m6c_findings.md: same-model rate is 100 % in 3 of 4 clean cells, and 50 % in Van der Pol 0 % (verdict rejected; SD 1.8e-5, SF 2.6e-8). The Van der Pol 0 % rejection is described as real in direction and negligible in size | results/reports/m6c_pilot.json cells_detail |
| M6-R2 (major) | fixed | Findings §2 now has the full per-cell selected-vs-default table, with every cell where selection is worse than the defaults: SF worse in score on oscillator 5 % and Lorenz 5 %; SD worse in score in 5 of 8 noisy cells and in F1 in 4 of 8. The Lorenz claim is scoped to 5 %, and the P3a row has the noisy-cell caveat. "Underfits at ≥ 1 %" is corrected to "clearly at 5 %; at 1 % only the oscillator". selection.md §9 is rewritten with the pilot's scope stated (10 seeds, 4 systems, one validation trajectory) | recomputed from m6c_pilot.json |
| M6-R3 (major) | fixed | `sindy.forecast(kind="history", tune=True, lags=None)` tunes L over (1, 2, 4, 8) and records `settings["lags"]` / `settings["lags_chosen"]`. An explicit `lags=` fixes L. `tune=False` is unchanged (L = 4). `sindy.fit(tune=True, lags=...)` raises a ValueError pointing to the two delay-model entry points. selection.md §1/§2/§6/§8, forecasting.md, EXCLUSIONS (PR-15 history length) and D-0027 (5d) are updated. M6c Addendum B records that the frozen v1 run used fixed L = 4 in the CXT partial arm | `test_m6r3_*`; reviewer probe p4 now gives pool L [1, 2, 4, 8], chosen 8 |
| M6-R4 (minor) | fixed (disclosure) | D-0027 (1) records the irregular-grid default change with the review's numbers, and its independent justification (bounded weight growth). docs/pde.md has the measured clean-accuracy cost and the noisy-data gain | D-0027; docs/pde.md |
| M6-R5 (minor) | fixed | ConstrainedSR3 check (b) compares against the minimum-norm least-squares solution of Θξ ≈ y at Θ's numerical rank, with no ν term. variants.md now states exactly what is tested | `test_m6r5_*`; p7_fp.py: 0 of 12 falsely failed (was 6). Grid Θ 1e-6..1e4 × y 1e-6..1e6 × ν 1e-12..1e6 × normalize: true positives 120/120 before and after, false positives 36/120 → 0/120 |
| M6-R6 (minor) | fixed | `_WeightCache` rounds the nodes once and uses them for both the key and the computation | `test_m6r6_*`; p14.py bitwise equal. Against the previous code: p = 4 Θ ≤ 7.2e-14 relative, coefficients ≤ 4.7e-13, same supports |
| M6-R7 (minor) | fixed | EXCLUSIONS.md has 12 new M6 rows: tune=True with fields/weak, modes/weights/x_dot, discrete via sindy.fit, history length via sindy.fit, the wall-time budget, the RK4 rollout criterion, DirectForecaster controls and the equal-budget comparison, delay/context forecasting on irregular grids, save of M6 models and reports, DMD/reservoir baselines, and the compat predict convention. Re-rendered against replay 20261227-231814 | docs/EXCLUSIONS.md; sindy-bench/tools/exclusions_table.py |
| M6-R8 (minor) | fixed | `validation=` together with a non-default `test_fraction`, `scheme` or `n_valid_blocks` raises a ValueError naming them. Unused split settings are recorded as `None` | `test_m6r8_*` |
| M6-R9 (minor) | fixed (protocol text) | M6C_PROTOCOL Addendum A: what query.npz holds (`x_query`, `x0`), what the adapter actually reads, and that no leak occurred. Dropping `x_query`/`x0` under `observed_test` is an M7 freeze item | Addendum A |
| M6-R10 (minor) | recorded | Plan deviation D-0027 (5a). Findings §4 says the DF result is not an equal-budget comparison. EXCLUSIONS PR-11 row | D-0027 |
| M6-R11 (minor) | recorded | Plan deviation D-0027 (5b). The complete replay and the diff reruns run through `./h`; Full runs the negative controls, a replay smoke and a reference check | D-0027; docs/TESTING.md |
| M6-R12 (minor) | documented | The `WrappedOptimizer` docstring and EXCLUSIONS (OPT-27..29 predict) state the convention difference: coefficients match to ≤ 5e-12, while upstream predicts through the inner regressor. The probe is preserved as research/upstream/probes/m6_review/p15_wrappedoptimizer_predict.py. An upstream-bug registry entry with independent verification is an M7 item | docstring; EXCLUSIONS |
| M6-R13 (minor) | fixed | Criterion-validity scope (3 criteria; ρ against −F1 down to 0.22), tuning-time ranges per system and training length, context latency per view, Lorenz x-only context arms (0.61–0.80), and context tuning hurting on the clean partial oscillator, all corrected in findings §3–§5 | recomputed from the case files |
| M6-R14 (minor) | fixed | In-file "EXPLORATORY / POST HOC" labels in m6c_rule_check.txt and m6c_criterion_validity.json (`_label`). `m6c_rule_check.py` uses a path relative to the script. The regenerated content is otherwise unchanged (1-line diffs) | git diff 6cb02cac |
| M6-R15 (minor) | fixed | 7 scoring tests: support and coefficient error, pool scoring on the saved grid, VPT crossing, mid-horizon divergence, partial observation with a scale subset, context horizon truncation, and delay-truth term names = `HistoryModel.term_names`. All of them also pass on the old code, so no scoring bug was found and `score_m6c` is unchanged | tests/bench/test_m6c_scoring.py |
| n-1 | fixed (doc) | selection.md §1: the purge is applied per fold for rolling origins, so a gap is training data for later folds | — |
| n-2 | fixed (doc) | "no `sindy.fit` tuning path; `tune_context(kind="discrete")` exists" | selection.md §8 |
| n-3 | fixed | Context failure messages use absolute time (probe p3: t = 0.999997, matching t_last_valid 0.999) | `test_m6rn3_*` |
| n-4 | open (nit) | AIC/BIC with rolling origins mixes the last fold's k with all folds' residuals. AIC/BIC are diagnostic columns only; listed for M7 | — |
| n-5 | open (nit) | `h_min` over all trajectories affects only the purge of a non-`iwindow` SavitzkyGolay reach. Listed for M7 | — |
| n-6 | accepted | float32 pool forecasts affect only the post hoc oracle in clean cells (≤ 1e-8 absolute). Noted in the findings scope | — |
| n-7 | fixed | The reviewer pointed at `per_cell`, which already charged failures through `val()`. The function that dropped failed cases was `cell_p1`, now fixed. A re-analysis of the v1 run is byte-identical to the committed report (0 failed cases) | `test_m6rn7_*` |
| n-8 | fixed | Coefficient error is discussed in findings §2 | — |
| n-9 | at close-out | The trajectory snapshot is refreshed at M6 close-out | — |
| n-10 | fixed (doc) | docs/pde.md explains why the example sets α = 1e-5 (the default ridge can empty a weak model on small-magnitude targets; pre-existing) | — |

Suites and replay after the fixes (at ef7c89b0, clean): Full suite 848 passed, 1 skipped (sklearn) in
407 s; replay 20261228-003334: 671 = 333 pass, 15 failure, 284 exclusion, 0 pending, 17 missing
environment, 22 upstream failure (unchanged from 20261227-231814).

## Response to the re-review (research/upstream/reviews/M6-rereview.md, commit 639c4da1: VERIFIED)

| id | action | evidence |
|---|---|---|
| N-1 | fixed (doc) | m6c_findings.md §2: "drops terms" limited to the 4-term systems; Lorenz 5 % gap stated as coefficient values (F1 0.873 both, 6.0 terms) |
| N-2 | fixed (code) | `sindy.save`/`to_dict` raise `NotImplementedError` (PR-17) for non-SINDy objects; test `test_m6rr_n2_…` |
| N-3 | fixed (code) | `validation=` also refuses non-default `valid_fraction` and `n_folds`; tests `test_m6rr_n3_…` (2 cases) |
| N-4 | fixed (tests) | 3 tests: finite error above the cap, horizon at Hc, latency mean; each kills its mutation (cap removed, `h < Hc`, max latency) checked by hand, file restored. The VPT `>`→`>=` boundary mutant is not covered (exact-0.5 errors are not constructible robustly); recorded for M7 |
| N-5 | recorded | M6C_PROTOCOL.md Addendum C; margin over completed cases is an M7 freeze item |
| N-6 | fixed (doc) | default arm timing 0.03–0.39 s including forecasts |
| N-7, N-8 | fixed (doc) | docs/pde.md and D-0027 (1): the two problems separated; "(p = 4)" scope added |
| N-9 | fixed (doc) | VPT censoring sentence corrected (clean Lorenz also censored) |
| n-14 | fixed (doc) | float32 pool disclosure added to the findings scope |
| n-11, n-12, n-13 | open (M7) | "inf x" wording at y ≈ 0; R5 threshold to be stated in variants.md; message digits |
