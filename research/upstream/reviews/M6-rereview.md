# Independent re-review: milestone M6

Reviewer: independent agent (Claude), the same reviewer as research/upstream/reviews/M6.md. The
two sub-auditors of the first round were resumed with their context: [M6c audit] and
[numerics audit]. I re-checked their key claims where marked. Date: 2026-12-28.

- **Reviewed commit:** `3a2974ef` (work/m6).
- **Fix commits:** 6cb02cac, 4a8d809d (merged as e535b40f), ef7c89b0 and 3a2974ef.
- **Response:** research/upstream/reviews/M6-response.md.

## Verdict: **VERIFIED** (no blocker, no major; 5 new minor and 7 nits, none gating)

- **The three majors are resolved.**
  - The corrected M6c findings and guide §9 recompute from the run data (M6-R1, M6-R2).
  - History length is now selectable through `sindy.forecast(kind="history", tune=True)`, and
    the error raised by `sindy.fit` is correct (M6-R3).
- **No fix introduced a regression.**
  - `tune=False` stays bitwise identical to `checkpoint/m5-verified` outside the weak path.
  - The R5 reference removes every false positive on a 120-configuration grid and keeps full
    detection.
  - R6 moves uniform p = 4 *closer* to M5.
- **Before the tag:** fix the new minors N-1 to N-5, or record them in D-0027.

## Method

- **Suites.**
  - Quick at HEAD: 816 passed, 1 skipped, in 43.5 s.
  - `tests/sindy/test_m6_review_fixes.py` and `tests/bench/test_m6c_scoring.py`: 22 passed.
  - I did not re-run Full. The lead reports 848 passed, 1 skipped.
- **My probes,** re-run at HEAD in `/tmp/claude-1038/s/872701439633/scratchpad/m6review/`:
  - p2 (leakage);
  - p3 (forecasting semantics);
  - p4, extended with an R8 check (summary, the L-tuning paths, the `sindy.fit` error);
  - new: p5_n3.py (absolute failure messages for state, discrete and history contexts) and
    p6_exc.py (spot-checks of the new EXCLUSIONS rows).
- **[numerics audit]** (`…/num2/`):
  - fresh `git archive` trees of HEAD, 236f4b76 and the M5 tag (`python -I`, `sindy.__file__`
    checked);
  - p5–p8, p10, p12–p15 and cmp.py;
  - new: q1_grid (R5 grid), q2_rank (rank-deficient and zero-reference cases) and q3_fc
    (`tune=False` forecasts against 236f4b76).
- **[M6c audit]** (`…/m6c2/`):
  - independent recomputation of every number in the rewritten `m6c_findings.md` and
    `selection.md` §9 from the case JSONs and artefacts;
  - re-runs of the analysis, rule check and criterion validity;
  - 17 mutations of `score_m6c` against the scoring tests;
  - D-0027 checked against the code and data.
- I did not modify any repository file other than this one.

## Status of the original findings

| id | status | verification |
|---|---|---|
| M6-R1 (major) | **resolved** | Findings: "100 % in 3 of 4 clean cells; Van der Pol 50 % (rejected)", SD 1.8e-5 and SF 2.6e-8, match m6c_pilot.md:27. [M6c audit]: Van der Pol 0 % disagrees in 5 seeds, with SF better in each and F1 1.0 throughout. |
| M6-R2 (major) | **resolved** | All 12 rows of the new per-cell table match the case data. SF is worse than D0 only on oscillator 5 % (0.147 vs 0.108) and Lorenz 5 % (1.19 vs 0.634). SD is worse in score in 5 of 8 noisy cells and in F1 in 4 of 8. Guide §9 states the pilot's scope; "clearly at 5 %; at 1 % only the oscillator" holds (2.0 / 1.8 / 2.2 of 4 terms). Coefficient-error wording: see N-1. |
| M6-R3 (major) | **resolved** | p4 at HEAD: the public history `tune=True` pool has L values [1, 2, 4, 8] and chose 8. `sindy.fit(tune=True, lags=…)` raises a ValueError naming both entry points. `settings["lags"]` and `settings["lags_chosen"]` are recorded. `tune=False` is bitwise equal to 236f4b76 for state, history and discrete (q3_fc). Addendum B is accurate: the frozen CXT partial arm used L = 4. selection.md §2, §6 and §8 are correct. |
| M6-R4 (minor) | resolved (disclosure), wording nit N-7 | D-0027 (1) and docs/pde.md give correct numbers (1.70e-4 re-measured) |
| M6-R5 (minor) | **resolved** | p7_fp: 0 of 12 cells falsely failed (6 before). q1 grid (Θ 1e-8..1e6 × y × ν 1e-12..1e6 × normalize): TP 120/120, FP 0/240, FN 0. A null-space pin on a rank-deficient Θ is not falsely failed up to 1e10. The variants.md wording matches the tests. Residual corner cases: n-11, n-12. |
| M6-R6 (minor) | **resolved** | p14 is bitwise equal at HEAD. At p = 4 uniform, weights vs 236f4b76 differ by ≤ 3.3e-12 relative and coefficients by ≤ 3.7e-13; vs M5 by ≤ 1.8e-15 and ≤ 3e-14. All 18 heat/Burgers supports are identical. Irregular-grid behaviour equals 236f4b76. The cache byte bound still holds (32.00 MB accounted, 32.59 MB traced). |
| M6-R7 (minor) | resolved, except N-2 | 12 M6 rows were added. Spot-checks: `mode`, `sample_weight` and `x_dot` with `tune=True` raise NotImplementedError as stated. `sindy.save(HistoryModel)` does not raise an actionable error (N-2). |
| M6-R8 (minor) | resolved, gap N-3 | p4: `validation=` with `test_fraction=0.3` raises a ValueError naming it. Unused options are recorded as `null`. Default-valued options still pass; I found no legitimate call that is now rejected. |
| M6-R9 (minor) | resolved | Addendum A is accurate (evaluate.py:100-105; the adapter reads only `x_train`, `x_valid`, `t` and `obs_forecast`). The evaluator still writes `x_query` and `x0`, which is deferred to the M7 freeze. |
| M6-R10 (minor) | recorded | D-0027 (5a) is accurate (m6c_pilot.py:230, 261: DF ran with frozen defaults). There is also an EXCLUSIONS PR-11 row. |
| M6-R11 (minor) | recorded | D-0027 (5b) matches docs/TESTING.md and harness/cli.py. |
| M6-R12 (minor) | resolved (documented) | Compat coefficients and predictions are bitwise equal to 236f4b76. Coefficients are ≤ 5.2e-12 from PySINDy. The docstring's description of upstream predict is accurate; "normalized coordinates" applies only with `normalize_columns=True` (nit). |
| M6-R13 (minor) | resolved, nit N-6 | Tuning ranges are 3.19–4.97 s (1,000–2,000 samples) and 9.18–15.92 s (5,000). Tuned context latency is 2.47–8.57 s full view and 0.30–0.58 s partial view. Lorenz x-only context arms are 0.610–0.800. Criterion validity is ρ 0.55–0.96 against the test score and 0.22–0.90 against −F1. All match. |
| M6-R14 (minor) | resolved | The re-generated outputs are byte-identical to the committed files, which equal the 236f4b76 versions apart from the label. The rule-check path is now relative. |
| M6-R15 (minor) | resolved, gaps N-4 | 7 meaningful hand-computed tests. 12 of 17 mutations are killed. |
| n-1, n-2, n-8, n-10 | resolved (doc) | Rolling purge applies per fold, and the guide now says so; the guide distinguishes the `sindy.fit` path from the `tune_context(kind="discrete")` path; coefficient error is discussed (see N-1); the PDE ridge note is accurate (lstsq gives u_xx = 1.000, default STLSQ 0). |
| n-3 | resolved, nit n-13 | p5_n3: state "near t=0.999997" with t_last_valid 0.999. Discrete and history give "step 35 after the context end (t=74)" / "(t=37)", consistent with n_valid 34. The regex leaves `dt=` and `rtol=` untouched. |
| n-4, n-5 | open (accepted for M7) | — |
| n-6 | accepted, but not disclosed as claimed (n-14) | — |
| n-7 | resolved, side effect N-5 | Re-analysis of v1 is byte-identical (0 failed cases). |
| n-9 | at close-out | — |

## Re-verified that nothing regressed

- **Leakage (p2 at HEAD).** The output equals the first round in all 6 configurations. The
  sealed tail is invariant; the gaps are invariant for block and multi-block splits (for rolling,
  by design, as now documented); the fold-0 fits are invariant to the validation data.
- **Forecasting semantics (p3).** Control alignment errors are 0.0; context times are
  t_last + k·dt; direct coefficients equal a^h; divergence status is correct.
- **`tune=False` defaults** ([numerics audit], cmp.py, 21 cases, HEAD vs M5 tag). Everything
  outside the weak path is bitwise identical, including ConstrainedSR3 (the R5 change only runs
  when the constraint rows are nearly dependent) and Ensemble(seed).
- **M6c.**
  - The analysis, rule check and criterion validity re-run byte-identically.
  - `git diff 236f4b76..HEAD -- experiments/` is empty.
  - m6c_pilot.md and m6c_pilot.json are unchanged.
- **D-0027.**
  - (2): the "larger support" fix and the `failed` state of R2-3 agree with the numerics audit's
    first-round true-positive results; the revised reference is as stated.
  - (3): the replay outcomes +10 pass, −5 failure, −5 exclusion are consistent with M5 323/20/289
    vs M6 333/15/284.
  - (5a), (5c) and (5d) are accurate. In particular for (5c): budget 200 gives 1,090 fits, and
    `n_bootstrap=0` gives 122.
  - (4) and (6) match the data.

## New findings

| id | severity | where | one line |
|---|---|---|---|
| N-1 | minor (evidence) | results/reports/m6c_findings.md §2 (coefficient error) | "Tracks F1 … largest where SD drops terms at 5 %: … Lorenz 0.34" is wrong for Lorenz |
| N-2 | minor | EXCLUSIONS PR-17 (M6 models) row; `sindy.save` | `sindy.save(HistoryModel)` raises `AttributeError: 'HistoryModel' object has no attribute '_get'`, not an actionable error as "deferred" requires |
| N-3 | minor | select.py R8 check | `validation=` with `valid_fraction=` (or `n_folds=`) is still silently accepted, unlike `test_fraction`, `scheme` and `n_valid_blocks` |
| N-4 | minor (tests) | tests/bench/test_m6c_scoring.py | 5 of 17 `score_m6c` mutations survive, including removing the cap of 10 on finite errors and changing `h <= Hc` to `h < Hc`; both paths are exercised by the v1 run |
| N-5 | minor (analysis rule) | sindy-bench/tools/m6c_analysis.py `cell_p1` (n-7 fix) | A failed case is charged 10 in both arms, so its difference is 0, but it enters the ±5 % equivalence margin; this makes "supported" easier, and §6 does not say so |

### Details

**N-1.** At Lorenz 5 %, SD and SF have the same F1 (0.873) and the same mean number of active
terms (6.0), yet coefficient error is 0.344 against 0.142 ([M6c audit]). On Lorenz the gap lies
in coefficient values, not in the support.
Fix: limit "drops terms" to the three 4-term systems.

**N-2.** The key at the top of EXCLUSIONS defines `deferred` as "refused with an actionable
error". Reproduced by p6_exc.py.
Fix: raise `NotImplementedError` in `sindy.save` for objects that are not SINDy or DiscreteSINDy,
or reword the row.

**N-3.** Reported by [numerics audit]. The report records both options as `null`, so it is not
misleading, but the behaviour is inconsistent.
Fix: add these two options to the check, or document why they are exempt.

**N-4.** The surviving mutations ([M6c audit], `m6c2/mutate.py`):
- the cap of 10 on finite errors is removed (the HT mean score on Lorenz partial is 3.98, so
  large errors occur);
- the context filter `h <= Hc` is changed to `h < Hc` (Van der Pol and Duffing have Hc = 500
  with a horizon at 500);
- the VPT comparison `>` is changed to `>=`;
- latency is aggregated by max instead of mean;
- one equivalent mutant.

Fix: add a finite forecast with error above 10, a context with a horizon exactly at Hc, and two
latency entries.

**N-5.** Probe: marking one duffing/full/0 case as failed moves the margin from about 4e-9 to
0.05. There is no effect on v1, which has 0 failures.
Fix: compute the margin over completed cases in future protocols, or state the rule in an
addendum.

### Nits

- **N-6.** "A default fit takes 0.03–0.3 s": that is D0 timing including its 6 forecasts, up to
  0.39 s on Lorenz.
- **N-7.** In D-0027 (1) and docs/pde.md, the 0.1 % noise numbers come from a different problem
  (12 seeds, irregular t and x, 200 windows) than the 101×128 residual they are written next to.
- **N-8.** "Uniform grids unchanged to ≤ 3e-12" holds at p = 4. At p = 24 the weights differ from
  M5 by 1.3e-6, which is the intended R2-1 fix. Add "(p = 4)".
- **N-9.** In findings §2, "VPT censored at 5 time units except Lorenz" is wrong: clean Lorenz SD
  and SF are also fully censored (10 of 10 seeds).
- **n-11.** R5 with y ≈ 0: the min-norm reference is 0, so any constrained solution through a
  near-copy row is `failed` with the message "inf x larger". The state is defensible (the
  coefficients are not determined in floating point), but the "inf x" wording is not. The same
  happened at 236f4b76.
- **n-12.** R5 is a threshold rule. Blow-ups below 1/√eps (about 6.7e7×) pass as `converged`;
  for example, coefficients of 1.86e6 when the true values are about 1. The "nearly dependent"
  warning still fires, and variants.md says the rule is "a heuristic … not a proof". The doc
  could state the threshold.
- **n-13.** `_absolute_message` formats times with `.6g`. For a context starting at t0 = 100, the
  message says "near t=101" while `t_last_valid` is 100.999 (p5_n3). Use more digits.
- **n-14.** The response row for n-6 says the float32 pool note was added to the findings scope;
  it is not in m6c_findings.md, M6C_PROTOCOL.md or selection.md.
