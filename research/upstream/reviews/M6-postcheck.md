# M6 post-sign-off check: 639c4da1..2642ffe1 (tag checkpoint/m6-verified)

- **Reviewer:** the independent M6 reviewer. **Date:** 2026-12-28.
- **Tag:** `checkpoint/m6-verified` (tag object 4450a7cb) points to commit 2642ffe1.
- **Commits reviewed:** 353c71bd, f6ee5de0, 2642ffe1.

## Result: **OK** (no findings that block the push; 2 nits)

### Code

- **`io.to_dict` (N-2).**
  - Objects without `_get` now raise `NotImplementedError(... FEATURE_MATRIX PR-17)` before
    any file is written. Probe: HistoryModel and LinearAR both raise, and no file is created.
  - SINDy and DiscreteSINDy still save. A SINDy save and load round trip gives bitwise-equal
    coefficients.
  - Before the change these objects raised `AttributeError`, so no call that worked before is
    refused now.
- **`select.tune` (N-3).**
  - `valid_fraction` (default 0.25) and `n_folds` (default 3) are added to the R8 check.
  - Default values are still accepted, including NumPy scalars (`np.float64(0.25)`,
    `np.int64(3)`).
  - Callers that could be affected:
    - `tune_context` never passes `validation=`;
    - the M6c adapter calls `sindy.fit(xtr, dt=dt, objective=obj, tune=True, validation=xva)`
      without split options (m6c_pilot.py:165);
    - no tutorial or adapter, and no test outside the new ones, combines `validation=` with
      these options (grep);
    - the context-state path `sindy.forecast(..., tune=True)` still runs.
  - No legitimate call is rejected.

### Tests

- The new tests are meaningful:
  - the N-2 save refusal;
  - N-3, parametrised over both options;
  - N-4 cap: a finite error of 1e6 is capped at 10 and is not counted as a failure;
  - N-4 context horizon: a horizon equal to Hc is scored;
  - N-4 latency: entries 1 and 3 must give 2, which kills the max mutant.
- The two `ENS-04` cap tags only add capability IDs; they do not change behaviour.
- Runs:
  - test_m6_review_fixes, test_m6c_scoring and test_m6b_selection: 59 passed;
  - Quick suite at 2642ffe1: 822 passed, 1 skipped, in 41.2 s.
- The 854 + 1 collected tests in D-0028 are consistent with 823 Quick + 32 deselected.

### Documents

- **docs/pde.md and D-0027 (1) (N-7, N-8).** The noise numbers are now attributed to the
  separate 12-seed problem. The uniform-grid sentence is scoped to p = 4, with large-p change
  by design. Both are correct against the numerics re-audit.
- **m6c_findings.md:**
  - N-1: Lorenz 5 % has equal F1 0.873 and 6.0 active terms, with coefficient errors 0.34 vs
    0.14 — correct.
  - N-6: 0.03–0.39 s — correct.
  - N-9: VPT is censored for SD and SF in every clean cell, 10 of 10 seeds — correct per the
    re-audit's case-file recomputation.
  - n-14: the float32 disclosure is present.
- **M6C_PROTOCOL.md Addendum C (N-5).** It matches the re-review probe (margin about 4e-9 →
  0.05) and correctly states that v1 is unaffected (0 failed cases).
- **D-0028.** It agrees with the review chain:
  - round 1: 3 major, 12 minor, 10 nits;
  - round 2: verified, N-1..N-5;
  - the open items carried to M7;
  - replay, negative controls and M6c evidence as previously verified.
- **PROGRESS.md.** The M6 row is consistent.

### Nits

1. D-0028 and PROGRESS say "M6 is not pushed (user instruction)". That was true when the tag
   was made. Once the authorized push happens, record it in a new D-record or the push audit;
   do not edit the tagged text.
2. This file is committed on work/m6 after the tag, so the branch is one commit ahead of
   `checkpoint/m6-verified`. Reconcile that before pushing, as was done for 639c4da1.
