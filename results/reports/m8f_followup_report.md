# M8f final follow-up report (D-0046), 2026-12-31

Scope: push verified M8f; implement E1; Phase D weak-form alpha study; one versioned re-freeze;
docs/examples/notebooks; review; push with a verified tag; M9 readiness. No M9, sealed data, RSI-I
trials, release or spending.

## 1. M8f push
main af9649b317..d6379432fb (fast-forward), audit clean, GitHub Actions run 52908563251 success,
fresh clone: fsck clean, clean-venv install and fit, `./h ci` PASS.

## 2. E1 (only `src/sindy/select.py` changed)
- `sindy.fit(..., autotune=True)` / `"auto"` parameters: both objectives score candidates by
  validation simulation (rollout) error; discovery over 10/25/50 steps, forecasting over
  100/250/500. Default forecasting horizons the validation data cannot hold
  (h > vlen - 1 - n_origins) are dropped; if none fits, 10/25/50 (reported as a check).
- Unchanged: untuned fits (pinned at atol 1e-12 and bitwise by the identity run), every explicit
  setting, `lags="auto"` and discrete tuning (10/25/50, no wider search), the v1 context path
  `tune_context`, the PDE default alpha = 0.05.
- Report: criterion named in words ("simulation error over 10/25/50 steps"), horizons shown,
  `as_dict()["schema"] = 2`. Pre-E1 behaviour: `Options(criterion="derivative")` or
  `Options(horizons=(10, 25, 50))`, reproduced bitwise by `tests/sindy/test_e1_defaults.py`.
- Docs: selection and forecasting guides, MIGRATION_v2 "Changed defaults", README, tutorials
  03–05, example and notebook 05 (now 7/7 true terms, rel. error 0.003), CONTRACTS v0.9.

## 3. Re-freeze (FREEZE_MANIFEST_v3, round 3, code 53368d9ff4)
| baseline | vs M7 | note |
|---|---|---|
| default (untuned) | 2180/2180 bitwise | unaffected, verified |
| selected | 1526/2180 identical; 654 differ | only tuning-derived records (chosen candidate; 625 also coef/derivative/forecast) |
| history | SD/SF tuned arms differ; CXT, CB0/1, CX0, H0, HT (delay), DF identical apart from timing | plus `pool/settings/criterion`, `same_table` and the HT report `schema` key |
| reference (PySINDy) | M7 run kept | not affected |

M7 runs and manifests unchanged. Round 1 (superseded) and the aborted round 2 are kept as evidence.
Protocols `experiments/m8f-e1-baseline-{selected,history}-v1.yaml`; amendment
`docs/bench/SINDY_BENCH_PROTOCOL_v2_AMENDMENT_E1.md` plus errata.

## 4. Phase D: weak-form alpha, fixed vs automatic (preregistered, seeds 6501–6530, 2,400 cases x 4 arms)
Truth-free threshold for every arm. Exact recovery: alpha = 0.05 (default) 48.0 %; automatic alpha
66.0 % (+18.0 pp, CI [16.2, 19.6], p = 5e-5); alpha = 1e-5 58.2 %; alpha = 0 67.2 %. Heat equation
-7.8 pp for auto (inside the -10 pp guard). Automatic vs alpha = 0: -1.3 pp (p = 0.13; case-level
sign test p = 0.033 favours alpha = 0). Default unchanged; report research/m8f/M8F_D_REPORT.md.

## 5. Verification
- Full suite at 53368d9ff4: 1253 passed, 1 skipped (sklearn), exit 0; quick 825; doc tests 19.
- E1 tests pass under the reference, Haswell and Sandybridge BLAS kernels.
- M6 negative controls 18/18 detected (one oracle given a rollout leg so it stays specific).
- Independent review: round 1 NOT VERIFIED (1 blocker, 2 major, minors), all fixed; re-review
  VERIFIED (no blocker/major); its minors fixed in 015f34eccc.
- Timing, E1 head vs M8f head, 5 paired rounds, isolated core: median ratios 0.71–1.04; none slower
  beyond noise (results/m8f/perf_e1).

## 6. Recorded for later
Q-PO-1 (research/HYPOTHESES.md): on x-only Lorenz, tuned delay models trail linear AR(8)
(relative error 0.98 vs 0.36). No new forecasting algorithm added.

## 7. Cost
Agents about 1.0 M tokens (Phase D, docs, review rounds); local CPU about 6 h (re-freeze rounds,
Full suites, Phase D, timing). $0, no GPU.
