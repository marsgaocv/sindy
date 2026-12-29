# Lead line-by-line review of A4's re-anchored negative controls (Addendum A rule)

Diff reviewed: `git diff df205feac 8f201ed0c -- sindy-bench/tools sindy-bench/replay` (A4 worktree).
10 specs changed; set, count (15/28/18/5), indices, oracles, tolerances and assertions unchanged.

| Control | Verdict |
|---|---|
| replay `stlsq-threshold-x2` | same defect (threshold doubled in the per-problem keep test), new `_StlsqProblem` field names |
| m4 `group-rule-max`, `group-rule-mean` | same defect (group magnitude rule RMS → max / mean), renamed loop variables |
| m4 `batch-nan-unmasked` | same defect (NaN-row masking bypassed: always evaluate features on all rows) |
| m5 `ensemble-pooled-rows` | same defect (block fit disabled → pooled rows); `self.optimizer` now bound to `opt` |
| m6 `leak-pool-thresholds-train-valid` | same defect (pool grid computed on train + validation rows); kwargs now in `pool_kw` |
| m6 `leak-purge-zero` | same defect (purge = 0); the M7 continuation's lag term was always 0 because `tune` refuses lags |
| m6 `refit-reads-gap` | same defect (refit on one merged segment reading the purge gap); patched at the `refit=True` return only, not the shared helper, so the mutant is not wider than M7's |
| m6 `rollout-failure-charged-zero` | same values (failed members charged 0, others capped); patched at the `_unit_scores` call site so `_tune_map` scoring is not also broken |
| m6 `refit-training-only` | same defect (refit=True uses the training block only), same location rule as above |

Accepted for gate evaluation. Detection evidence: results/m8a/A4/reanchor.md (agent) — to be
confirmed by the lead's own Full suite in G1.
