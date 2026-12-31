# Errata to SINDY_BENCH_PROTOCOL_v2_AMENDMENT_E1.md (re-review minors m2/nit, 2026-12-31)

The amendment is hashed in `research/bench/FREEZE_MANIFEST_v3.json` and is kept unchanged. These
clarifications describe the code that produced the frozen runs (53368d9ff4); they change no rule.

1. **Horizon reduction (exact rule).** A default forecasting horizon h is kept only if
   h <= (validation length) - 1 - n_origins, with n_origins = 20 (that is, at least 21 possible
   rollout origins). If none is kept, 10, 25 and 50 steps are used. The amendment's wording
   ("leaves fewer than 20 rollout origins") is looser by one sample.
2. **Context arms unchanged.** The "Unchanged" list also covers v1 context tuning: history arms
   CB0, CB1, CX0 and CXT keep 10/25/50 steps (`sindy.select.tune_context`), and their records are
   identical to M7 apart from timing (`results/m8f/e1_freeze_r3/diff_history.json`). "Forecasting
   cases: 100/250/500" applies to the `selected` protocol and the SD/SF history arms only.
