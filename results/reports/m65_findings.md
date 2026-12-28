# M6.5 findings (development seeds only; preregistered; no default changed)

Runs (protocols frozen at 2baf2979, hashes in event E0399, before any measured run):
- M6.5a `m65a-selection-v1`: R20261228-020103 (480/480 cases, 0 failed) → results/reports/m65a_selection.{md,json}
- M6.5b `m65b-stability-v1`: R20261228-020108 (270/270, 0 failed) → results/reports/m65b_stability.{md,json}
- M6c replication `m6c-pilot-v1r-v1`: R20261228-020113 (180/180) → results/reports/m6c_replication_v1r.{md,json}
Final and hidden tiers untouched. Wall-time/cost figures were measured on a shared host under load
(load average up to ~55 while the three runs and two worktree test suites ran); they are indicative only.

## 1. M6.5a — why forecasting selection beat discovery selection

Preregistered primary contrasts (noisy cells 1/5/10 %; 18 cells; Holm over 8):

| id | contrast | estimate [95 % CI] | p (Holm) | result |
|---|---|---|---|---|
| C1 | F1 S4d (1-SE over 3 blocks) − S1 | +0.013 [−0.003, 0.028] | 0.24 | n.s. |
| C2 | F1 S5d (noise-floor SE) − S1 | −0.006 [−0.013, 0.000] | 0.24 | n.s. |
| C3 | F1 S2 (rollout, tolerance) − S1 | **+0.138** [0.115, 0.163] | 0.0004 | rejects |
| C4 | F1 S3d (min, no sparsity preference) − S1 | +0.058 [0.028, 0.087] | 0.034 | rejects |
| C5 | score S4d − S1 | +0.012 [−0.013, 0.038] | 0.38 | n.s. |
| C6 | score S2 − S1 | **−0.101** [−0.128, −0.074] | 0.0004 | rejects |
| C7 | F1 S7d (paired-difference SE) − S1 | **+0.144** [0.118, 0.169] | 0.0004 | rejects |
| C8 | score S7d − S1 | **−0.119** [−0.147, −0.093] | 0.0004 | rejects |

**Answer.** Both mechanisms contribute, and they interact through noise:
- **The rule matters.** With the derivative criterion, the production tolerance rule (5 % of a
  loss dominated by the noise of the reference derivative, then fewest terms) underfits under noise
  (S1: 3.6 active terms on average, F1 0.72). Rules whose margins scale with that same noise-
  dominated loss (1-SE over 3 blocks, noise-floor SE) do not help (C1, C2 ≈ 0, as the smoke run
  predicted). Removing the sparsity preference helps on F1 but overfits (S3d: 10.6 terms, clean F1
  0.96, clean exact −70 pp on some systems). Comparing candidates on *paired* per-sample
  differences, where the common noise cancels, removes most of the deficit (C7 +0.144 ≈ C3).
- **The objective matters too.** Under the tolerance, 1-SE and noise-floor rules the rollout
  criterion is far better than the derivative criterion (F1 gaps +0.12 to +0.15, score −0.09 to
  −0.12); under the min and paired rules the gap shrinks (F1 +0.035 and +0.031; score −0.033 and
  −0.009, the latter n.s.). The rollout error compounds model error over the horizon and is less
  dominated by observation noise than a derivative residual against a noisy reference.
- **Current discovery selection is worse than not tuning under noise:** untuned defaults S6 reach
  F1 0.83 vs S1 0.72 on the noisy cells (on clean cells S1 is exact, S6 is not: F1 0.85).
- **The pool is rarely the limit.** The evaluator-only oracle O-F1 reaches F1 0.996 (exact 0.956) on
  noisy cells; selection, not the candidate pool, loses most support — but at 10 % noise the pool
  holds no exact-support candidate in 20–30 % of cases (lorenz, duffing, rossler), so there part of
  the loss is the pool's (corrected; see m65_errata.md E3).

**Preregistered recommendation rule:** two rules qualify — **S2** (rollout criterion with the
tolerance rule for `objective="discovery"`) and **S7d** (derivative criterion with the paired-
difference SE rule). S4d, S5d (not significant) and S3d (clean F1 −0.041, clean exact drop 70 pp)
do not.

**Per-system check (descriptive, not preregistered):** S2 is at least as good as S1 on F1 in every
noisy cell; S7d is worse than S1 on the chaotic systems (lorenz 5 %: 0.79 vs 0.84; 10 %: 0.72 vs
0.77; rossler 5 %: 0.72 vs 0.82; 10 %: 0.70 vs 0.80) and better elsewhere. S7r (rollout + paired
rule; secondary) has the best pooled F1 (0.895 noisy, 0.921 all cells) and score, without the
large chaotic-system loss at 5 %/10 % noise (it loses a little F1 at 1 % noise on duffing, lorenz and
rossler; corrected, see m65_errata.md E2), but it was not a preregistered candidate and needs
confirmation.

**Recommendation for the user (class-3 decision):** adopt S2 for `objective="discovery"` (the
rollout criterion with the existing tolerance rule) — it qualified under the preregistered rule and
has no per-system F1 regression (its forecast score is slightly worse on rossler 10 %: 0.280 vs
0.272; corrected, see m65_errata.md E1); keep S7d/S7r as candidates for a future confirmatory study. Note that
S2 makes discovery and forecasting use the same criterion at short horizons; with the M6.5b
recommendation (long horizons for forecasting) the two objectives remain distinct.

## 2. M6.5b — forecast stability

| id | contrast | estimate [95 % CI] | p (Holm) | result |
|---|---|---|---|---|
| B1 | divergence rate HT long − short, lorenz x-only | **−0.133** [−0.219, −0.052] | 0.041 | rejects |
| B2 | score S long − short, chaotic full state | **−0.076** [−0.128, −0.033] | 0.002 | rejects |
| B3 | score direct − recursive, matched budgets | −0.029 [−0.168, 0.097] | 0.71 | n.s. |

- Clean x-only: tuned-history divergence 88 % → 47 % (lorenz) and 100 % → 13 % (rossler).
- Non-chaotic controls (preregistered condition): van_der_pol full improves or ties in every cell;
  oscillator x-only pooled score 0.251 → 0.239 (5 %: +1.4 %, within the 5 % margin). The
  recommendation condition of the preregistration (§6) is met.
- Cost: long horizons cost more validation rollouts (lorenz state tuning ≈ 14 s → 40 s; history
  tuning ≈ 5 s → 31 s, under load).
- History length is genuinely tuned (oscillator x-only always L ≥ 2; L varies by system and noise).
- Direct vs recursive is system dependent: direct is far better on the noisy x-only oscillator
  (0.024 vs 0.15 at 1 %), recursive far better on clean full-state lorenz (6e-5 vs 1.16); LinearAR
  beats both on the noisy oscillator. Direct forecasting stays experimental.

**Recommendation (class-3):** set the default validation rollout horizons for
`objective="forecasting"` and for history/context tuning to (100, 250, 500) steps (still truncated
to the validation length, as now). On the oscillator x-only control the validation block truncated
history tuning to horizon 100 in all cases, so the history/context part was not tested at 250/500 on
a non-chaotic system (see m65_errata.md E5).

## 3. M6.5c — correctness and replication
- ConstrainedSR3 blow-up rule: 3,726-fit grid, TP 612→1,188, FN 576→0, FP 213→0; other optimizers
  bitwise unchanged (research/m6_5/constraint_check.md). The rule missed collinear blow-ups found
  by the M7 review and was replaced (M7-R5; research/m6_5/constraint_check_v2.md).
- No clean states reach adapters under `observed_test` (leakage test; PDE path refuses
  `observed_test`). The M6c replication reproduces R20261227-230132 byte for byte in every
  prediction array except `pred_CXT` (the context-tuned history arm) in the x-only views (58/60
  cases), which changed because context tuning now tunes the history length (review M6-R3,
  Addendum B); the `m6c_json` records differ in wall-clock latencies and configuration metadata in
  every case (and in `arms/CXT/ok` in 6), so whole cases match only with those keys ignored (122/180;
  corrected, see m65_errata.md E4 and results/reports/m6c_v1r_compare*.json); primary M6c contrasts
  are identical (M6C_PROTOCOL.md Addendum D). With L tuned, that arm improves on the noisy x-only
  oscillator (1 %: 0.23 → 0.055) and worsens on clean x-only lorenz (0.63 → 1.50) — the same long-
  lag instability that M6.5b's long horizons reduce.
- Upstream BUG-0083 (WrappedOptimizer.predict) confirmed and registered.

_Errata (M7 review): corrections E1–E5 are listed in results/reports/m65_errata.md; the
original wording is quoted there._
