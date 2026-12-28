# Errata to `m65_findings.md` (M7 review M7-R13, M7-R14, M7-R17)

`m65_findings.md` was written on 2026-12-28 from runs R20261228-020103 (M6.5a), R20261228-020108
(M6.5b) and R20261228-020113 (M6c replication). The independent M7 review
(`research/upstream/reviews/M7.md`) found five statements that are stronger than the data. Each
entry quotes the original text, then gives the correction and the evidence. The findings file now
carries the corrected wording with a pointer here. None of these corrections changes a
preregistered result, a primary contrast or the recommendation rule's outcome.

Numbers are per-cell means over the 20 development seeds, read from
`results/reports/m65a_selection.json` (`cells_detail`), unless stated otherwise.

## E1. S2 "has no per-system regression" (M7-R13)

Original (§1, recommendation): "adopt S2 for `objective="discovery"` (…) — it qualified under
the preregistered rule and has no per-system regression".

Correction: S2 has no per-system regression **on F1**: S2 ≥ S1 in all 18 noisy cells. On the
forecast score (lower is better) S2 is worse than S1 in one noisy cell, rossler 10 %
(0.280 vs 0.272). It is at least as good in the other 17 noisy cells. The recommendation stands.
The "no regression" statement is limited to F1.

## E2. S7r "without the chaotic-system loss" (M7-R13)

Original (§1, per-system check): "S7r (rollout + paired rule; secondary) has the best pooled F1
(0.895 noisy, 0.921 all cells) and score, without the chaotic-system loss".

Correction: S7r does not show S7d's large losses on the chaotic systems at 5 % and 10 % noise.
But its F1 is below S1 in three 1 % cells:

| cell | S7r F1 | S1 F1 |
|---|---|---|
| lorenz 1 % | 0.977 | 0.988 |
| rossler 1 % | 0.968 | 1.000 |
| duffing 1 % | 0.958 | 0.962 |

The losses are small, but they are not zero.

## E3. "The pool is not the limit" (M7-R13)

Original (§1): "**The pool is not the limit.** The evaluator-only oracle O-F1 reaches F1 0.996
(exact 0.956) on noisy cells; selection, not the candidate pool, loses support."

Correction: right in aggregate, but not in every cell. At 10 % noise the candidate pool contains
no exact-support model in 20–30 % of cases (`pool_has_exact_rate`):

| cell | pool has an exact candidate | cases without one |
|---|---|---|
| lorenz 10 % | 0.70 | 30 % |
| duffing 10 % | 0.75 | 25 % |
| rossler 10 % | 0.80 | 20 % |
| duffing 5 % | 0.95 | 5 % |

Every other noisy cell has rate 1.00. The 4.4 % of noisy cases that O-F1 does not recover exactly
(exact 0.956) are exactly these pool limits. So at 10 % noise, part of the loss of exact recovery
comes from the pool, not from selection.

## E4. The M6c replication "bitwise identical (…) in every saved array" (M7-R14)

Original (§3): "The M6c replication is bitwise identical to R20261227-230132 in every saved array
except the context-tuned history arm in the x-only views (58/60 cases), which changed because
context tuning now tunes the history length (review M6-R3, Addendum B); primary M6c contrasts are
identical (M6C_PROTOCOL.md Addendum D)."

Correction. Comparison of R20261227-230132 and R20261228-020113 (180 cases each, 3,900 arrays)
with `sindy-bench/tools/compare_runs.py --inputs`, run read-only on the run directories:

- **What matches exactly:** every numeric prediction array `pred_*` in all 180 cases, except
  `pred_CXT` (the context-tuned history arm) in 58 of the 60 partial-observation (x-only) cases.
  The common evaluator inputs (`fit.npz`, `query.npz`) match too; v1r lacks `x_query` and `x0` by
  design (Addendum A).
- **What does not match:** the `m6c_json` record differs in **every** case. With the documented
  default ignore list (`timings` only), **0 of 180** cases match
  (`results/reports/m6c_v1r_compare.json`). The differences are:
  - wall-clock fields outside `timings`: `arms/*/latency[]`, `arms/*/tune_wall_s` and
    `arms/HT/report/wall_time`;
  - the configuration echo `settings`: the pool split settings are recorded as `None` in v1r
    (120 cases), and the HT report no longer carries `lags`/`lags_chosen` (60 cases);
  - `arms/CXT/ok[]` in 6 cases.
- **With the metadata keys ignored** (`--ignore-metadata`, which adds `latency`, `tune_wall_s`,
  `wall_time` and `settings`), **122 of 180** cases match
  (`results/reports/m6c_v1r_compare_ignore_metadata.json`). The 58 others (x-only: oscillator 30, lorenz 28) differ only in
  `pred_CXT`, and 6 of them also in `arms/CXT/ok[]`. All differences are in the context-tuned arm,
  as the original text said.

So the scientific claim (every numeric output identical except the CXT arm) holds. The literal
claim ("every saved array") does not, and the reproduction needed ignore keys that were not
documented then. They are now documented in `compare_runs.py`, and the comparison record that
Addendum D and `research/m6_5/evaluator_leakage.md` promised is committed (both JSON files above).
The primary contrasts P1, P2, P3a and P3b are identical to `m6c_pilot.md` (independent review,
M7.md §A).

## E5. Long-horizon recommendation not tested at those horizons on its non-chaotic control (M7-R17)

Original (§2, recommendation): "set the default validation rollout horizons for
`objective="forecasting"` and for history/context tuning to (100, 250, 500) steps (still truncated
to the validation length, as now)". Also §2: "oscillator x-only pooled score 0.251 → 0.239
(5 %: +1.4 %, within the 5 % margin). The recommendation condition of the preregistration (§6)
is met."

Correction: for **history/context tuning**, the preregistered non-chaotic control (oscillator
x-only) never ran at the recommended horizons. Its validation block is too short, so `HT_long`
used `horizons_used = [100]` in all 45 oscillator cases (the short arm used [10, 25, 50]). The
truncation was disclosed in `M65B_PROTOCOL.md` §3, but not beside the recommendation. The
"does not worsen by more than 5 %" condition was therefore checked at horizon 100 only, not at
(100, 250, 500). For state tuning, the van der Pol control is unaffected. The recommendation for
history/context tuning should be read as untested at 250 and 500 steps on a non-chaotic system.
Confirming it needs a control with a validation block of at least 500 steps.

## E6 (added at the M7 v2 freeze, D-0031; review M7-R6/R15)

M6.5b normalised forecast errors by the training-segment scale, which is inflated on Lorenz seeds
whose short training trajectory stays on one lobe (3 of 15 seeds), and its "divergence" is the
error-cap event, not a non-finite blow-up. The study is not rescored (SINDy-Bench v2 §9 V2-3).
The independent reviewer's recount using non-finite failures only gives the same B1 estimate
(−0.133); the B1/B2 conclusions are unchanged, but absolute divergence rates on those seeds should
be read as cap exceedances.
