# M7 development baselines under frozen SINDy-Bench protocol v2

Frozen protocols `experiments/m7-baseline-{default,selected,reference,history}-v2.yaml`
(manifest `research/bench/FREEZE_MANIFEST_v2.json`, commit 92429efb, event E0440). Development
seeds 7001–7005 only; final and hidden tiers sealed and untouched. Analysis:
`sindy-bench/tools/bench_analysis_v2.py` → `results/reports/m7_baseline_v2_analysis.json`
(PYTHONHASHSEED=0). These are **development baselines, not confirmatory results**: the
"primary" contrasts below are the frozen analysis applied to development data, reported so that
M8/M9 can compare against them; they are not claims about the final tier.

## 1. Coverage: every declared development case has a record

| Setting | Run | Declared | Completed | Declared unsupported | Failed (timeout) |
|---|---|---|---|---|---|
| default | R20261228-044147-…-eb38 | 2,180 | 2,180 | 0 | 0 |
| selected | R20261228-044154-…-f4e7 | 2,180 | 1,780 | 400 (PDE and map rows, catalog `support.selected`) | 0 |
| reference (PySINDy 2.1.0) | R20261228-044200-…-2d79 | 2,180 | 2,068 | 100 (lambda_omega, shared_support) | 12 |
| history (m6c_pilot arms H0/HT/CX0/CXT) | R20261228-044203-…-d9e9 | 180 | 180 | 0 | 0 |

The 12 reference failures are genuine CPU-budget overruns (900 s CPU, CPU/wall ≈ 0.999; none
flagged `host_induced_suspect`): lorenz96 6, pendulum 4, cubic_oscillator 2. They are charged as
failures over all eligible cases (primary) per the failure policy.

## 2. Code freeze check (v1 → v2)

Adapter outputs of every case that completed in both the v1 baselines (591d6604, code at the v1
freeze) and the v2 baselines (code at the v2 freeze, after the M7-R5 and MOD-09 changes) are
bitwise identical (`sindy-bench/tools/compare_runs.py --ignore-metadata`; JSONs in
`results/reports/m7_v1_v2_compare/`): default 2,176/2,176, selected 2,180/2,180, history
180/180, reference 694/694 overlapping. The non-matching cases are exactly the 4 default v1
timeouts (completed under v2's exclusive cores) and the v1 reference cases that timed out or were
never run because the v1 run was interrupted.

## 3. Frozen primary contrasts on development data (Holm over P1–P4)

Score = forecast error (lower is better). Units: clusters = system × seed.

| ID | Contrast | Slice | n (clusters) | Estimate | 95 % CI | p | Holm p |
|---|---|---|---|---|---|---|---|
| P1 | score: selected - default | core-correct / forecasting | 300 (75) | -0.195 | [-0.366, -0.054] | 0.0388 | 0.0825 |
| P2 | support_f1: selected - default | core-correct / discovery | 300 (75) | -0.050 | [-0.087, -0.015] | 0.0275 | 0.0825 |
| P3 | support_f1: default - reference | core-correct / discovery | 320 (80) | +0.001 | [+0.000, +0.003] | 0.2505 | 0.2505 |
| P4 | score: default - reference | core-correct / forecasting | 320 (80) | -0.097 | [-0.153, -0.052] | 0.0001 | 0.0004 |

Reading (development only): after Holm correction only P4 is significant: our default forecasts
with lower error than the PySINDy reference (P4; integrator and failure-handling differences, see
m7_matched_comparison.md). P3 shows no discovery difference, as expected for matched STLSQ. P1
(selected forecasts better) and P2 (the current discovery rule lowers support F1 on core-correct
libraries) point in the directions M6.5 found, but neither is significant after Holm (0.083). The
P2 direction matches the underfitting M6.5a diagnosed (D-0030 recommends the rollout criterion;
O-1 is the user's decision).

## 4. Panel-level aggregates (bench-v2; failure rates over all eligible instances)

`forecast_failure_rate` is the primary failure rate (non-finite or failed forecasts over all
eligible instances); `forecast_cap_rate` is the separate error-cap event (M7-R15).

| condition | metric | default | selected | reference | history-default | history-selected |
|---|---|---|---|---|---|---|
| coarse-x2 | discovery/support_f1 | 0.843 | 0.916 | 0.843 | — | — |
| coarse-x2 | discovery/exact_recovery | 0.463 | 0.725 | 0.463 | — | — |
| coarse-x2 | forecasting/score | 0.557 | 0.131 | 0.557 | — | — |
| coarse-x2 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| coarse-x2 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| coarse-x4 | discovery/support_f1 | 0.842 | 0.879 | 0.842 | — | — |
| coarse-x4 | discovery/exact_recovery | 0.400 | 0.562 | 0.400 | — | — |
| coarse-x4 | forecasting/score | 0.573 | 0.131 | 0.573 | — | — |
| coarse-x4 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| coarse-x4 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| core-correct | discovery/support_f1 | 0.870 | 0.802 | 0.869 | — | — |
| core-correct | discovery/exact_recovery | 0.520 | 0.564 | 0.520 | — | — |
| core-correct | forecasting/score | 0.614 | 0.360 | 0.711 | — | — |
| core-correct | forecasting/forecast_failure_rate | 0.028 | 0.005 | 0.027 | — | — |
| core-correct | forecasting/forecast_cap_rate | 0.004 | 0.013 | 0.006 | — | — |
| core-missing | discovery/support_f1 | 0.514 | 0.454 | 0.514 | — | — |
| core-missing | discovery/exact_recovery | 0.000 | 0.000 | 0.000 | — | — |
| core-missing | forecasting/score | 1.232 | 1.264 | 1.338 | — | — |
| core-missing | forecasting/forecast_failure_rate | 0.023 | 0.048 | 0.023 | — | — |
| core-missing | forecasting/forecast_cap_rate | 0.078 | 0.031 | 0.078 | — | — |
| ctx-f0.3 | forecasting/score | — | — | — | 0.755 | 0.325 |
| ctx-f0.3 | forecasting/forecast_failure_rate | — | — | — | 0.133 | 0.033 |
| ctx-f0.3 | forecasting/forecast_cap_rate | — | — | — | 0.000 | 0.008 |
| ctx-f0.6 | forecasting/score | — | — | — | 0.163 | 0.118 |
| ctx-f0.6 | forecasting/forecast_failure_rate | — | — | — | 0.017 | 0.017 |
| ctx-f0.6 | forecasting/forecast_cap_rate | — | — | — | 0.000 | 0.008 |
| hist-x0 | forecasting/score | — | — | — | 0.436 | 0.651 |
| hist-x0 | forecasting/forecast_failure_rate | — | — | — | 0.000 | 0.081 |
| hist-x0 | forecasting/forecast_cap_rate | — | — | — | 0.000 | 0.002 |
| ic-lowE | discovery/support_f1 | 1.000 | 1.000 | 1.000 | — | — |
| ic-lowE | discovery/exact_recovery | 1.000 | 1.000 | 1.000 | — | — |
| ic-lowE | forecasting/score | 0.052 | 0.025 | 0.052 | — | — |
| ic-lowE | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| ic-lowE | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| ntrain-2 | discovery/support_f1 | 0.866 | 0.886 | 0.866 | — | — |
| ntrain-2 | discovery/exact_recovery | 0.483 | 0.467 | 0.483 | — | — |
| ntrain-2 | forecasting/score | 0.694 | 0.546 | 0.694 | — | — |
| ntrain-2 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| ntrain-2 | forecasting/forecast_cap_rate | 0.000 | 0.033 | 0.000 | — | — |
| ntrain-4 | discovery/support_f1 | 0.887 | 0.888 | 0.887 | — | — |
| ntrain-4 | discovery/exact_recovery | 0.533 | 0.567 | 0.533 | — | — |
| ntrain-4 | forecasting/score | 0.707 | 0.332 | 0.707 | — | — |
| ntrain-4 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| ntrain-4 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| pde-space2 | discovery/support_f1 | 0.661 | — | 0.661 | — | — |
| pde-space2 | discovery/exact_recovery | 0.200 | — | 0.200 | — | — |
| pde-strong-correct | discovery/support_f1 | 0.649 | — | 0.457 | — | — |
| pde-strong-correct | discovery/exact_recovery | 0.175 | — | 0.100 | — | — |
| pde-strong-correct-independent | discovery/support_f1 | 0.472 | — | 0.472 | — | — |
| pde-strong-correct-independent | discovery/exact_recovery | 0.183 | — | 0.183 | — | — |
| pde-strong-correct-shared_support | discovery/support_f1 | 0.491 | — | — | — | — |
| pde-strong-correct-shared_support | discovery/exact_recovery | 0.250 | — | — | — | — |
| pde-strong-missing | discovery/support_f1 | 0.269 | — | 0.342 | — | — |
| pde-strong-missing | discovery/exact_recovery | 0.000 | — | 0.000 | — | — |
| pde-time2 | discovery/support_f1 | 0.545 | — | 0.545 | — | — |
| pde-time2 | discovery/exact_recovery | 0.250 | — | 0.250 | — | — |
| pde-weak-correct | discovery/support_f1 | 0.617 | — | 0.360 | — | — |
| pde-weak-correct | discovery/exact_recovery | 0.000 | — | 0.000 | — | — |
| pde-weak-correct-independent | discovery/support_f1 | 0.620 | — | 0.601 | — | — |
| pde-weak-correct-independent | discovery/exact_recovery | 0.100 | — | 0.000 | — | — |
| pde-weak-correct-shared_support | discovery/support_f1 | 0.719 | — | — | — | — |
| pde-weak-correct-shared_support | discovery/exact_recovery | 0.050 | — | — | — | — |
| shift-F10 | discovery/support_f1 | 1.000 | 0.998 | 1.000 | — | — |
| shift-F10 | discovery/exact_recovery | 1.000 | 0.900 | 1.000 | — | — |
| shift-F10 | forecasting/score | 0.437 | 0.365 | 0.437 | — | — |
| shift-F10 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-F10 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-delta0.1 | discovery/support_f1 | 0.922 | 0.944 | 0.922 | — | — |
| shift-delta0.1 | discovery/exact_recovery | 0.300 | 0.500 | 0.300 | — | — |
| shift-delta0.1 | forecasting/score | 0.191 | 0.132 | 0.191 | — | — |
| shift-delta0.1 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-delta0.1 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-harmonic | discovery/support_f1 | 0.957 | 0.900 | 0.957 | — | — |
| shift-harmonic | discovery/exact_recovery | 0.900 | 0.900 | 0.900 | — | — |
| shift-harmonic | forecasting/score | 0.027 | 0.018 | 0.027 | — | — |
| shift-harmonic | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-harmonic | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-rho35 | discovery/support_f1 | 0.918 | 0.969 | 0.918 | — | — |
| shift-rho35 | discovery/exact_recovery | 0.500 | 0.600 | 0.500 | — | — |
| shift-rho35 | forecasting/score | 0.438 | 0.429 | 0.438 | — | — |
| shift-rho35 | forecasting/forecast_failure_rate | 0.000 | 0.000 | 0.000 | — | — |
| shift-rho35 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |
| short-f0.25 | discovery/support_f1 | 0.739 | 0.784 | 0.722 | — | — |
| short-f0.25 | discovery/exact_recovery | 0.250 | 0.600 | 0.250 | — | — |
| short-f0.25 | forecasting/score | 1.255 | 0.304 | 1.710 | — | — |
| short-f0.25 | forecasting/forecast_failure_rate | 0.081 | 0.013 | 0.087 | — | — |
| short-f0.25 | forecasting/forecast_cap_rate | 0.025 | 0.000 | 0.025 | — | — |
| short-f0.5 | discovery/support_f1 | 0.833 | 0.838 | 0.833 | — | — |
| short-f0.5 | discovery/exact_recovery | 0.450 | 0.675 | 0.450 | — | — |
| short-f0.5 | forecasting/score | 0.587 | 0.229 | 0.612 | — | — |
| short-f0.5 | forecasting/forecast_failure_rate | 0.006 | 0.006 | 0.006 | — | — |
| short-f0.5 | forecasting/forecast_cap_rate | 0.000 | 0.000 | 0.000 | — | — |

## 5. Limitations

- One host (shared); v2 exclusive cores and CPU budgets remove the v1 core stacking, but
  memory-bandwidth contention from other users is not controlled.
- The reference-scale table uses a 256-trajectory ensemble from reserved seed 9999; symmetric
  Lorenz-96 channels still differ by up to 2 %.
- The default and selected settings are the *current* production defaults (O-1 pending); an
  approved M6.5 change requires the M7.1 re-freeze of the selected and history settings.
