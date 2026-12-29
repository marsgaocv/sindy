# M8a report: 5 autonomous optimization attempts (continuous track)

Protocol: research/m8a/M8A_PROTOCOL.md (frozen 08:30, E0456) and addendum A (f957ffef0). Class 1 only,
$0 budget, subscription plus local compute. Parent of every attempt: M7 (`checkpoint/m7-frozen`,
a089e5cd); no wave-1 attempt was accepted. Dispositions: E0468–E0472. Final head:
`rsi/continuous` = M7 + M8a tooling + A5 (not pushed).

## 1. Attempts and outcomes

| # | Target | G1 tests/contract/API | G2 bitwise vs M7 v2 baselines | G3 | Decision |
|---|---|---|---|---|---|
| A1 | `select.tune` split (cc 82→32) | Full suite fails: negative-control anchor (m6) | 4540/4540 | perf neutral, memory pass | rejected (as submitted) |
| A2 | `_stlsq` 47→15, `SR3.fit` 22→8 | Full suite fails: 2 anchors (m4, replay) | 4540/4540 | perf neutral, memory pass | rejected (as submitted) |
| A3 | `model._fit_rows` 39→5, `forecast` 31→14, `_validate` dedup | Full suite fails: 2 anchors (m4, m5) | 4540/4540 | no slower, memory pass | rejected (as submitted) |
| A4 | A1+A2+A3 with 10 re-anchored negative controls | pass | 4540/4540 | complexity pass; **runtime protected fail** (pde_grid_X128 slower: 1.44, 1.37, 1.10, 1.01, 1.02) | rejected → `rsi/pareto` |
| A5 | polynomial library and finite-difference speed-up | pass | 4540/4540 | faster on declared derivative (0.385) and deg3 (0.940); no slower; memory pass; complexity protected OK | **accepted, merged** |

4540 = 2180 default + 2180 selected + 180 history cases, every adapter output array byte-identical,
with statuses equal. The A4 flag is likely host drift: the ratio decays across rounds, and A1–A3
alone measured 0.97–1.01 on that case. This was not tested, and the frozen rule was applied unchanged (H-M8a-4).

## Shipped package (core + compat)

| tree | sloc | logical | functions | cc_sum | cc_mean | cc_p90 | cc_max | funcs_cc_gt_10 | dup_exact_pct | dup_normalized_pct | import cycles |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M7 | 6474 | 5734 | 570 | 2832 | 4.97 | 11 | 82 | 63 | 2.66 | 7.79 | 2 |
| A1 | 6468 | 5764 | 591 | 2822 | 4.77 | 11 | 47 | 63 | 2.66 | 7.61 | 2 |
| A2 | 6467 | 5746 | 586 | 2825 | 4.82 | 11 | 82 | 62 | 2.54 | 7.46 | 2 |
| A3 | 6472 | 5747 | 583 | 2825 | 4.85 | 11 | 82 | 60 | 2.01 | 6.99 | 2 |
| A4 | 6459 | 5789 | 620 | 2808 | 4.53 | 10 | 32 | 59 | 1.89 | 6.47 | 2 |
| M8a head (=A5) | 6477 | 5736 | 571 | 2831 | 4.96 | 11 | 82 | 63 | 2.66 | 7.78 | 2 |

## Per module (core): SLOC / cc_sum / cc_max / dup_exact %

| module | M7 sloc/cc_sum/cc_max/dup% | A4 (rejected) | M8a head |
|---|---|---|---|
| `select.py` | 1060/462/82/0.0 | 1054/452/32/0.0 | 1060/462/82/0.0 |
| `optimizers.py` | 767/284/47/1.01 | 760/277/15/0.0 | 767/284/47/1.01 |
| `model.py` | 827/401/39/3.05 | 836/400/14/1.63 | 827/401/39/3.05 |
| `_validate.py` | 97/51/16/42.45 | 86/45/16/6.89 | 97/51/16/42.45 |
| `libraries.py` | 340/177/10/4.04 | 340/177/10/4.04 | 335/175/10/4.01 |
| `differentiation.py` | 193/74/11/0.0 | 193/74/11/0.0 | 201/75/11/0.0 |

## Paired timing (candidate/parent, parent = M7; 5 ABAB rounds, CPU 70)

| case | A1 | A2 | A3 | A4 | A5 = head | head peak RSS Δ (median kB) |
|---|---|---|---|---|---|---|
| derivative | 0.995 | 1.010 | 0.981 | 1.034 | 0.385 **F** | +108 |
| fit | 1.001 | 0.979 | 0.971 | 0.978 | 0.934 **F** | +276 |
| library_build | 0.997 | 1.005 | 0.995 | 0.991 | 0.738 | -492 |
| pde_grid_X128 | 1.009 | 1.009 | 0.968 | 1.101 **S** | 0.992 | +232 |
| pde_grid_X256 | 0.995 | 1.009 | 0.956 | 0.985 | 1.020 | +232 |
| pde_grid_X512 | 1.012 | 0.966 | 0.979 | 0.977 | 0.979 | +424 |
| pde_grid_X64 | 0.980 | 1.001 | 0.982 | 0.966 | 0.979 | +232 |
| predict_one | 0.999 | 1.026 | 0.999 | 1.002 | 0.810 **F** | +116 |
| rollout | 1.010 | 0.981 | 1.018 | 1.004 | 0.987 | +60 |
| solve | 1.018 | 1.003 | 0.988 | 1.014 | 1.010 | -16 |
| sweep_features_deg2 | 0.994 | 1.070 | 1.000 | 1.008 | 0.909 **F** | -32 |
| sweep_features_deg3 | 1.015 | 1.063 | 1.002 | 0.990 | 0.940 **F** | +76 |
| sweep_features_deg4 | 1.020 | 1.000 | 0.988 | 1.005 | 0.938 | +52 |
| sweep_features_deg5 | 0.990 | 1.025 | 0.943 **F** | 1.012 | 0.984 | -364 |
| sweep_length_T1000 | 1.003 | 1.066 | 0.918 | 0.950 | 0.878 **F** | -28 |
| sweep_length_T16000 | 0.996 | 1.043 | 1.001 | 0.962 | 0.930 | +276 |
| sweep_length_T4000 | 1.002 | 1.102 | 0.918 | 1.527 | 0.916 **F** | -28 |
| sweep_length_T64000 | 0.988 | 1.039 | 1.009 | 1.037 | 0.972 | -428 |
| sweep_state_dim_D12 | 0.982 | 1.039 | 0.995 | 0.999 | 0.983 | -224 |
| sweep_state_dim_D24 | 0.987 | 1.009 | 1.003 | 0.996 | 0.976 | +212 |
| sweep_state_dim_D48 | 1.007 | 1.002 | 1.005 | 1.003 | 0.990 | +288 |
| sweep_state_dim_D6 | 1.007 | 1.012 | 0.999 | 0.985 | 0.947 **F** | +172 |
| sweep_systems_B1 | 1.001 | 1.070 | 1.000 | 1.000 | 0.910 | +232 |
| sweep_systems_B16 | 0.992 | 1.025 | 0.971 | 0.999 | 0.890 | +232 |
| sweep_systems_B4 | 0.974 | 1.006 | 1.001 | 0.975 | 0.886 | +232 |
| sweep_systems_B64 | 1.003 | 1.013 | 0.992 | 0.986 | 0.881 **F** | +232 |
| tuning_grid | 1.001 | 1.042 | 0.999 | 0.992 | 0.862 **F** | -20 |
| tuning_native | 1.007 | 1.012 | 1.003 | 1.005 | 0.976 | -60 |

**F** = the tool's `faster` (all rounds < 1, median ≤ 0.95); **S** = `slower`. Peak RSS in these
cases is about 82–90 MB; every delta is below 0.6 %, and no case meets the memory-regression rule in any attempt.

## Scientific accuracy and regression
- Every attempt is bitwise identical to the frozen M7 v2 development baselines on all 4540 cases (G2).
- The public `sindy.fit` coefficients at the head equal M7 byte for byte for float64, float32 and int64 input
  (A5's dtype caveat applies only to internal callers; inputs are cast before they reach the changed code).
- Final head (0f09facb4 + records): Full suite 1113 passed, 1 skipped (sklearn, as at M7); `./h ci` PASS; `./h validate` 0 problems; trajectory snapshot recorded (results/trajectory/m8a.jsonl).
- Sealed data was not touched: no `purpose: test` protocol was run, and the private directory was never read.

## Cost and usage
- Implementer subagents: 762,887 tokens, 282 tool uses, 1.92 h of agent wall time (results/m8a/costs.jsonl).
- Lead session tokens and the subscription quota cannot be observed from inside the session.
- Lead-side evaluations: 5 × about 63 min of local CPU (Full suite, three baselines, paired timing).
- Campaign wall clock: 08:30–16:05 (about 7.6 h), including about 1 h 45 min idle after a stalled
  evaluation chain (F-0023).
- Monetary cost: $0. No paid API calls, cloud jobs or GPUs.
