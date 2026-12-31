# SINDy-Bench protocol v2 — amendment E1 (D-0046, 2026-12-30)

The frozen protocol (`SINDY_BENCH_PROTOCOL.md`, `SINDY_BENCH_PROTOCOL_v2.md`) stays unchanged as
the M7 record. This amendment supersedes, for the development baselines listed in
`research/bench/FREEZE_MANIFEST_v3.json` and for any later evaluation built on them, the
definition of the validation-selected ("selected") setting and of the tuned arms of the history
setting:

- **Discovery cases:** candidates are scored by validation simulation (rollout) error over 10, 25
  and 50 steps (previously the validation derivative error, protocol v1 §1 Q-lines 39–40 and §4).
- **Forecasting cases:** rollout error over 100, 250 and 500 steps (previously 10, 25, 50); a
  horizon that leaves fewer than 20 rollout origins in a validation unit is dropped, and if none
  remains 10, 25 and 50 are used.
- **Unchanged:** the search space, budget, selection rules (1-SE / 5 % tolerance), refit, data,
  seeds, cases, scoring, failure policy and statistics; the untuned default setting (verified
  bitwise identical to M7); the PySINDy reference setting; delay-model tuning (history arms H0,
  HT, DF and the persistence / LinearAR controls).
- **Baselines:** `selected` and `history` are re-run under protocols
  `experiments/m8f-e1-baseline-{selected,history}-v1.yaml`; `default` and `reference` remain the M7
  runs. The M7 runs and manifests v1/v2 are kept unchanged as historical evidence.
