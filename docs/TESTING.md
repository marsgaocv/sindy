# Test suites

Three suites, selected by pytest markers (`pytest.ini`) in `harness/cli.py` (`cmd_test`).
MASTER_PLAN §8.2 sets the budgets: Quick < 1 min, Standard < 30 min, Full hours.

| suite | command | marker expression | tests | measured wall |
|---|---|---|---|---|
| Quick | `./h test --suite quick` (also the test step of `./h ci` and of CI) | `not standard and not slow and not reference` | 798 | 40.1 s |
| Standard | `./h test --suite standard` | `not slow and not reference` | 824 | 115.6 s |
| Full | `./h test --suite full` | none (every test) | 830 | 405.8 s |

Tests = collected (passed + skipped). Measured at commit 358fb275 on 2026-12-27, sequentially, on a clean tree (junit records in
`results/tests/`, events `test_start`/`test_end` in `research/EXPERIMENT_LOG.jsonl`). Each run also
has 1 skip (`tests/sindy/test_m4_fixes.py:313` needs scikit-learn, absent from `sindy-dev`).
`./h ci` took 106.6 s in total: `./h validate` (67 run journals) takes about 80 s of that, the quick
suite the rest.

Hardware: 80 logical CPUs (`nproc`), Intel(R) Xeon(R) Gold 6230 CPU @ 2.10GHz, 1 TB RAM, shared
machine (load average about 10 during the measurement). Software: Python 3.11.13, NumPy 2.4.6,
SciPy 1.17.1 (`sindy-dev`). Pytest runs in one process (no xdist).

## Markers

| marker | meaning | in Quick | in Standard | in Full |
|---|---|---|---|---|
| (none) | package, bench, harness and upstream-inventory unit tests | yes | yes | yes |
| `standard` | slower unit tests that Quick leaves out | no | yes | yes |
| `slow` | long end-to-end checks | no | no | yes |
| `reference` | needs the `sindy-ref` environment through a subprocess | no | no | yes |

Tests that need an environment that is absent (for example on a CI runner) skip with a reason.

## What each suite covers

**Quick** (< 1 min): every package test except the few below. That includes the import and
dependency contracts (`tests/sindy/test_contracts.py`), representative ODE fits, forecasts and
round trips (`test_model.py`, `test_m4_*`), tiny PDE strong and weak fits (`test_m5b_*`), the
compatibility layer, the harness isolation essentials (`tests/harness/test_isolation.py`; runner
tests for success, visible failures, refusal of spoofed results and code edits, bad protocols
and oversubscription), the differential framework and the most recently changed paths (for M6d
`tests/sindy/test_m6d_numerics.py`).

**Standard** adds the tests marked `standard`, which take 1–10 s each:
- harness runner kill, interrupt and resume (`test_hard_kill_then_resume_no_double_counting`,
  `test_sigint_graceful_interrupt_then_resume`, `test_concurrent_resumes_are_serialized`);
- tamper, quarantine and verdict checks (`test_tampered_result_is_not_reused`,
  `test_tampered_config_refused`, `test_quarantine_is_recorded_and_honoured`,
  `test_verdict_checks_preregistered_predicate`, `test_spoofed_case_file_is_not_counted`,
  `test_non_utf8_stderr_crash_is_recorded`);
- `test_burgers_resolution_refinement` (bench isolation splits);
- `test_control_forecast_interpolation_kinds_and_no_extrapolation`;
- `test_m1_batch_member_isolation_any_library`;
- `test_comparator_detects_injections` (differential self-test);
- the executable tutorials (`tests/docs/test_tutorials.py::test_tutorial_runs`, one subprocess per
  `docs/tutorials/*.py`, about 20 s in total); the index check
  `test_tutorial_index_is_complete` stays in Quick.

**Full** adds the tests marked `slow` and `reference`:
- `slow`: the M4 and M5 negative controls (`tests/bench/test_negative_controls_m4.py`,
  `test_negative_controls_m5.py`: the independent oracles pass and every injected defect is
  detected), and an upstream replay smoke (`tests/bench/test_full_suite_checks.py::
  test_replay_smoke_with_negative_control`: `test_optimizers.py` replayed on the candidate and on
  a broken copy; the wrapped-optimizer tests pass and the broken copy loses passes; needs
  `sindy-replay`);
- `reference`: `test_reference_lorenz_stlsq_matches_pysindy_through_adapters`. It fits the same
  Lorenz data through `sindy-bench/adapters/pysindy_ref.py` (PySINDy 2.1.0, `sindy-ref`) and
  `sindy_candidate.py`, and requires the same terms and support, with coefficients and
  derivative predictions within 1e-9 relative.

The complete upstream replay (`sindy-bench/replay/run_replay.py`, about 16 s on 8 workers) and the
preregistered differential reruns (`./h diff`) are milestone evidence. They run through `./h`
and their own records, not through pytest.

## Adding tests

A new test lands in Quick by default. Mark it `@pytest.mark.standard` if it takes more than about
a second and Quick already covers its path; `@pytest.mark.slow` if it is a long end-to-end check;
`@pytest.mark.reference` if it needs `sindy-ref`. Keep Quick under 60 s on this machine: measure
with `pytest --durations=0` and the `./h test` wall time.

Measured again on the integrated M6 tree after merging the tutorials and the M6 negative controls
(2026-12-27, host shared with no other job of this project): Quick 797 passed + 1 skipped in
40.1 s; Standard 823 + 1 in 115.6 s; Full 829 + 1 in 405.8 s. Full now includes the M6 negative
controls (`tests/bench/test_negative_controls_m6.py`, about 4 min). The skip is the sklearn-only
compat test, which passes in `sindy-replay`.

