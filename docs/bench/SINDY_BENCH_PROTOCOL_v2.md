# SINDy-Bench protocol v2: changes from v1

**Status: FROZEN at M7 (2026-12-28, D-0031 (3); manifest `research/bench/FREEZE_MANIFEST_v2.json`).** Resolutions of the open items are in §9; the draft text above them is unchanged. This document lists only what changes from the
frozen protocol v1 (`docs/bench/SINDY_BENCH_PROTOCOL.md`) and why. Each change cites the
finding of the independent M7 review (`research/upstream/reviews/M7.md`, commit 9763efe0) that it
fixes. v1, its freeze manifest and its runs stay frozen as historical evidence. Nothing here
rescores a v1 result silently. Rescored values are new records under bench-v2, and the v1 values
stay beside them.

## 0. What stays the same

v2 changes no development data, seed, case row, library role or method setting:

- the panel (systems, families, conditions, noise levels, library roles);
- the case catalog `research/bench/case_catalog_v1.jsonl`, reused as-is (same rows, same harness
  case ids);
- seeds 7001–7005, the settings (default, selected, reference, history), search spaces and
  budgets in fits;
- the generator `gen-v1` and the data hashes;
- CAP = 10, VPT threshold 0.5, the horizons, the aggregation order and the analysis statistics.

Each v2 protocol `experiments/m7-*-v2.yaml` is generated from its v1 protocol by
`sindy-bench/tools/protocols_v2.py`. The input is `research/bench/panel_spec_v2.yaml`. The
generator changes only five things:

- the id (`-v2`);
- `frozen: false`;
- the wording of `description`, `scoring_version` and `failure_handling`;
- one opt-in case parameter, `bench_v2`:
  `{version: bench-v2, worker_isolation: true, timeout_rule: cpu, wall_backstop_factor: 3}`.

`tests/bench/test_bench_v2.py` checks three things:

- the v1 and v2 protocols differ only in these keys;
- they expand to the same case ids;
- with `bench_v2` removed, every v2 case equals its v1 case.

The evaluator strips `bench_v2` and calls the unchanged v1 `evaluate.prepare`. So the data, the
adapter inputs (fit.npz, query.npz), the truth and the test targets are byte-identical to v1.

| artefact | v2 path |
|---|---|
| delta spec (input of the protocol generator) | `research/bench/panel_spec_v2.yaml` |
| draft protocols | `experiments/m7-baseline-{default,selected,reference,history}-v2.yaml`, `experiments/m7-bench-{quick,standard-default,standard-selected}-v2.yaml` |
| reference scale | `sindy-bench/sindy_bench/refscale.py` (`refscale-v2`), table `research/bench/reference_scales_v2.json` |
| per-case metrics | `sindy-bench/sindy_bench/bench2.py` (`bench-v2`), evaluator `sindy_bench/evaluate_v2.py` |
| runner rules | `harness/case_v2.py` (+ opt-in hooks in `harness/runs.py`, `harness/sandbox.py`, `harness/bench_bridge.py`) |
| analysis | `sindy-bench/tools/bench_analysis_v2.py` (`bench-analysis-v2`) |
| rescoring of v1 artefacts | `sindy-bench/tools/rescore.py` |
| tests | `tests/bench/test_bench_v2.py`, `tests/harness/test_bench_v2_runner.py`, `tests/bench/test_bench_freeze.py` |

The following v1 files stay byte-identical:

- `evaluate.py`, `bench.py`, `metrics.py`, `systems.py`, `panel.py`;
- every adapter;
- `bench_analysis.py`, `case_catalog.py`;
- every v1 protocol, the catalog and the v1 protocol document.

v2 edits three frozen-manifest runner files: `runs.py`, `sandbox.py` and `bench_bridge.py`.
Each edit is additive and active only for cases with `bench_v2`, so the v1 code path is
unchanged. The edits are declared with reasons in `panel_spec_v2.yaml` under
`changed_frozen_files`. `test_bench_freeze.py` accepts a difference from the v1 manifest only
for a declared runner file, and only if that file's blob at the manifest commit still matches
the manifest hash. v1 runs keep their recorded commit.

## 1. Forecast normalisation: a seed-independent reference scale (M7-R6)

**v1 (§6.2).** v1 divides forecast errors by `s` = the per-channel std of the case's own clean
training data. This also scales the VPT threshold (0.5) and CAP (10). A single short training
trajectory gives a poor estimate of that scale. For Lorenz seeds 7001 and 7003 the training
trajectory stays on one lobe, and the scale comes out 2.2–4.7× smaller than the attractor std.
Every Lorenz error on those seeds is inflated by the same factor, and persistence gets counted
as "diverged".

**v2.** v2 uses the same formula (`systems.channel_scale`: pooled per-channel std; a constant
channel uses max(|mean|, 1)), but applies it to a large reference ensemble that does not depend
on the case seed:

- **Ensemble.** The registered generator is run at the case's generator parameters. These are
  every override that changes the dynamics, the ICs or the sampling window, for example ρ = 35,
  F = 10, E ∈ [0.02, 0.06], damping 0, δ = 0.1 or `n_steps`. It is never the noise level, the
  split counts, or a fit-only panel transform; those do not change the test trajectories.
  16 + 8 + 8 = 32 clean trajectories come from the generator's three IC streams. They are pooled
  over the registered window, with the same burn-in, duration and sampling as the case
  trajectories.
- **Reference seed 9999.** This is a development seed (< 10000, v1 §12). It is reserved for the
  scale and is not a case seed of any protocol: `test_reference_seed_is_never_a_case_seed` scans
  `experiments/`. The development blocks in use are 6001–6215, 7001–7005, 9101–9304, 9401–9402,
  the v2 smokes 9901+, and ≤ 137 for M1–M5. Final test seeds are drawn by the custodian outside
  the development range, so no final or hidden seed is involved.
- **Scope.** The scale depends only on the system and its generator parameters. It is the same
  for every seed, noise level, library role and setting of a cell. It is also the same for the
  train-stride, train-fraction and trajectory-count conditions of a system, since they share the
  test trajectories.
- **Kinds.**
  - ODE and discrete map: as above. Maps use their registered burn-in, so the Hénon scale is the
    attractor's.
  - Partial observation and context rows (m6c scorer): the reference scale restricted to the
    observed channels.
  - PDE: not defined. Panel v1/v2 has no PDE forecasting (v1 §13). The PDE derivative error is
    already normalised by the evaluator-side std of the true test derivative, so no seed-scale
    issue exists there.
- **Where it lives.** The scale is evaluator-only. It is never written to a worker-readable file,
  and the worker sandbox hides the table (§3).
- **Determinism and cache.** `refscale.py --write` computes one entry per distinct (system,
  parameters) of the catalog and writes `research/bench/reference_scales_v2.json`: 21 entries,
  with numpy 2.4.6. The evaluator looks a key up in that table. Only a key missing from the table
  is recomputed and memoised in-process, and the record states `scale_source`.
  `test_reference_scale_table_reproduces_and_covers_the_catalog` checks two things: every
  catalog ODE/map key is present, and recomputed entries agree to 1e-12 relative.
- **Traceability.** Every bench-v2 forecast block records:
  - `scale` (reference) and `scale_v1` (the case's training scale);
  - `scale_key`, `scale_version` and `scale_source`;
  - `data_hash`, recorded evaluator-side.

  `metrics.bench` (bench-v1, computed with the training scale) is still produced, unchanged,
  for every v2 case.

**Why this definition.** The training scale estimates the typical excursion of the system's
data from the IC distribution and window of the case, using one trajectory. v2 estimates the
same quantity with 32 trajectories from a fixed stream, so it is a precise, seed-free version of
what v1 meant. Two alternatives were rejected:

- the test-trajectory std makes the normaliser depend on the scoring target;
- a single long attractor run is degenerate for damped systems (it tends to 0 with the run
  length).

**Effect.** Below is the ratio of the reference scale to the v1 training scale over seeds
7001–7005: the minimum to maximum over channels and seeds. v1 errors are larger than v2 errors
by this factor.

| system (parameters) | reference scale | ratio ref / v1 |
|---|---|---|
| lorenz | 7.94, 8.95, 8.17 | 0.91–4.69 (s7001 2.68–4.69, s7003 2.22–3.83) |
| lorenz ρ = 35 | 9.05, 10.49, 9.74 | 0.97–1.06 |
| rossler | 4.99, 4.72, 2.68 | 0.85–1.07 |
| lorenz96 (F = 8 / 10) | 3.63–3.77 / 4.34–4.50 | 0.84–1.19 |
| lotka_volterra | 0.95, 0.95 | 0.93–3.81 (s7002 3.72–3.81, s7001 2.53–2.63) |
| pendulum | 0.60, 0.55 | 0.84–2.85 |
| duffing | 0.39, 0.50 | 0.87–2.15 |
| oscillator (damped / harmonic) | 0.76, 0.77 / 1.16, 1.17 | 0.81–1.88 |
| forced_oscillator | 1.05, 0.98 | 0.82–1.52 |
| cubic_oscillator | 0.54, 0.54 | 0.91–1.23 |
| henon_heiles (E ∈ [0.08, 0.14] / [0.02, 0.06]) | 0.22–0.28 / 0.15–0.16 | 0.87–1.30 / 0.88–1.27 |
| fitzhugh_nagumo, van_der_pol, hopf, hopf_mu, henon, forced_duffing (δ = 0.2 / 0.1) | — | 0.87–1.11 |

The table below shows the effect on the frozen default baseline. It covers Lorenz, core-correct
forecasting, the mean over the four noise levels. bench-v1 is from the stored records; bench-v2
is from rescoring the same saved forecasts (§6).

| seed | v1 score | v2 score | v1 VPT | v2 VPT | v1 `divergence_rate` | v2 `forecast_cap_rate` | v2 `forecast_nonfinite_rate` |
|---|---|---|---|---|---|---|---|
| 7001 | 0.971 | 0.262 | 4.41 | 5.58 | 0.500 | 0 | 0 |
| 7002 | 0.449 | 0.453 | 5.00 | 4.93 | 0 | 0 | 0 |
| 7003 | 2.197 | 0.701 | 2.58 | 2.89 | 0.375 | 0 | 0 |
| 7004 | 0.521 | 0.439 | 4.51 | 4.54 | 0 | 0 | 0 |
| 7005 | 0.708 | 0.719 | 3.08 | 3.07 | 0 | 0 | 0 |

All of v1's Lorenz "divergence" on seeds 7001 and 7003 is cap exceedance caused by the one-lobe
training scale. None of it is a blow-up.

The Lorenz finding generalises. For conservative or damped systems, the orbit amplitude depends
on the IC: Lotka–Volterra, the pendulum, Duffing and the oscillators. On those systems the v1
normaliser varies 2–4× between seeds. The v1 normaliser was also never the excursion of the
*test* trajectories, which come from different ICs. v2 removes that seed lottery from the
normaliser.

The same issue affects M6.5b (review M7-R15/R6: seeds 6208–6210). v2 does not rescore the M6.5b
study. That study has its own scorer and its own frozen reports, so rescoring it is a separate,
declared step (§8).

## 2. Forecast events named for what they are (M7-R15)

v1 had two trajectory-level rates:

- `failure_rate`: non-finite or shape mismatch;
- `divergence_rate`: failed, or error > CAP at any sample.

The second mixes real blow-ups with a threshold event that depends on the scale. bench-v2
reports two disjoint events per forecast case:

- `forecast_nonfinite_rate`: trajectories that fail, meaning a non-finite sample or a shape
  mismatch (= v1 `failure_rate`). Counts: `n_nonfinite`.
- `forecast_cap_rate`: trajectories that stay finite but whose normalised error exceeds CAP at
  some sample ("cap exceedance"; not a blow-up). Counts: `n_cap`.

v1 `divergence_rate` equals their sum. It is not reported under bench-v2. The history/context
arms get the same names; `forecast_nonfinite_rate` replaces score_m6c `failure_rate` there.

**Primary failure rate.** The primary rate is `forecast_failure_rate` in the analysis. Per
instance it is `forecast_nonfinite_rate`, or 1 for a failed case. It is taken over all eligible
instances and reported beside every error aggregate. `forecast_cap_rate` is secondary: per
instance it is 0 for a failed case, because every trajectory of a failed case already counts as
a failure. So, per instance, failure rate + cap rate + within-cap rate = 1 over all eligible
trajectories. Charging is unchanged: failed samples and trajectories are charged CAP, failed
forecasts are never dropped, and completed-trajectory errors are reported separately.

**VPT resolution (M7-R16, as it affects the bench scorer).** Every ranked VPT in the bench is
computed on every sample (panel forecasts) or every step (history/context arms). The m6c pool
candidates' VPT uses the saved pool grid. It is labelled `vpt_resolution` and never compared
with an arm's VPT. The panel forecast block carries `vpt_resolution: every_sample`.

## 3. Observed-only isolation in the worker (M7-R7)

In v1, the worker input `input.a<k>.json` carried the full case: seed, parameters and grid. The
case id also embeds the seed. The worker could also `import sindy_bench.systems` and regenerate
the clean test trajectories and futures. Under `bench_v2.worker_isolation` (every v2 protocol),
`harness/case_v2.py` applies the following:

- **Redacted input.** The worker's case is `{system, task, mode, dtype, isolated: true}`. There
  is no seed, parameter, grid, replicate or case id. The worker-visible spec (input and
  spec.json) has no `data_hash`, because a hash lets a worker confirm a regenerated dataset; the
  evaluator keeps the hash and records it. The runner's case record keeps the full case.
- **Sandbox masks.** These are added to the v1 sandbox (private dirs masked, $HOME read-only):
  - every module of `sindy-bench/sindy_bench` except the allowlist `{variants.py}` is replaced by
    a read-only stub that raises `ImportError`. This is deny-by-default: the generator,
    evaluators, scorers, reference scale and panel truth tables are all covered. The module's
    `__pycache__` is hidden;
  - the runs tree is hidden except the case's own work directory. This covers the run
    `config.json` (which lists every seed), other cases' records and work directories, and the
    journal;
  - `research/`, `experiments/` and `docs/` of the checkout are hidden. These hold the catalog
    (data hashes, truth terms), the reference-scale table, the protocols (seed lists) and the
    generator documentation;
  - the git object store and every other checkout of the repository are hidden.
- **Requires the sandbox.** Isolation needs `sandbox: true`. A protocol that asks for isolation
  without the sandbox fails its cases.
- **Negative control.** In `tests/harness/test_bench_v2_runner.py`, the
  `synthetic_truthprobe` worker tries to:
  - read the seed (input, case id);
  - `from sindy_bench import systems` and call `systems.generate`;
  - import the evaluator;
  - read the run config, the catalog, the reference scales and the protocols.

  Under isolation every route is blocked: the case completes only when 0 routes are open. The
  same probe without `bench_v2` (the v1 path) reports `ISOLATION BREACH`, which shows the probe
  is real.
- **Adapters unchanged.** The candidate (default and selected), reference (PySINDy, sindy-ref
  environment) and m6c_pilot adapters run unchanged under isolation. A plumbing smoke on
  throwaway seed 9901 completed every case: quick-v2 with candidate and with reference; a
  selected-v2 subset (Lorenz, Hénon–Heiles forecasting); and a history-v2 subset (oscillator
  hist-x0, ctx-f0.3, ctx-f0.6). The scratch runs dir is not evidence. `toy_known` reads the
  truth by design and is not part of any v2 protocol.
- **Residual channels (documented, not closed).**
  - The generator can be re-implemented from public knowledge of the equations.
  - Copies of the source outside the repository's checkouts stay readable. This is the same-UID
    caveat of `harness/sandbox.py`: the sandbox is not a security boundary against a determined
    same-UID process.
  - In the known-initial-state track (v1 O-5), clean initial states reach the adapter by design.

  Candidate code under RSI-I (M8) therefore still needs the trial sandbox and leak scans of the
  RSI-I design (M7-R11). v2 closes the direct routes, which are a one-line import and the seed
  in the input.

## 4. Budgets under shared load (M7-R19)

**Root cause found while implementing this change.** The v1 runner pins slot k of *every* run
to the k-th allowed core. When the four v1 baseline runs run at the same time with 8 jobs each,
about 31 workers are pinned to cores 0–7 of the 64 allowed. This was checked with `taskset -cp`
on the live workers at 03:30 on 2026-12-28. The worker CPU/wall ratio in a v2 smoke on the same
cores was 0.23–0.41. A wall-clock timeout of 900 s therefore allowed only about 200–350 s of CPU
time. This is the main host-induced component of v1 timeouts, for example reference Rössler.

v2 has three rules:

1. **Exclusive cores across runs.** A v2 case claims `threads` cores for its lifetime through a
   host-wide `flock` per core in `<runs>/.core_locks`. It scans from the highest allowed core
   down, which avoids the low cores that v1 runs pin by slot. If no core is free, the case keeps
   its v1 slot core, and the case_start event records the cores.
2. **Budget in CPU seconds.** `timeout_s` is a budget of worker CPU time: user + system of the
   worker process and its reaped children. `/proc` is polled while the worker runs, and
   `wait4` rusage is used at exit. A wall-clock backstop of `wall_backstop_factor × timeout_s`
   (3×) stops a worker that does not consume CPU, such as a hang, an I/O stall or starvation.
3. **Both kills are timeouts.** Both count as consumed budget and as failed, final and never
   retried, as in v1 §5/§7. A genuine overrun therefore stays a method failure at the same
   budget. Because each worker is pinned to its claimed core, CPU time cannot exceed wall time.
   So the CPU rule can only rescue cases that the v1 wall rule would have killed for host
   reasons; it never fails a case that v1 would have completed. A backstop kill with
   CPU/wall < 0.5 is flagged `host_induced_suspect`. It stays failed until it is set aside with
   `./h quarantine` and a reason (v1 §7). The analysis counts the flag separately.

Every v2 case record has these timings: `worker_cpu_s`, `worker_wall_s`, `cpu_wall_ratio`,
`host_load_start`, `host_load_end`, `host_load_max` (1-min load average, sampled every 5 s),
`timeout_rule`, `timeout_budget_s` and `timeout_backstop_s`. Timeout cases also have
`timeout_kind` (`cpu_budget` or `wall_backstop`) and `host_induced_suspect`.

A retry-on-high-load rule was rejected. It needs a load threshold, and a re-attempt biases
failure rates towards success, which v1 §7 forbids.

## 5. Failure policy and analysis (`bench-analysis-v2`; M7-R18)

These rules are unchanged from v1 §7–§8: outcome classes, eligible instances, failure rates over
all eligible instances as primary, empty-model and CAP charging, completed-case errors labelled
conditional, the dataset-seed unit, equal-weight families, the paired cluster bootstrap and
sign-flip test, Holm over P1–P4 and BH over the exploratory contrasts. The v1 analysis script
stays byte-identical. The changes:

- **R18.** A `completed` forecasting instance without a forecast block is `failed`, flagged
  `missing_forecast`, and charged CAP / VPT 0 / failure rate 1. It is never dropped from an
  aggregate or a paired contrast. Under v1, `classify` returned it as completed with no
  forecast metrics, so it silently left the forecast aggregates. Other flags:
  `no_bench_v2_block`, `nonfinite_coefficients`, `undeclared_unsupported`, and
  `host_induced_suspect` (§4). The outcome table counts every flag.
- **Forecast metrics:** `score`, the horizon nRMSEs, `vpt_mean`, `forecast_failure_rate`
  (primary) and `forecast_cap_rate` (§2). They are read from `metrics.bench_v2`, either from a v2
  run directory or from a rescore directory (§6).
- **History setting.** The m6c records of the partial-observation and context rows are analysed
  per arm:
  - `history-default` = H0 for hist-x0 and CX0 for ctx-f*;
  - `history-selected` = HT for hist-x0 and CXT for ctx-f*.

  A missing arm is a failed instance. (bench-analysis-v1 would classify every history record as
  failed, because those records carry no `metrics.bench` block. That is a second latent issue of
  the v1 script, found while fixing R18.)

## 6. Rescoring the frozen v1 artefacts

`sindy-bench/tools/rescore.py --run <v1 run dir> --out <dir>` is read-only on the run
directory. For every verified record it does four things:

1. It regenerates the evaluator state with the unchanged v1 evaluator from the recorded case.
2. It checks that the adapter saw exactly these inputs: the spec `data_hash` and fit.npz /
   query.npz, array by array.
3. It scores the saved `output.npz` with the v1 scorer and compares every key with the stored
   record. This is the correctness test of the rescoring path.
4. It adds `metrics.bench_v2`.

Failed, timeout and unsupported records are copied unchanged; the analysis charges them.

**Is `output.npz` sufficient?** Yes for every bench-v2 metric:

- Panel ODE/map records keep the full forecast arrays, `coef`/`terms_json` and `deriv_pred`.
- Selected records keep `pool_coef` for the oracle.
- History/context records keep every arm's forecasts at every step.

The m6c pool-candidate forecasts are saved only on the pool grid (`pool_idx`, 50 points), as in
v1. Two consequences follow:

- candidate VPT is grid-resolution (labelled, §2);
- the bench-v2 `forecast_cap_rate` is not computed for pool candidates; they are a diagnostic
  that is never ranked.

No per-candidate forecasts exist for the selected setting, so the forecast oracle stays deferred
(v1 §13).

**Reproduction result.** The frozen v1 baseline runs were rescored on 2026-12-28 between 03:53
and 04:40. The default run was complete; the other three were snapshots taken while they were
still running. Scratch output is not evidence.

| v1 run | records | rescored (completed) | v1 bit-identical | differs only by hash-order summation | other differences | inputs identical (data hash, fit/query arrays) |
|---|---|---|---|---|---|---|
| R20261228-030757 default (complete) | 2,180 (4 timeouts) | 2,176 | 2,111 | 65 | 0 | 2,176 / 2,176 |
| R20261228-030805 selected (snapshot) | 1,699 | 1,699 | 1,697 | 2 | 0 | 1,699 / 1,699 |
| R20261228-030813 reference (snapshot) | 412 (6 timeouts) | 406 | 404 | 2 | 0 | 406 / 406 |
| R20261228-030818 history (snapshot) | 142 | 142 | 141 | 1 | 0 | 142 / 142 |
| **total** | 4,433 | 4,423 | 4,353 | 70 | **0** | 4,423 / 4,423 |

The only differences are in the last bits of two keys: score-v1 `coef_rel_error` (also
per-member for PDE) and bench-v1 `coef_err_true_rel`. They occur only for systems whose
canonical terms contain strings: pendulum Fourier terms, PDE `("pde", ...)` terms (Burgers, KdV,
λ–ω) and the history term names `y0[k]`.

The cause is summation order. `metrics.support_metrics` and `bench.support` sum squared
differences in the iteration order of a Python set of (output, term) keys. For string terms that
order depends on PYTHONHASHSEED, which the runner process does not fix (workers run with
`PYTHONHASHSEED=0`). Rescoring one affected record under PYTHONHASHSEED = 0…9 reproduces the
stored value exactly for some seeds and not for others.

`rescore.py` reports such a record as `v1_reproduced_modulo_hash_order`. It accepts the
difference only on those two keys and only within 1e-12 relative. Every other key of every
record, including all forecast metrics, reproduces bit for bit.

## 7. Tests

- `tests/bench/test_bench_v2.py` covers:
  - the reference-scale table (reproduces, covers the catalog, seed/noise/split independent,
    reserved seed);
  - bench-v2 = bench-v1 at the same scale;
  - the non-finite / cap split;
  - the Lorenz s7001 scale effect;
  - v2 prepare = v1 prepare + evaluator state;
  - the v2 score keeps the v1 block;
  - the rescoring path reproduces v1 and detects a 1e-15 change;
  - analysis v2 (R18 charging and flags, rate partition, history arms);
  - the v2 protocols mirror v1.
- `tests/harness/test_bench_v2_runner.py` covers:
  - the isolation negative control and its positive control;
  - CPU accounting;
  - the wall backstop (`host_induced_suspect`);
  - the CPU-budget kill;
  - exclusive core claims;
  - the isolation plan.
- `tests/bench/test_bench_freeze.py`: v1 manifest integrity with declared v2 runner edits only.
  The generator, scorer, analysis, protocol, catalog and adapter groups may never differ.

## 8. Open decisions (lead / user)

- **V2-1 Freeze.** Freeze the v2 draft: regenerate a v2 freeze manifest that also covers
  `case_v2.py`, `evaluate_v2.py`, `bench2.py`, `refscale.py`, the table, `bench_analysis_v2.py`,
  the v2 protocols and this document. Decide whether the v1 baselines are rescored with
  `rescore.py` or v2 baselines are rerun. Rescoring gives the same fits, under the v1 runner's
  wall timeouts. A rerun applies the v2 isolation, core and CPU-budget rules.
- **V2-2 Reference ensemble size.** 32 trajectories put the per-channel estimate within a few
  percent. Lorenz-96 channels, which are statistically identical, spread 3.63–3.77. A larger
  ensemble or channel symmetrisation is possible at extra cost.
- **V2-3 M6.5b disclosure** (review M7-R6/R15). Rescoring the M6.5b forecasts at the reference
  scale needs its own declared step, because that study has its own scorer and frozen reports.
- **V2-4 Hash-order determinism.** Fix PYTHONHASHSEED in the runner process, or sort the keys in
  a future scorer version, so that `coef_rel_error` and `coef_err_true_rel` are bitwise
  reproducible for string terms. Changing `metrics.py` would be a scorer change (v3 or a v2 decision).
- **V2-5 Core stacking in running v1 baselines.** This is a property of the frozen v1 runner.
  v1 records that time out under it are charged as method failures per v1. Their CPU time was
  not recorded, so v1 timeouts cannot be reclassified after the fact. Only a v2 rerun can
  separate them.

## 9. Resolution at the v2 freeze (lead, D-0031)

- **V2-1** frozen. The v2 development baselines are **rerun** (protocols m7-baseline-*-v2), not
  rescored, so the v2 isolation, exclusive-core and CPU-budget rules apply to every record. The
  v1 rescoring check (results/reports/m7_v2_rescore_check.json) stays as consistency evidence
  only. The freeze manifest v2 also hashes `src/sindy` (review M7-R22) and the frozen RSI-I design.
- **V2-2** ensemble raised to 256 clean trajectories (REF_SPLITS = (128, 64, 64)) before freezing.
  Every per-channel scale moved by ≤ 6 % (Hénon–Heiles) and ≤ 2 % for most systems; Lorenz-96
  channels now spread 4.42–4.48 and 3.63–3.70. No channel symmetrisation.
- **V2-3** the M6.5b study is not rescored at the reference scale. Its reports stay as written,
  with the disclosure in results/reports/m65_errata.md (E6): "divergence" there means the
  training-scale error cap, which is inflated on one-lobe Lorenz seeds; the reviewer's recount on
  non-finite failures alone gives the same B1 estimate (−0.133).
- **V2-4** `./h` exports PYTHONHASHSEED=0, so evaluator-side scoring is deterministic to the last
  bit; `metrics.py` is unchanged.
- **V2-5** v1 timeouts remain v1 evidence only and are not reclassified.
