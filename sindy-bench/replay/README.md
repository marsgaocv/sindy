# Upstream test replay

Runs the pinned PySINDy v2.1.0 test suite (`/home/mars/sindy_upstream/pysindy-v2.1.0/test`,
read-only) against the candidate `src/sindy` via its compatibility layer
`sindy.compat.pysindy`, following MASTER_PLAN §4.1 C. It classifies every one of the 671
inventory tests (`research/upstream/tests.jsonl`) into exactly one replay outcome.

## Run

```bash
/home/mars/anaconda3/envs/sindy-dev/bin/python sindy-bench/replay/run_replay.py
#   --no-negative-control      skip the broken-copy runs
#   --break fd-scale ...       choose negative-control breaks (default: all in BREAKS)
#   --no-diagnostic            skip the diagnostic test_pysindy.py run
#   --files test/x.py ...      debug only: partial run (other tests show as collection error)
```

The whole run takes about 15 s of wall time on 8 parallel workers per suite. The output goes to
`results/replay/<YYYYmmdd-HHMMSS>/`:

| path | content |
|---|---|
| `REPLAY.md` | denominators by outcome, file, capability and tier; `failure` list grouped by root cause; negative controls; diagnostic |
| `outcomes.jsonl` | one row per inventory test: id, nodeid, reference_outcome, candidate_raw_outcome, replay_outcome, reason, capability_ids (+ link source), touches, message excerpt, diagnosis |
| `summary.json` | counts, provenance (resolved `pysindy`/`sindy` files, versions, upstream tree hash before and after) |
| `primary/` | raw `junit__*.xml.gz`, `stdout__*.log.gz`, plugin `results__*.jsonl.gz`, placeholder `touch__*.jsonl.gz` per file and tier (gzipped after classification), plus `outcomes.jsonl` and `extra_collected.jsonl` |
| `negative_control_<break>/` | the same for each broken copy |
| `diagnostic_lazy_wrapped/` | diagnostic run of `test_pysindy.py` (not a replay result, see below) |

## Environment

The replay interpreter `/home/mars/anaconda3/envs/sindy-replay` is a `venv --system-site-packages`
on top of `sindy-dev`. It adds only the upstream test dependencies in `requirements-replay.txt`.
The full freeze is in `replay-env.freeze.txt`. `sindy-dev` itself is unchanged, and PySINDy is
installed in neither environment.

```bash
/home/mars/anaconda3/envs/sindy-dev/bin/python -m venv --system-site-packages /home/mars/anaconda3/envs/sindy-replay
/home/mars/anaconda3/envs/sindy-replay/bin/python -m pip install -r sindy-bench/replay/requirements-replay.txt
```

These dependencies are needed for the following reasons:
- scikit-learn: upstream tests import `Lasso`, `NotFittedError`, `check_is_fitted` and similar names at module level.
- pytest < 8 with pytest-lazy-fixture: upstream pins `pytest<8`, and `pytest.lazy_fixture` does not exist on pytest 8 or later.
- pytest-timeout: the per-test guard.

JAX, cvxpy, `derivative` and the notebook stack are deliberately absent. The tests that need them
are classified `missing environment`.

Each suite runs one pytest process per test file and tier, inside a fresh temporary copy of
`test/` plus `pyproject.toml`, which supplies the markers, `addopts` and `filterwarnings`. The run
uses the following settings:
- Tiers: `default` takes the upstream `addopts` `-m "not slow and not notebooks"`; `slow-or-notebooks` runs with `-m "slow or notebooks"`.
- Environment: `PYTHONPATH=<bridge>:<candidate src>`, `PYTHONNOUSERSITE=1`, `-p no:cacheprovider`, and one BLAS thread.
- Timeouts: 120 s per test and 600 s per file.
- Integrity check: the upstream tree is hashed before and after each run, and the run aborts if the hash changes.

## Bridge rules (`bridge/`)

- `bridge/pysindy/` is **not PySINDy**. It is built from the declarative table
  `bridge/_replay_table.py`, which lists every name the upstream tests and `conftest.py` import.
  Each name maps to one of the following:
  - `compat`: the object of the same name in `sindy.compat.pysindy`, the only source of candidate behaviour.
  - placeholder `(capability ID)`: lets the module be collected. Instantiation is inert, because upstream builds
    optimizers inside `@parametrize` at collection time. Any attribute access, call or operator,
    including class-level access, raises `NotImplementedError("bridge placeholder: <name> (capability <ID>)")`.
  - fixture: the five test-data generators that `conftest.py` needs (`lorenz`, `lorenz_control`,
    `logistic_map*`; UTL-14/18, benchmark-only). They are re-implemented from the model equations in
    `_replay_fixtures.py`, with no upstream code and no upstream import.
- `pysindy.__path__ = []`, so an unlisted `pysindy.*` name or module fails with `ImportError`. A missing
  candidate symbol is never redirected to upstream. Every run's provenance records that `pysindy`
  resolved to the bridge and `sindy` to the candidate tree under test.
- Third-party stubs (`bridge/jax`, `bridge/cvxpy`, `bridge/derivative`): importing them works, but any use
  raises `MissingEnvironmentStub`. The only inert parts are `jax.config.update`, a no-op called by
  `conftest.py` at import, and `jax.Array`, a class with no instances, so array-namespace probes answer "no".
- Every placeholder use, stub use and compat-layer `NotImplementedError` is logged with the current
  test id to `touch__*.jsonl`. The bridge wraps `sindy.compat.pysindy._nyi` only to log it and
  does not change its behaviour.
- `bridge/_replay_plugin.py` records exact node ids, per-phase outcomes, collection errors and
  deselections. Test bodies, assertions, tolerances and inputs are never edited.

## Classification rules (`run_replay.classify`, one outcome per inventory id)

The first rule that matches decides the outcome:
1. If the reference outcome is failed or skipped, the outcome is **upstream failure**. `reference_detail` records whether the reference failed or was skipped (skip preserved).
2. If the test was not run, there are three cases:
   - Its module failed collection because an optional dependency is missing (`OPTIONAL_DEPS`, for example `nbformat`): **missing environment**.
   - It failed collection for any other reason: **collection error**, with the exception as the reason.
   - It was not collected but no collection error was reported: **collection error**.
3. If the test touched a third-party stub, the outcome is **missing environment**.
4. If the test passed, there are three cases:
   - It touched a placeholder or compat-layer `NotImplementedError` (for example a pass under `pytest.raises(Exception)`). This is a *spurious pass*. It is classified by that capability's disposition: a not-yet-implemented milestone (see below) gives **pending implementation**; benchmark/deferred/omit gives **intentional exclusion**; an implemented capability gives **failure**.
   - All its capabilities are fixture capabilities (UTL-14/18). It passed only against the fixture shim, so the outcome is **intentional exclusion**.
   - Otherwise the outcome is **unchanged pass**.
5. If the test failed, errored or was skipped, the test's capabilities decide. These are the `validated_ids` from `research/upstream/test_link_validation_m3.jsonl` where present, otherwise the heuristic `capability_ids`. The dispositions come from `capability_rows.jsonl`:
   - Any capability is not yet implemented (native-M6, or native-M5 not yet merged): **pending implementation**.
   - Otherwise any capability is benchmark-adapter-only, deferred or omit-with-reason: **intentional exclusion**.
   - Otherwise a placeholder or compat NYI raised: the outcome follows that capability's disposition. A compat refusal of type X maps to X's placeholder.
   - Otherwise: **failure**.

   Failures under these rules that were *not* a `NotImplementedError` are additionally listed in REPLAY.md as `needs_review`, so a candidate defect cannot hide behind a non-M3 link.

Milestone gates (`run_replay.py`, `PENDING` / `IMPLEMENTED`): native-M3, compat-shim and native-M4
rows are implemented. M5 is merged per capability: a native-M5 row in `M5_MERGED` (the M5b PDE
capabilities DAT-09/10, DIF-08/10, PDE-01..04/06..09/11/M1/M2/M4, and since the M5c merge the
variants OPT-10, OPT-13, OPT-17, ENS-01..03, LIB-17 and UTL-11) is reclassified to
`native-M5 (merged)` and counts as implemented; one in `M5_NOT_MERGED` (now only PR-29, a
plan-only row with no upstream test) stays `native-M5` and pending. To merge or unmerge a
capability, move its ID between the two sets; the run refuses to start if a native-M5 row is in
neither set or in both. Links: validated ids from `test_link_validation_m3.jsonl`, then `_m4`,
`_m5` and `_m5c` (later files win), otherwise the inventory links of `tests.jsonl`.

`adapted pass` is never produced. Adapted assertions belong in separate behavioural tests (§4.1 C).
`failure` rows get a root-cause label from `diagnoses.py`. The categories are: (a) candidate bug, (b) compat
gap, (c) documented convention difference, (d) upstream internals. An unmatched failure is labelled `UNDIAGNOSED`.
`PASS_NOTES` flags passes that carry no candidate evidence. These passes are still counted as `unchanged pass`.

## Negative controls

For each break in `BREAKS`, the runner copies `src/sindy` to a temporary directory and replaces
one exact source line. It asserts that the line occurs exactly once, reruns the whole replay
against the copy, and reports how many `unchanged pass` tests stop passing. The real `src/` is
never modified. The breaks are:
- `coef-scale`: model coefficients ×1.01.
- `fd-scale`: finite-difference output ×1.01.
- `stlsq-threshold-x2`: the STLSQ threshold is doubled (single-problem path; the line was updated
  after the M5c rewrite of the STLSQ loop).
- `pde-dx-scale` (M5): spatial finite-difference derivatives on non-periodic grid axes ×1.01
  (`sindy.pde.derivative_along`; PDE libraries).
- `pde-spectral-scale` (M5): the spectral spatial derivative ×1.01 (`SpectralDerivative`,
  spectral PDE libraries).

A break that changes no outcome is reported as *not detected*. That result describes a blind spot
of the upstream suite as replayed; it is not a reason to drop the break.

## Diagnostic run (not a replay result)

`test_pysindy.py` cannot be collected against the candidate. Its `@parametrize` list builds
`WrappedOptimizer(ElasticNet(...))` at import, and the compat layer raises in the constructor.
With `REPLAY_DIAGNOSTIC=lazy-wrapped`, the bridge defers that error to first use, only to show
what the module's tests would do. These rows are reported separately and never counted. The
official outcome of every test in the module stays `collection error`.
