# M6.5c: no clean query states under `observed_test` (M6-R9 follow-up)

## Change

`sindy-bench/sindy_bench/evaluate.py::prepare` changes only when `observed_test` is set (the
M6c protocols). In that case `query.npz` holds:
- `obs_forecast`: the observed forecast-set trajectories;
- `t_forecast`;
- `u_forecast`, when the system has controls.

The clean derivative queries `x_query` and the clean initial states `x0` are no longer
written. The scorer keeps the clean futures (`clean_test`) and `dx_test` in the evaluator
process memory only, as before.

Every other protocol writes byte-identical files. `prepare_pde` (the PDE path near line 400)
always writes the clean test field as `x_query`, because its scoring is at the derivative
level. It now refuses `observed_test` with a `ValueError`, before generating or writing
anything, instead of silently ignoring it.

## Test

`tests/bench/test_m6_5c_leakage.py` covers every system, preset and nonzero noise cell of the
frozen `m6c-pilot-v1` protocol (12 cells; one seed each, since the file layout does not depend
on the seed). For each cell it:
1. runs `prepare` into a temporary work directory and writes the harness's `input.a1.json`
   beside it;
2. regenerates the case's data;
3. compares every row (one state vector, exact bytes) of every floating-point array in every
   adapter-visible `.npz` against every row of every clean array: `clean_train`,
   `clean_valid`, `clean_test` and their `dx_*` derivatives. This also covers the initial
   states.

It also asserts that `x_query` and `x0` are absent and `obs_forecast` is present, and that the
scorer still has `clean_test`.

Noise 0 is excluded because there observed equals clean by design.

The test has a positive control: the same case without `observed_test`, which is the old
layout, must be reported with both `x_query` and `x0`. A third test checks the PDE refusal.

Run on the pre-change tree, the main test fails on all 12 cells (because `x_query` and `x0`
are present) and so does the PDE test. The positive control passes on both trees.

## Replication input check (no experiment run)

For all 180 cases of `R20261227-230132` (`m6c-pilot-v1`), `prepare` on this code was compared
with the inputs that run actually used:
- `fit.npz` is byte-identical in every case;
- every array still present in `query.npz` (`obs_forecast`, `t_forecast`) is byte-identical;
- `spec.json` is identical apart from the artifact paths;
- the only difference is the dropped `x0` and `x_query`.

The m6c adapter reads only `x_train`, `x_valid` and `t` from `fit.npz`, and `obs_forecast`
from `query.npz` (Addendum A). The replication should therefore reproduce every saved
prediction bitwise.

## For the lead

- `experiments/m6c-pilot-v1r-v1.yaml` is a copy of the frozen `m6c-pilot-v1.yaml`. Only
  `protocol_id`, `description` and `frozen: false` differ. The expanded cases are identical
  (180). The plan's name "m6c-pilot-v1r" does not match the protocol-id pattern
  `-v<N>$`, so the file and the id are `m6c-pilot-v1r-v1`.
- After freezing and running it, compare the two runs:

      ~/anaconda3/envs/sindy-dev/bin/python sindy-bench/tools/compare_runs.py \
          results/runs/R20261227-230132-m6c-pilot-v1-m6c_pilot-6a55 results/runs/<new run> \
          --inputs --json results/reports/m6c_v1r_compare.json

  Cases are matched by case id. Every adapter-output array is compared by dtype, shape and
  bytes. The `timings` key inside `m6c_json` is ignored by default, because wall-clock times
  differ between runs. With `--inputs`, the missing `x0`/`x_query` are listed as expected
  differences. As a self-check, comparing `R20261227-230132` with itself gives 180 of 180
  cases and 3,900 arrays matching.

**Result (added for M7 review M7-R14).** The comparison was run on R20261228-020113. With the
default ignore list (`timings` only), 0/180 cases match. `m6c_json` also carries wall-clock
`latency`, `tune_wall_s` and `wall_time`, and its `settings` echo changed, so every record
differs. `compare_runs.py --ignore-metadata` ignores those keys as well. With it, 122/180 cases
match, and the rest differ only in `pred_CXT` (and in `arms/CXT/ok` in 6 cases). Both JSON files
are committed under `results/reports/m6c_v1r_compare*.json`. See `results/reports/m65_errata.md`
E4.
