# M8a — continuous-track pilot: 5 autonomous optimization attempts (protocol, frozen before attempt 1)

Authorization: user instruction 2026-12-28 (D-0033). Branch `rsi/continuous` from tag
`checkpoint/m7-frozen` (a089e5cd). Exactly **5 attempts**, then stop and report. This is the
MASTER_PLAN §9.1 continuous-development track (research/rsi/CONTINUOUS_TRACK.md), **not** a
controlled RSI-I trial; nothing here is pooled with RSI-I results. Not pushed.

## 1. Budget and cost recording

- Money: **$0 additional**. Only the user's existing Claude Code subscription (the lead session and
  subagents it spawns) and local CPUs. No paid API calls, no extra usage, no GPUs.
- Recorded per attempt: agent wall time and agent tokens as reported by the harness for each
  subagent (`subagent_tokens`, `duration_ms`), lead evaluation wall time and CPU (bench runs,
  tests, perf). The lead session's own token use and the subscription quota are **not observable
  from inside the session**; they are recorded as unavailable unless the user reads them
  (`/usage` or `/status` in Claude Code) before and after the campaign.

## 2. Scope and change class

All attempts are **class 1 (implementation)** in the sense of MASTER_PLAN §6.4: formulas, solver
settings, defaults, objectives, public API (docs/contracts/API_v1.json) and error behaviour are
fixed. Axes: (a) LOC / cyclomatic complexity / duplication / architecture and readability;
(b) runtime; (c) memory. Class 2/3 changes are out of scope; an attempt that needs one is rejected.
Frozen evaluation files (FREEZE_MANIFEST_v1/v2 groups other than `package`) must not change; the
only test change allowed before the campaign is the freeze-test scoping in D-0033.

## 3. Attempt plan (evidence: results/reports/m7_complexity.md, m7_perf_baseline.md)

Wave 1 (parent = M7 tag; disjoint files, run in parallel worktrees):
- **A1 `select.py`** — `tune` (cc 82, 187 lines) and `_tune_map` (cc 55): decompose and remove
  duplication. Hypothesis H-A1: package cc_sum and select.py SLOC fall with bitwise-identical
  behaviour.
- **A2 `optimizers.py`** — `_stlsq` (cc 47) and `SR3.fit` (cc 22). Hypothesis H-A2: lower
  complexity with bitwise-identical coefficients (the certified-Cholesky/SVD path untouched in
  substance).
- **A3 `model.py` + `_validate.py`** — `_fit_rows` (cc 39), `forecast` (cc 31), `_times` (cc 21);
  `_validate.py` 42 % exact duplication. Hypothesis H-A3: lower complexity and duplication,
  bitwise behaviour.

Wave 2 (parent = wave-1 head H1 = M7 + accepted wave-1 attempts; chosen after wave 1 from this
list by the largest remaining measured opportunity): runtime of polynomial libraries at degree
≥ 3 and of the derivative step (`libraries.py`, `differentiation.py`); `compat/pysindy.py`
simplification (1231 SLOC); `forecasting.py`/`pde.py`/`weak.py` hot spots; the 2 import cycles.

Attempts are carried out by subagents in isolated worktrees with full project context except
sealed material; they never read `/home/mars/sindy_private`, use seeds ≥ 10000, or edit frozen
files. The lead evaluates every attempt independently with the gates below (agents' own test
claims are not evidence).

## 4. Gates (all decided by the lead from recorded commands)

- **G1 correctness:** Full suite (`./h test --suite full`) passes with only the existing sklearn
  skip; `pytest -m contract` passes; `tests/sindy/test_api_frozen.py` passes with
  docs/contracts/API_v1.json byte-identical; `tests/bench/test_bench_freeze.py` passes; no new
  dependency or import of pysindy/sklearn/cvxpy/torch in `src/sindy`.
- **G2 behavioural equivalence:** the frozen development baselines `m7-baseline-default-v2`,
  `m7-baseline-selected-v2` and `m7-baseline-history-v2` are run on the candidate and compared
  case by case with the M7 v2 baselines (R20261228-044147, -044154, -044203) by
  `sindy-bench/tools/compare_runs.py --ignore-metadata`. Pass: every case bitwise identical in
  every adapter output array. Otherwise: reject (class-1 changes are expected to be bitwise here;
  any non-bitwise difference is quarantined and reported, never promoted in M8a).
  Status agreement per case is part of the comparison.
- **G3 declared-axis improvement, no protected regression:**
  - complexity via `sindy-bench/tools/complexity_report.py` / `code_counts.py` (frozen rules) on
    `src/sindy`: improvement = package SLOC or cc_sum down by ≥ 1 %, or the declared target
    function's cc down by ≥ 25 %; protected: package SLOC, cc_sum, cc_max, functions with
    cc > 10 and exact duplication must not rise by more than 1 % (cc_max not at all);
  - runtime via `sindy-bench/tools/m8a_paired_perf.py` (5 ABAB rounds, CPU 70, standard profile,
    sindy only): improvement = the tool's `faster` on a declared case; protected: no case `slower`;
  - memory: peak-RSS deltas reported by the same tool; protected: no case with every round's
    candidate peak RSS above the parent by > 5 %.
- **Decision:** accept if G1, G2 and G3 pass; reject otherwise. Rejected attempts keep their branch
  `m8a/A<k>`, patch `research/attempts/m8a-A<k>.patch`, results and a journal entry. Accepted
  attempts are merged into `rsi/continuous` in attempt order. A trade-off (improves one axis,
  regresses a protected one) is kept on `rsi/pareto`, not merged.

## 5. Records

Per attempt: hypothesis in research/HYPOTHESES.md, `./h log attempt` with parent/candidate
commits and disposition, `results/m8a/A<k>/` (gate outputs, compare JSONs, complexity, perf),
cost line in `results/m8a/costs.jsonl`. After the campaign: trajectory snapshot, M7 vs M8a
complexity/duplication report, the final head's Full suite and upstream replay, and the report.
Final and hidden evaluations stay sealed.

## Addendum A (2026-12-28 ~09:20, after wave-1 gate G1, before wave 2 starts)

Wave-1 G1 outcome: A2 fails G1 (Full suite: `test_negative_controls_m4` and
`test_full_suite_checks::test_replay_smoke_with_negative_control`), A3 fails G1
(`test_negative_controls_m4`, `_m5`); A1 pending. Cause in every case: the negative-control tools
(`sindy-bench/tools/negative_controls_m{4,5,6}.py`, not frozen benchmark files) inject defects by
replacing exact source text, and the refactors removed those anchors ("pattern found 0 times").
Under §4 these attempts are **rejected as submitted**; their G2/G3 measurements are still run for
the record.

Wave 2 (parent = M7, since no wave-1 attempt was accepted):
- **A4** — re-submission of the bitwise refactors of A1–A3 (only those that pass G2 bitwise when
  measured) with the negative-control mutations **re-anchored**. Re-anchoring rules, fixed now:
  the set and number of mutations are unchanged; each mutation injects the same semantic defect
  at the corresponding statement of the refactored code; each must still be detected (its test
  must fail under the mutation and the control tool must report it detected); no tolerance,
  expected outcome or test assertion of the controls is changed; the lead reviews the
  mutation-spec diff line by line. All §4 gates apply unchanged.
- **A5** — runtime: polynomial-library construction at degree ≥ 3 and the finite-difference
  derivative step (`libraries.py`, `differentiation.py`), the cases where M7 is slower than
  PySINDy. Class 1 only (same results bitwise or the attempt is rejected); declared perf cases:
  `sweep_features_deg3..5`, `derivative`, `library_build`.
