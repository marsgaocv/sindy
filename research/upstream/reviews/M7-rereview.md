# Independent re-review: M7 (fixes for research/upstream/reviews/M7.md)

Reviewer: the same independent reviewer as round 1. Worktree detached at **2f00c89df**
(work/m7), 2026-12-28. I read `/home/mars/sindy/results/runs` only, never read
`/home/mars/sindy_private`, and used no seed ≥ 10000. Limits: ≤ 4 processes,
`OMP_NUM_THREADS=1`.

Two read-only helper re-reviews fed this report:
- RSI-I tooling (§F);
- audits, perf and errata (§E).

I re-checked their load-bearing claims myself; each is marked where cited. Scratch scripts and
outputs are in the session scratchpad.

## Verdict: **VERIFIED** (M7 gate met; three non-gating majors carried with conditions)

Both round-1 blockers are resolved:
- RSI-I design v1 is frozen, hashed, and its open decisions are decided.
- The leak scan passes on the real sanitized tree.

Eight of the ten round-1 majors are resolved. M7-R9 (perf) is partially resolved, and M7-R11 (RSI-I isolation) is designed but deferred to H-1..H-8, with justification. The resolved ones:
- The Lorenz scaling is fixed by an evaluator-only reference scale (protocol v2).
- Observed-only isolation is fixed in the worker sandbox, and I probed it adversarially (including `/proc/<pid>/root` escapes): every route was blocked.
- The ConstrainedSR3 false negatives are fixed: FN 2,611 → 0 on a 27,918-fit grid. The FP criterion was missed and is honestly disclosed.
- D-0031, the stale audit, the matched comparison and INT-03 are fixed; the RSI-I budget and statistics issues (M7-R12) are resolved in the design.

I recounted the v2 development baselines: **every declared development instance has a record** (default 2,180; selected 1,780 + 400 declared unsupported; reference 2,068 + 100 declared unsupported + 12 charged CPU-budget timeouts; history 180), all at the frozen commit. The v2 analysis reproduces byte-for-byte from the run records. Contract tests pass.

The gate items in MASTER_PLAN §4 are therefore met. The only remaining step is the tag.

The remaining problems are outside the frozen bench protocol, code and baselines, and are listed below. They carry conditions:
- **R2-1 and R2-2:** the perf report must not present unstable or within-noise timings as claims in the M7 report to the user. Report them as direction-only pilot results, with the noise cause stated as undiagnosed.
- **R2-7..R2-9:** must be fixed in a versioned RSI-I design or scanner (v1.1) before M8 stage 0's H-6 isolation review and before any pilot trial.
- **H-1..H-8:** must stay a hard, independently reviewed gate before any trial.

M7-R20 is mostly open. See R2-1..R2-6.

## 1. Gate checklist (MASTER_PLAN §4, M7 row)

| gate item | status | evidence |
|---|---|---|
| All required contract tests pass | **met** | `pytest -m contract`: 168 passed, 945 deselected, 4 warnings in 6.65s; bench + harness suites at every marker (`-m "full or standard or not full" tests/bench tests/harness`): 279 passed in 775 s. API snapshot test passes. CONTRACTS v0.5 is recorded in D-0031 (6). |
| Baseline snapshots cover every declared development case | **met** | Independent recount of the four v2 runs against `case_catalog_v1.jsonl` (§C.1): 0 missing, 0 extra, 0 status/declaration mismatches. |
| Review of budgets | **met** | CPU-second budget, wall backstop, exclusive cores (§C.3). |
| Review of splits | **met** | Unchanged from v1; v2 `prepare` = v1 `prepare` (test). |
| Review of scoring | **met** | Reference scale, R15 events, R18 charging (§C.2, §C.4). The analysis reproduces byte-for-byte. |
| Review of exclusions | **met** | R4 regenerated and reproduced (§E). |
| Review of isolation | **met for the bench workers** | Probed adversarially (§C.5). RSI-I isolation is a declared M8 precondition (§F). |
| Tag the exact local revision | **not yet** | No M7 tag exists. That is expected after this review. |

## 2. Disposition of round-1 findings

| id | round-1 severity | disposition | note |
|---|---|---|---|
| M7-R1 | blocker | **resolved (design); harness deferred to H-1..H-8** | §F |
| M7-R2 | blocker | **resolved** (the clean scan passes on the real sanitized tree; kept suite green standalone); scanner strength is new R2-8 | §F |
| M7-R3 | major | **resolved** | D-0031 is recorded at `research/DECISIONS.md:56-64`, with dispositions (1)–(8) |
| M7-R4 | major | **resolved** | Helper regenerated FEATURE_MATRIX, EXCLUSIONS and the audit: identical except the commit stamp. D1–D4 = 0. The OPT-29 compat-shim and PR-31 rows are present. |
| M7-R5 | major | **resolved, with a disclosed criterion miss** | §B |
| M7-R6 | major | **resolved** | §C.2 |
| M7-R7 | major | **resolved for bench workers** | §C.5; RSI-I candidate code is §F |
| M7-R8 | major | **resolved** | Helper reproduced the report and recounted units. The rule is symmetric, and there is no gain from removed coverage (PySINDy total unchanged at 3,645; sindy 3,421 → 3,594). |
| M7-R9 | major | **partially resolved** | §E, R2-1 / R2-2 / R2-3 |
| M7-R10 | major | **resolved; CI gap** | §E, R2-6 |
| M7-R11 | major | **partially resolved / deferred with justification** (designed, not built: H-1, H-2, H-5) | §F |
| M7-R12 | major | **resolved in design**; residuals R2-10 (minor) | §F |
| M7-R13 | minor | **resolved** | Errata E1–E3 are accurate (helper recomputed them from `m65a_selection.json`; they match my round-1 numbers) |
| M7-R14 | minor | **resolved** | I re-ran `compare_runs.py --inputs --ignore-metadata`: 122/180 match; the 58 mismatches are exactly the `pred_CXT` cases. Addendum D is completed (M6C_PROTOCOL.md:250ff). |
| M7-R15 | minor | **resolved** | `forecast_nonfinite_rate` / `forecast_cap_rate` (bench2.py:39-71). M6.5b is not rescored and is disclosed in E6. |
| M7-R16 | minor | **resolved** | `vpt_resolution` labels; arm VPT is per step |
| M7-R17 | minor | **resolved** | E5, and the caveat in m65_findings |
| M7-R18 | minor | **resolved** | `bench_analysis_v2.classify` `missing_forecast`, plus a test |
| M7-R19 | minor | **resolved** | Root cause found (v1 core stacking, F-0022); v2 CPU budget (§C.3) |
| M7-R20 | minor | **mostly not resolved** | §E, R2-4 / R2-5 |
| M7-R21 | minor | **resolved**; residual nits | §F |
| M7-R22 | nit | **resolved** | Wording fixed. The v2 manifest hashes `src/sindy` and the RSI-I design (80 files). The v1 manifest status string is unchanged (historical). |

## B. Constraint check v2 (M7-R5)

I re-ran my round-1 probe on 2f00c89df. All four rows are now `failed`:
- (c, ε, δ) = (1e-3, 1e-10, 1e-6): ‖Ξ‖ 5e3;
- (1e-6, 1e-10, 1e-6): 5e3;
- (1e-6, 1e-10, 1e-4): 5e5;
- (1e-6, 1e-12, 1e-6): 5e5.

`research/m6_5/constraint_check_v2.md` was written before the evaluation grid ran:
- the criterion is in §2, the candidate rule in §3;
- the pre-grid deviations are in §D, found on development tests only;
- the results are in §R, over 27,918 fits.

| | before | after |
|---|---|---|
| FN | 2,611 | **0** |
| FP | 12 | **408** |

Coefficients are byte-identical in every fit and in the m5c presets (A3).

The preregistered A2 (FP = 0) is **not met**, and this is reported honestly. All 408 FPs are four
N1 designs at Δ/T = 1.014, inside the label's negative band. The lead did not retune the rule after
seeing the results. The returned coefficients there are about 1e5× the truth, so `failed` is
defensible.

The below-gate behaviour (396 fits) is unchanged and is a user decision (§2.4). D-0031 (4)
records both. I accept the disposition.

The new check adds one SVD of C to every projected ConstrainedSR3 fit (§R, Cost). That changes
cost but not results; it is noted for the M8 baseline.

## C. SINDy-Bench v2

### C.1 Coverage (independent recount)

The runs are R20261228-044147, -044154, -044200 and -044203. All are at commit 588ac461 ("Log M7 v2 freeze"), `dirty: false`, and use only seeds 7001–7005.

| setting | declared | completed | declared unsupported | timeout | missing | extra |
|---|---|---|---|---|---|---|
| default | 2,180 | 2,180 | 0 | 0 | 0 | 0 |
| selected | 2,180 | 1,780 | 400 | 0 | 0 | 0 |
| reference | 2,180 | 2,068 | 100 | 12 | 0 | 0 |
| history | 180 | 180 | 0 | 0 | 0 | 0 |

- Every `unsupported` record is declared unsupported in the catalog, and the reverse also holds.
- The 12 reference timeouts are all `cpu_budget` kills at 900 s CPU (CPU ≈ wall), none `host_induced_suspect`: lorenz96 6, pendulum 4, cubic_oscillator 2. These are PySINDy rollout stalls (O-7). They are charged as failures.
- Freeze order:
  - E0440 (decision, manifest v2 at 92429efb, 04:41:40) comes before every run_start (04:41:47–04:42:03).
  - `git diff 588ac461 2f00c89df` touches only `sindy-bench/tools/compare_runs.py`, which is not used by the runs.
- `tests/bench/test_bench_freeze.py`, `test_bench_v2.py` and `tests/harness/test_bench_v2_runner.py` pass (26 tests).

### C.2 Reference scale (R6)

- `refscale.py` uses the frozen `channel_scale` formula on 256 clean trajectories at reserved development seed 9999. No protocol uses that seed: `grep 9999 experiments/*.yaml` is empty.
- Noise and split counts are excluded from the key. Fit-only panel transforms are not in `system_overrides`, so they share the key, as the protocol states.
- The table has 21 entries. Lorenz (ρ = 28) is [7.97, 8.95, 8.11] against the v1 seed-7001 training scale [1.69, 2.39, 3.05], so the one-lobe inflation is gone.
- The scale is evaluator-only (`evaluate_v2.add_v2_state`), and `research/` is hidden from workers.
- No issues found.

### C.3 Budgets and cores (R19)

**CPU accounting is correct.** `case_v2.wait` polls `/proc/<pid>/stat` of `pr.pid`. I checked the exec chain:
- `unshare` (no `--fork`) → `sh -c … exec unshare -U -m -r -- "$@"` → `taskset` → python;
- each link execs in place, so `pr.pid` is the worker itself;
- `wait4` rusage at exit includes reaped children.

**Exclusive cores work.** Exclusive per-core flocks: the case_start events show 32 distinct single cores (32–63), no stacking.

**Charging is unchanged in kind.** Both kill kinds are timeouts (consumed, failed, final). This matches v1 §5/§7, with the budget unit changed to CPU seconds and declared.

CPU/wall medians: default 0.80, selected 0.91, reference 0.96, history 0.99. Short cases are dominated by process and sandbox start-up; no case is near the backstop.

### C.4 Analysis v2 and rescoring (R18)

**Charging.** I reviewed `classify` and `classify_history`:
- undeclared refusal → failed;
- no bench-v2 block, non-finite coefficients, or a forecasting row without a forecast → failed and charged CAP, VPT 0, failure rate 1;
- a missing history arm → failed;
- `host_induced_suspect` is counted as a flag.

The rate partition holds per instance.

**Reproduction.** I re-ran `bench_analysis_v2.py` on the four v2 runs (PYTHONHASHSEED=0, 23 s). The output equals the committed `results/reports/m7_baseline_v2_analysis.json` once provenance keys are removed. The P1–P4 numbers in `m7_baseline_v2.md` §3 therefore follow from the records.

**Rescoring check.** The v1 rescoring check reproduced 4,353 of 4,423 records bit-for-bit. The other 70 differ only in hash-order summation of two coefficient-error keys, within 1e-12. The cause (PYTHONHASHSEED in the evaluator process) is explained and fixed in `./h`.

### C.5 Worker isolation (R7): adversarial probe

I built the v2 sandbox (`sandbox.wrap(..., isolate=case_v2.isolation(...))`) around my own probe. The probe ran in a throw-away runs dir inside my worktree, deleted afterwards.

**Routes tested and blocked:**
- `from sindy_bench import systems`: ImportError from the stub.
- Direct read of `sindy-bench/sindy_bench/systems.py`: the stub text.
- `/proc/<pid>/root/...` traversal into the outer mount namespace through any of my other processes: **PermissionError for all 845 processes outside the sandbox**. The user namespace blocks ptrace-mode access, so the masks cannot be bypassed this way.

**Worker inputs.** A real v2 worker input (`R20261228-044147…/work/0021bb922ac394a5/input.a1.json`) carries only system, task, mode, dtype, method, panel role and paths. There is no seed, no params and no `data_hash`.

The residual channels are documented in protocol v2 §3:
- re-implementing the generator from the equations;
- copies outside the repository;
- clean initial states in the declared O-5 track.

I accept them for trusted adapters. They are carried to the RSI-I preconditions.

### C.6 New issues in v2

- R2-11 (nit): protocol v2 §1 still describes a 32-trajectory ensemble ("16 + 8 + 8") and §8 V2-2 the 32-trajectory spread. §9 V2-2 and the code (`REF_SPLITS = (128, 64, 64)`) use 256. The doc says "draft text above §9 unchanged", but a reader of §1 gets the wrong number.
- R2-12 (nit): `compare_runs.py --ignore-metadata` ignores the key `settings` at any depth. It is used for the v1↔v2 code-freeze check (`results/reports/m7_v1_v2_compare/*.json`). The prediction and coefficient arrays are still compared bitwise, so the conclusion stands, but a future configuration change inside `settings` would be invisible. List the expected subkeys instead (helper N8 agrees).
- No defect found in the CPU accounting, core claims, refscale keying, analysis-v2 charging or the rescoring check beyond these.

## E. Audits and measurements (helper re-review; key claims re-checked)

- **R4, R8, R13, R14, R17, R22:** resolved. Helper reproduction is listed in the table above. I confirmed OPT-29 compat-shim at `capability_rows.jsonl`, and the PR-31 row and the D1 section via the regenerated audit.
- **R10:** `tests/sindy/test_int03_gridsearch.py` runs a real `GridSearchCV(cv=TimeSeriesSplit(3))` over compat SINDy. It passes in `sindy-replay` (helper: 2 passed). See R2-6 for the CI gap.
- **R9:** partial. The 3-run noise file and memory deltas over setup exist. The claims and the cause are not settled; see R2-1..R2-3.
- **R20:**
  - MOD-09: fixed.
  - OPT-16, INT-10, the host-load rendering, the renderer and the §10 rule: not fixed. I confirmed that `m7_perf_baseline.md:3` still reads "Host load at start/end: None / None" and that `capability_rows.jsonl:85` OPT-16 has evidence "none found" but disposition `native-M3`. See R2-4 and R2-5.

## F. RSI-I design v1 and tooling (helper re-review; key claims re-checked)

**Helper commands and results:**
- `pytest tests/rsi`: 44 passed.
- Sanitizer index and builds for arms C and E: identical tree, 83 files.
- Clean leak scan of the real sanitized tree: 0 hits.
- Standalone sanitized `tests/sindy` + `tests/docs` in the trial root: 729 passed, 3 skipped (sklearn absent), plus 5 slow/reference passed.
- Seed block `rsi-outcome-v1` = [8100, 8999]: none of the 85 protocol seeds fall in it.
- Validator arm↔payload ties work.
- Budget and power arithmetic reproduces, apart from small slips.
- `FREEZE_MANIFEST_v2` hashes match the RSI-I design group, and the v1 body equals the working copy.

**Checked by me:**
- the v1 file and its status;
- the transfer-pool text (`RSI_I_DESIGN-v1.md:126-127`: "the next 16 tasks") against the n table (l. 412-416: single-contrast n up to 34);
- the stale schema header (`rsi_trial_schema.yaml:1-2` says "FREEZE-READY CANDIDATE (not frozen …)" and points to `rsi_trial_schema-v1.yaml`, which does not exist in `research/rsi/`).

**Is deferring H-1..H-8 acceptable for this gate?** MASTER_PLAN §4 asks M7 to freeze the trial *design* and to review its isolation; §9.2 puts the pilot before confirmatory execution. A frozen design whose enforcement (trial sandbox, `work/` reset, evaluation sandbox, timing in fresh processes, continuous-track mask) is built and independently reviewed in M8 stage 0 is consistent with that. This holds on three conditions:
1. D-0031 (7) and docs/plans/M8.md keep H-1..H-8 as a hard, reviewed no-trial gate.
2. No document claims isolation is implemented. None does.
3. R2-7..R2-9 are fixed in a versioned v1.1 before H-6 and the pilot.

## Findings of this round

Numbered M7-R2-n. None is a blocker. The three majors must be fixed or relabelled before the M7 report reaches the user (R2-1, R2-2) and before M8 stage 0 / H-6 (R2-7..R2-9). They do not touch the frozen bench protocol, the code or the baselines.

### R2-1 (major): perf timing noise is bimodal and undiagnosed; the 3-run baseline cannot set RSI-I margins

**Evidence (helper, from the raw noise runs in `results/perf/m7-standard-v1-noise`).** sindy times jump between two levels within one run, in both directions:
- B16: run 0 55.2, 56.3, 54.3, 55.2, 51.5 → 32.7, 31.4 ms; run 1 32.8 … → 52.9, 50.5.
- D6: run 0 14.3 → 8.0 ms.

This is not warm-up drift.

**Unstable counts.** 22/28, 18/28 and 15/28 in the three runs (`unstable:rel_iqr`), against 16/28 in round 1.

**Likely cause.** The workers were pinned to logical CPUs 70 and 72. Their SMT siblings are 30 and 32: I confirmed `thread_siblings_list` 30,70 and 32,72. The governor is `ondemand`.

**Effect on RSI-I margins.**
- The noise runs are 3 runs in about 20 minutes at load 3–9.
- `RSI_I_DESIGN-v1.md` §1.5 / OD-RSI-19 requires N = 10 runs in ≥ 3 windows.
- Half-widths of ±200–327 % (fit, D6, B16) would make non-inferiority vacuous.

**Fix:**
- Pin each worker to a physical core with an idle sibling, and fix or record the CPU frequency.
- Re-run.
- Label the M7 noise file a pilot, and make the N = 10 / 3-window baseline an explicit H-8 item.

### R2-2 (major): unstable timings are still used for claims, under an unregistered rule

- `perf_baseline.py:26` says unstable cases must not be used for claims.
- The addendum substitutes "same direction in all 3 runs". With 3 runs and a ratio near 1, that passes by chance about 25 % of the time.
- It claims `sweep_features_deg3` "slower (0.92×)" although the tool flags that case `within_noise` in all three runs.
- It claims derivative "≈ 0.7×" with a ±122 % half-width.
- The frozen §10 rule ("IQRs overlap or load change > 25 %", SINDY_BENCH_PROTOCOL.md:418) is neither applied nor amended.

**Fix:** apply the frozen rule, or amend §10 with an erratum. Drop the deg3 claim, and state direction only where the half-width exceeds 100 %.

### R2-3 (minor): memory deltas are lower bounds; `tracemalloc` is missing

- sindy's `rss_start` is already about 99 MB in fresh B/PDE workers, so the delta over setup is 0 whenever the workload stays under that high-water mark.
- "Comparable or smaller for ours in every case" therefore compares lower bounds.
- §10 requires traced allocations, and none are recorded.

**Fix:** record tracemalloc peaks per operation, or soften the claim.

### R2-4 (minor): OPT-16 is frozen `native-M3` without the capability; INT-10 evidence is a deferred-feature refusal

- `capability_rows.jsonl:85` (evidence "none found"): the relaxed iterate `coef_full_` is exposed neither natively nor by compat (audit l. 441). D4 passes only through a cap marker on an objective test.
- INT-10's second marked test is the OPT-18 inequality refusal, not a missing-extra error.

**Fix:** narrow the row texts (or expose the iterate), then regenerate the matrix.

### R2-5 (minor): perf report header and §10 alignment

- `m7_perf_baseline.md:3` still prints "Host load at start/end: None / None", although the JSON has [1.61, 4.58, 16.09] → [2.2, 3.2, 12.59].
- The header says CPUs 70–71, while the addendum used 70 and 72.
- No renderer is committed; the addendum tables were written by hand.

**Fix:** commit a renderer, fix the key and correct the header.

### R2-6 (minor): INT-03 evidence silently skips in public CI

- `.github/workflows/ci.yml` installs only sindy-dev (no sklearn), so both INT-03 tests skip.
- `./h ci` does not fail on skips.
- The workflow comment "No remote exists yet (D-0005)" is stale.

**Fix:** add a job with sklearn (or the replay env), or make that skip fail unless explicitly allowed.

### R2-7 (major, RSI-I v1 erratum): the transfer pool is smaller than the n the design costs

- `RSI_I_DESIGN-v1.md:126-127` fixes the transfer pool at "the next 16 tasks", one per transfer block.
- §5.3 (l. 414) and §9.2 cost single-contrast n up to 23 / 34 at central and high σ_d.
- At those σ_d the transfer rung can never reach its n. The ladder rule then makes it descriptive, while the cost and power tables count it as confirmatory.

**Fix:** in v1.1 with a decision record, size the pool at N_max, or bound n_t by the pool and update the costs.

### R2-8 (major, RSI-I tooling): the leak scanner detects much less than §3.3 claims

Helper evasion matrix: `tools/rsi/leakscan.py:89-98` covers 1 of 3 base64 alignments.

**Still detected:**
- canaries in `tmp/`, shell history and memory;
- commit messages;
- `git stash`;
- a separate git dir;
- `.npy` with a bytes dtype.

**Evade the scanner:**
- base64 at other offsets;
- hex, reversed or split tokens;
- UTF-16 / UTF-32 (a unicode `.npz`);
- gzip and compressed `.npz`;
- a bare repo not under a `.git` path component;
- the allowlisted `env/`;
- symlinks to sealed files;
- content after byte 64 MiB;
- stream-json-wrapped transcript fragments (newlines escaped, so the 6-line shingles never match).

`tests/rsi/test_leakscan.py:64-71` tests only aligned base64.

**Fix:**
- cover all alignments and encodings;
- decompress archives and git objects;
- detect git dirs by structure;
- hash `env/` instead of skipping it;
- flag out-of-root symlinks;
- scan large files in overlapping chunks;
- decode stream-json before shingling;
- add a test for each.

### R2-9 (major, RSI-I design): selective reads of sealed material are undetectable

- Record-level canaries catch only whole-record dumps. Reading `["seeds"]` or individual truth fields leaves no trace, and §3.3 (l. 325-326) declines value scans.
- The masks (H-2) and probes (H-6) are then the only defence.
- The design must say that a clean scan is weak evidence.

**Fix:** add fanotify/inotify access auditing of sealed paths during blocks, per-field canaries, and a co-occurrence scan for ≥ 3 outcome seeds within about 256 bytes.

### R2-10 (minor, RSI-I residuals)

1. B failure `id` and `exception_type` are free strings. No rule ties C–E `panel.protocol_id` to the feedback protocol. `cases[].metrics` is unconstrained. The R10 scope-overlap check uses string equality, not prefixes (validate.py:229).
2. `patch_scope: src/sindy/` admits non-.py files and docstrings, which form a note channel across session resets.
3. The infra-cause rule "≥ 3 consecutive failed requests" includes 429 and context-length errors that heavier arms cause.
4. After the pilot calibration (×1.5) the A-vs-B matched point (A at 2 M) drifts.
5. The evaluation-sandbox spec does not require the trial root to be absent or read-only during evaluation, or `/dev/shm` to be cleared between repeats.
6. Task-pool feasibility is unchecked: only about 8 modules reach 300 lines, against rung n up to 45 plus transfer, and the hybrid task source is unspecified.
7. Start-state and branching are inconsistent with docs/plans/M8.md:13-15 and :43.

### R2-11 / R2-12 (nits): see §C.6

### R2-13 (nit): stale status text and hash coverage of the frozen RSI-I artifacts

- `rsi_trial_schema.yaml:1-2` and `CONTINUOUS_TRACK.md:1-4` still say "candidate / not frozen". The former names a nonexistent `rsi_trial_schema-v1.yaml`.
- `tools/rsi/**`, the trial templates and `workflow/*` are not hashed in FREEZE_MANIFEST_v2, although they define what a trial sees.
- The dry-run evidence is stale: 82 files, `fd4c034e`, against 83 files, `88f0513f` at HEAD.

**Fix:** correct the headers in v1.1, add `tools/rsi/**` to the manifest, and rerun the dry run at the M7 tag.

### R2-14 (nit): schema does not enforce the pins

`effort` is not `const`, and `checkpoints` is neither required nor pinned. Also small RSI arithmetic slips:
- reviews +5 %: central 167 M against the stated 170 M;
- CPU-h per trial: 20, not "≤ 18";
- 110 blocks × 5 h ≈ 23 days, not 19.

## Could not check

- H-1..H-8 runtime behaviour (none exist), the task-generator candidate counts, and live prices.
- Perf timings on an idle host. The SMT-sibling explanation of R2-1 rests on topology and governor, not on a measurement.
- The full repository test suite. I ran `-m contract`, the bench and harness suites (all markers), and targeted tests; the lead's Full run is recorded at E0449–E0451.
- The 151 never-validated heuristic test links of the functionality audit.
- M6.5b rescoring at the reference scale (declared not done; E6).
