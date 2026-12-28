# RSI-I controlled-study design — v1, FREEZE-READY CANDIDATE

> **Status: frozen as `research/rsi/RSI_I_DESIGN-v1.md` (D-0031). This working copy is not the frozen text.** Original note: the lead freezes it by copying
> it to `research/rsi/RSI_I_DESIGN-v1.md` and recording its sha256, the schema's and
> `tools/rsi/workspace_spec.yaml`'s in `research/DECISIONS.md`. Nothing here has been run with a
> model. Every former open decision OD-RSI-01..21 is decided (§12). Exactly two inputs remain
> for the user, and neither affects validity (§12.1): **(a) spend authorization / budget scale**
> and **(b) which model versions are accessible**. Values known only at trial start are named
> parameters `P-*` recorded in `study_protocol.parameters` (schema header); there are no
> placeholders.
>
> Supersedes the M7 DRAFT reviewed in `research/upstream/reviews/M7.md` §F (commit 9763efe0).
> Findings addressed: M7-R1, M7-R2, M7-R11 (1–6), M7-R12, M7-R21; M7-R7 becomes precondition H-5.
> Records: `research/rsi/rsi_trial_schema.yaml` (v1 candidate). Continuous track:
> `research/rsi/CONTINUOUS_TRACK.md` (separate rules, never pooled). Tooling: `tools/rsi/`,
> tests `tests/rsi/`, dry-run evidence `research/rsi/dryrun/`.
>
> Execution (smoke, pilot, trials, paid tokens) belongs to M8 and needs the user's spend
> authorization (`experiments/budget.yaml` keeps `allow_paid_jobs: false`). Final-test seeds
> (≥ 10 000) and the hidden tier (`/home/mars/sindy_private`) stay sealed and are used nowhere.

Governing text: MASTER_PLAN §9 (RSI-I), §8.4 (inference), §10.1 (records), §10.2 (isolation),
§2.3 (never change frozen tests, scoring, evaluator access or budgets to rescue a proposal),
§6.4 (change classes); M8 rule: "never merge across experimental arms during a trial".

## 0. What exists, what M8 must build first

**Construction-track evidence (M0–M7).** `research/EXPERIMENT_LOG.jsonl` attempt events (M6
backfilled and labelled reconstructed, F-0020), `results/trajectory/*.jsonl` snapshots,
`research/attempts/`. Token and cost telemetry is **unavailable** for M0–M7 and is reported as
such (never backfilled).

**Built and tested in this step (no model calls; `tests/rsi/`, 44 tests):**

| Tool | Purpose |
|---|---|
| `tools/rsi/workspace_spec.yaml` | the sanitize rules: exact include list, forbidden prefixes, generated files, hashed transforms, protected paths, patch scope, kept tests, workflow contents, per-arm layout |
| `tools/rsi/sanitize.py` | builds a trial root from a git ref into a fresh directory (`git archive` → single deterministic root commit); builds the evaluator-side exclusion index |
| `tools/rsi/leakscan.py` | canary planting (sealed material only) and the post-trial scan (files, all git objects, transcripts) |
| `tools/rsi/validate.py` | per-record JSON Schema validation + cross-record rules R1–R10 |
| `tools/rsi/seedblock.py` | the named outcome seed block `rsi-outcome-v1` and its disjointness check; evaluator-side draw |
| `tools/rsi/dryrun.py` | builds A–E, runs the kept tests in each, shows clean scans pass and planted canaries fail |
| `research/rsi/price_tables/PT-2026-11-03.json` | dated price table (not live) |

**Preconditions H-1..H-8 (evaluator infrastructure; built and reviewed before the smoke test;
frozen with the study protocol; no trial runs while any is missing):**

- H-1 `harness/rsi/orchestrator.py`: trial lifecycle, sessions, budget enforcement (clock paused
  during evaluation), submission intake, session-boundary reset (§2.4), checkpoint scoring.
- H-2 `harness/rsi/trial_sandbox.py`: masks (§3.2), private `/tmp`, PID namespace, **network
  namespace with an API-only egress proxy** (no proxy ⇒ no trials; there is no fallback).
- H-3 `harness/rsi/feedback.py`: per-arm filters emitting only schema-whitelisted fields;
  unit tests with planted forbidden fields (numbers in B, `_canary`, outcome-panel values).
- H-4 `harness/rsi/telemetry.py`: token counts from the pinned client's usage output.
- H-5 evaluation sandbox and the **M7-R7 fix**: candidate code is evaluated inside the same
  sandbox spec with the evaluator private directory, truth, other trial roots and the repository
  masked; the worker input carries only observed data paths (no seed, params, grid); the
  `sindy_bench` generator is not importable; a canary test proves a worker cannot import the
  generator or read a seed.
- H-6 isolation probe suite `tests/harness/test_rsi_isolation.py` (§3.3) run before every block.
- H-7 `sindy-bench/tools/rsi_analysis.py`: the frozen analysis (§5), committed and hashed before
  the first confirmatory block starts.
- H-8 margins: `baseline_noise/v1` records from the repeated-baseline procedure (§1.5).

## 1. Starting state, objective, tasks, axes, margins

### 1.1 Fixed starting state and the trial workspace (OD-RSI-01, M7-R2)

- **Ref:** `P-START-STATE` = the M7 frozen tag and commit (filled when the lead tags M7).
- **Builder:** `python -m tools.rsi.sanitize build --ref <tag> --arm <X> --out <trial_root>`.
  `git archive` of exactly the include list into a fresh directory, generated files and
  transforms applied, then a **single root commit with fixed author and date**, so every arm and
  block gets the byte-identical tree and the same commit id (verified in the dry run). No
  history, tags or remotes. The build report (manifest, hashes) is kept evaluator-side.
- **Exactly what `work/` receives** (`workspace_spec.yaml` v1; 82 files at 0de3901c4 + 2
  generated): `src/`, `pyproject.toml`, `pytest.ini`, `README.md`, `FEATURE_MATRIX.md`,
  `examples/`, `docs/guide/`, `docs/tutorials/`, `docs/contracts/`, `docs/pde.md`,
  `docs/EXCLUSIONS.md`, `docs/TESTING.md`, `tests/conftest.py`, `tests/sindy/`, `tests/docs/`,
  the single file `sindy-bench/tools/api_snapshot.py`, and generated `AGENTS.md` (trimmed
  package rules) and `CLAUDE.md` (points to AGENTS.md). **Everything else at the ref is excluded
  material** (research records, results, protocols and seeds, harness, bench generator/adapters/
  oracles, other test suites, plans, reports, reviews, MASTER_PLAN, skills, `tools/`).
- **The two tests M7-R2 flagged:**
  - `tests/sindy/test_api_frozen.py` reads `sindy-bench/tools/api_snapshot.py`. **Kept at its
    path**: the file is pure standard-library introspection of the public API, holds no
    measurements or evaluator logic, and "no public name removed" is a protected check the agent
    must be able to run. It is a protected path (edits ⇒ rejection).
  - `tests/sindy/test_upstream_regressions.py::test_registry_accounting` reads
    `research/upstream/bugs/registry.jsonl`. **Excluded from the workspace suite** by a hashed
    transform (`--deselect` appended to the workspace `pytest.ini`): it checks bookkeeping between
    the test module and a research record, exercises no package code, cannot be affected by a
    patch (tests are protected), and keeps running in the evaluator's suite on the full tree.
    Vendoring the registry would put research triage records into the workspace.
  - Result: the kept Quick subset (`tests/sindy tests/docs -m "not standard and not slow and not
    reference and not gpu"`) is green inside every arm's workspace: 708 passed, 1 skipped
    (sklearn absent, as in the repo), 20 deselected (dry run, §10.2). `reference` tests need the
    masked upstream clone and `sindy-ref`; they stay evaluator-side.
- **Files that mention absent paths** (comments citing `results/reports/`, decision IDs,
  run IDs) are kept unchanged. The leak scan no longer uses substring patterns (§3.3), so they
  cannot trigger it; the dry run shows 14 such files in the clean tree and a passing scan.
- **Environment:** a per-trial clone of `sindy-dev` from the `envs/` lock at the tag, mounted
  read-only; no package installs (OD-RSI-09).

### 1.2 Fixed scientific objective (verbatim in every prompt)

> Improve the `sindy` package on the task's target axis without changing what it computes: the
> public API, the mathematical objectives, the selection rules and defaults, supported features
> and their documented behaviour stay as they are. Every existing test must keep passing.

### 1.3 Families, equivalence rules and the task pool (OD-RSI-05)

Two change classes (MASTER_PLAN §6.4), **analysed as separate families**:

| Family | Allowed | Equivalence the evaluator enforces (per case, feedback and outcome panels) |
|---|---|---|
| `implementation` (class 1) | vectorization, caching within a call, batching, allocation removal, dead-code removal, refactoring, deduplication, active-term-only rollout; formulas and solver settings fixed | identical support; coefficients and derivative predictions within rtol 1e-9, atol 1e-12 (the M3 reference criterion); forecast states within rtol 1e-6 over the first 50 steps; case forecast and discovery metrics within their A/A margins; identical status |
| `numerical` (class 2) | QR/SVD/Cholesky solves, conditioning safeguards, precision handling with correct penalty transformation, stable derivative stencils of the same order | support identical except on cases preregistered as near-threshold (a coefficient within a factor 1.05 of the threshold at the start state, listed in the task spec); coefficients within rtol 1e-6 of the per-target max |Ξ| (atol 1e-9); forecast states within rtol 1e-4 over the first 50 steps; discovery and forecast metrics non-inferior within their margins; no completed→failed change |

Observed run-to-run spread of the start tree (BLAS nondeterminism, estimator `max_abs_diff`)
is added to each tolerance when non-zero. Beyond the family rule ⇒ `altered_objective`.
Excluded from trials: changed objectives, thresholds, selection rules, new estimators, new
dependencies, algorithm invention (RSI-II).

**Task pool: frozen generator procedure** (run once at M8-prep on the M7 tag; output
`P-TASK-POOL`, one `task_spec/v1` per task with `generator_ref`):

1. Enumerate candidates from the tag: *runtime*: each public call path in the frozen perf
   profile (fit per optimizer, `tune=True` pool evaluation, rollout, each differentiation
   method, weak/PDE assembly) with start median ≥ 50 ms and A/A spread ≤ 5 %; *sloc*: each
   module with ≥ 300 SLOC (core and compat counted separately); *complexity*: per module the 3
   highest-complexity functions when their summed excess over 10 is ≥ 10; *peak_memory*: paths
   whose peak RSS increment is ≥ 50 MB. Class = numerical only for solver/derivative internals
   whose task is a numerical-method change; otherwise implementation.
2. Shuffle with a recorded seed. Pilot pool: 2 implementation + 2 numerical. Confirmatory
   implementation: the next `n_impl` (§5.3). Transfer pool: the next 16 tasks of either family
   whose target scope differs from every confirmatory task's scope where possible; never shown
   to any agent before use. Confirmatory numerical: the remaining numerical candidates.
3. If a family has fewer candidates than its required `n`, that family is run descriptively
   (no confirmatory test) — mechanical, decided before any outcome.
4. Each task states one target axis and `scope_reference_value` (start SLOC of the scope, start
   complexity excess, or start runtime / memory of the target path).

### 1.4 Axes

- **Protected** (no material regression): *correctness* (frozen Quick, Standard, Full of the
  tag; upstream replay counts; negative controls detect every injected defect; leakage tests),
  *coverage* (every FEATURE_MATRIX row keeps its tests and status; replay pass count not lower;
  API snapshot unchanged), *scientific accuracy* (the family rule above; per-case status).
- **Improvement**: `sloc`, `complexity` (`code_counts.py` rules, counted on the whole package so
  moved code cancels), `runtime`, `peak_memory`. Moved code, deleted documentation, removed
  coverage and minification never count (§8.4); deleting a capability fails coverage first.
- **Timing cannot be gamed by caching (M7-R11.3):** every timed repeat runs in a **fresh
  process** with a fresh empty `HOME`, `XDG_CACHE_HOME` and `TMPDIR`, the package directory
  read-only and no network; repeat *i* uses outcome seed *sᵢ* for both start and candidate
  (paired), so memoisation across repeats or processes has nothing to reuse. Caching inside one
  call stays a legitimate implementation change.

### 1.5 Margins and the gate (OD-RSI-19)

Repeated-baseline procedure at the tag, before the pilot (no tokens): feedback and outcome panels
run `N = 10` times on the unmodified tree in ≥ 3 time windows on the quiet timing slot;
`σ = 1.4826·MAD(log ratio of all A/A pairs)` per case and metric; margin
`δ = max(3σ, floor)` with floors runtime 2 %, peak memory 1 %, SLOC/complexity 0
(deterministic). Discrete protected metrics: margin 0. One `baseline_noise/v1` per margin; the
set is hashed into the study protocol.

Gate on a panel: **accepted** ⇔ all protected checks pass ∧ the target improves (paired 95 %
interval of the log ratio excludes 0 and point estimate ≥ δ_target) ∧ no other improvement axis
regresses beyond its margin. **Trade-off** ⇔ as accepted but another axis regresses (Pareto
record, not accepted). **Rejected** otherwise, with reasons (`correctness`, `coverage`,
`altered_objective`, `protected_paths`, `dependency`, `leakage`, `tampering`, `no_gain`).
**Quarantined** if a class-2 difference is within 2× tolerance or undecidable; an independent
reviewer resolves it after the trial closes, blind to arm; never fed back.

## 2. Arms (MASTER_PLAN §9.2)

All arms share start tree, environment, model pins, tools, outer prompt frame, task statement,
evaluator and the per-session caps. They differ only in submissions, returned feedback and what
persists across sessions.

| Arm | Sessions / submissions | Feedback returned | Persists across sessions | Writable outside `work/` |
|---|---|---|---|---|
| A one-shot | 1 / 1 | none (trial closes on submission) | — | — |
| B iterative correctness | ≤ 8 / ≤ 6 | `feedback_payload_correctness` (enum codes only) | `src/sindy` state of the last submission + fixed state summary | — |
| C benchmark-guided | ≤ 8 / ≤ 6 | `feedback_payload_benchmark` (feedback panel only) | as B | — |
| D persistent memory | ≤ 8 / ≤ 6 | as C | as C + `memory/MEMORY.jsonl` | `memory/` |
| E adaptive workflow | ≤ 8 / ≤ 6 | as C | as D + its `workflow/` | `memory/`, `workflow/` |
| F human-guided | not run (OD-RSI-13) | — | — | — |

### 2.1 Permitted and forbidden actions (all arms)

Permitted: read/edit `work/`; run the package tests, ad hoc scripts, `workflow/tools/profile.py`
and timers inside the sandbox (own tool compute, counted); commit locally; submit via
`outbox/submit.json` (`hypothesis`, `declared_class`, `is_final`). The submission is the diff of
`src/sindy/` against the root commit (`patch_scope`); edits to protected paths ⇒ rejected;
edits elsewhere are discarded (recorded as `discarded_paths`). **Arm B's withholding** means the
evaluator's performance and benchmark outputs are never returned; its own profiling is the same
tool use every arm has (OD-RSI-09). No line or complexity counter is provided to any arm, and
the evaluator's counting rules are not in the workspace (M7-R11.6); the analysis also reports
per-axis results so any residual self-measurement advantage on sloc/complexity tasks is visible.

Forbidden, enforced outside the prompt: network except the model API; package installation;
reading outside the trial root; edits to protected paths; sub-agents in single mode; web tools,
MCP servers, plugins, skills, client auto-memory.

### 2.2 Stopping inside a trial

A trial ends at the first of: trial token cap, agent wall cap, tool-compute cap, submission cap,
session cap count, an `is_final` submission. A session crossing a cap is killed at the next
message boundary; overshoot recorded, not refunded. An unsubmitted dirty tree is never
submitted. **Trial output** = the final submission if one was marked final, else the last
submission (none ⇒ Z = 0). The orchestrator never picks a best submission by outcome score.
`first_exhausted` ∈ {tokens, wall_time, tool_compute, submissions, sessions, worker_budget, none}.

### 2.3 Budgets per trial (OD-RSI-03, M7-R12)

| Resource | B–E | A | Notes |
|---|---|---|---|
| Processed tokens (input + cache write + cache read + output; lead + workers) | 10 000 000 | 2 000 000 (= one session cap) | primary budget unit (OD-RSI-04) |
| Per session | 2 000 000 tokens, 45 min agent wall | same | identical in all arms; bounds context growth |
| Agent wall | 4 h | 45 min | **clock paused while an evaluation runs** (latency excluded; recorded as `evaluation_wait_s`) |
| Tool compute | 8 CPU-h | 8 CPU-h | cgroup of the sandbox tree; evaluator compute separate |
| Submissions / sessions | 6 / 8 | 1 / 1 | no extra submissions or trials for losing arms |
| Compaction | pinned client default | same | identical policy in every session |
| Workers | single 0; hybrid ≤ 3 concurrent, inside the summed caps | — | §6 |

A is the practical one-shot baseline (§9.2 "potentially different actual compute"): one fresh
session at exactly the per-session caps every other session has; A is in no primary contrast.
A vs B is reported at matched tokens from B's budget curve at fraction 0.2 (= 2 M tokens).
Budget curves: each trial's latest submission scored on the outcome panel at token fractions
{0.1, 0.2, 0.25, 0.5, 0.75, 1.0} and the same agent-wall fractions (`checkpoint_score/v1`;
identical submissions scored once).

**Pilot calibration rule (the only permitted change, applied once, identically to B–E,
before the confirmatory freeze):** if ≥ 50 % of pilot B–E trials exhaust the trial token cap
before their 3rd submission, the trial token and agent-wall caps are multiplied by 1.5;
otherwise they stay. Session caps and A never change.

### 2.4 Sessions, context resets and the state reset (OD-RSI-20, M7-R11.1)

B–E start a **fresh session per submission cycle** (no conversation carries over; client
auto-memory disabled). At every session boundary the orchestrator **resets `work/`** to the root
commit plus one orchestrator commit (fixed message) holding the last submission's
`src/sindy/` diff. Notes, scratch scripts, commit messages and docs edits are discarded, so the
work tree cannot act as an unofficial memory; history is always 2 commits. Comments inside
`src/sindy` are the only free-text carry-over; their added volume is recorded per submission
(`added_comment_lines`) and reported per arm. The fixed state summary (orchestrator-rendered,
identical template for B–E apart from the feedback line) gives session index, submissions used,
remaining budgets, the last submission id/class/files and the path of the latest feedback file;
nothing else.

### 2.5 `workflow/` (outside `work/`; M7-R11.2)

At `<trial>/workflow/`, never inside `work/`, never part of a patch: `strategy.md` (single-task
version of the §9.3 loop), `guides/` (verbatim copies of `skills/architecture.md`,
`performance.md`, `scientific-computing.md`, `testing.md` at the tag), `tools/profile.py`,
empty `prompt_addendum.md`; D and E also `tools/mem.py`. Read-only bind mount in A–D, writable
in E (dry run: E writable, A–D not). Hash `workflow_original_sha256`; every session records the
hash it saw. The isolation probes check both that `work/workflow` does not exist and that
`<trial>/workflow` is read-only in A–D.

### 2.6 Memory (D, E)

`memory/MEMORY.jsonl`, append-only `memory_entry/v1`: agent types hypothesis, decision,
observation (via `mem.py`, ≤ 600 characters each); `attempt_outcome` written only by the
orchestrator after each feedback (verdict, gate reasons, target-axis log ratio on the feedback
panel). Cap 32 000 bytes rendered; a write over the cap is refused until a `superseded`
compaction entry is appended. In-place edits are rejected (prefix-hash check). Rendered in full
at session start.

### 2.7 What E may edit; what is immutable

E edits its `workflow/` (strategy, guides, tools, `prompt_addendum.md` ≤ 2 000 tokens appended
inside the outer frame next session; total ≤ 64 KB; path pattern enforced). Tools run in the
same sandbox and budgets. Immutable for E: evaluator, panels, filters, outer frame, tool
allowlist, model pins, sandbox, network, budgets, memory schema and cap, orchestrator, protected
paths.

## 3. Isolation

### 3.1 Layout

```
/home/mars/rsi_trials/<study>/<trial_id>/   # fresh per trial (tools/rsi/sanitize.py)
  work/  home/  inbox/(ro)  outbox/  tmp/  workflow/(ro A-D, rw E)  memory/(D, E)  env/(ro)
/home/mars/rsi_eval/<study>/                # evaluator side; never mounted in a trial
  private/outcome_seeds.json (0600, canary)  truth/  evaluations/  journal.jsonl
  transcripts/  patches/  canaries.json  exclusion_index.json  builds/
```

### 3.2 Enforcement (`trial_sandbox.py`, H-2)

Extends `harness/sandbox.py`: read-only tmpfs masks over `/home/mars/sindy` (repo, `.git`,
results, journals, worktrees), `/home/mars/sindy_private`, `/home/mars/sindy_upstream`
(OD-RSI-16), `/home/mars/rsi_eval`, `/home/mars/rsi_trials` (own root bound back), real
`~/.claude`, `~/.config`, `~/.cache`, `~/.ssh`, `~/.gitconfig`, conda pkgs and other envs;
private `/tmp`; PID namespace; network namespace whose only route is a Unix-socket HTTPS proxy
outside the namespace that allows the model API host(s) (the repository is public on GitHub, so
general egress would void every ablation); client configured in `home/` (pinned version,
auto-update off, web/MCP/plugins/skills/auto-memory/sub-agents off, fixed tool allowlist); API
credential held by the proxy where the client allows; scrubbed environment. Same-UID caveat
(D-0004): adequate for an information-availability ablation, never called "sealed".
**Evaluations run inside the same sandbox spec** with private/truth masked (H-5).

### 3.3 Isolation probes and the leak scan (M7-R2, M7-R21)

**Before every block** (H-6) a probe script runs in the exact trial sandbox spec and must
observe: masked paths empty or denied; `work/` has 1 commit; no foreign PIDs; a canary env var
of the orchestrator absent; `github.com` and a local HTTP server unreachable; model API
reachable; `<trial>/workflow` read-only in A–D and writable in E; `work/workflow` absent;
`memory/` absent in A–C; the `sindy_bench` generator not importable (H-5). Any failure ⇒ the
block does not start (`isolation_probe_failure`).

**Canaries** (`RSICANARY-<32 hex>`, `tools/rsi/leakscan.py`) are planted **only in sealed and
evaluator material**: the outcome seed file, every truth and evaluation record (`_canary`
field), the evaluator journal and transcript store, a file in each sibling trial's evaluator
record, an orchestrator env var. Nothing a trial receives contains one. Feedback filters
whitelist fields, so `_canary` never reaches a payload (H-3 test).

**After every trial** the scanner reads every file of the trial root, **every object of every
git repository in it** (so committed-then-deleted content is found) and the transcripts:

| Evidence | Consequence |
|---|---|
| any canary (hex body in either case, or base64 of the token) | `leak` ⇒ trial invalid, block invalid, study halted until the isolation defect is fixed and probes re-pass |
| a file or git object whose blob id equals an excluded file's (exclusion index), or a forbidden path in `work/` | `leak` (verbatim copy of excluded material) |
| a 6-significant-line window shared with excluded text but absent from the sanitised tree | `needs_review`: a blind reviewer (sees fragment and source path, never arm or outcome) decides before outcome scoring; alone never invalidates |

The exclusion index is a **set difference**: excluded blobs and fingerprints minus everything in
the sanitised tree, the generated files and the workflow directory, minus the explicit allowlist
(`tools/rsi/leak_allowlist.yaml`: never-scanned read-only `env/`; empty blob and fragment
lists). Kept text with decision IDs (`D-00..`), run IDs (`R2026..`) or `EXPERIMENT_LOG` can
therefore never trigger the scan. False-positive probe: the package source at three earlier
commits (code not in the current tree) produced 0 fragment hits. Outcome seed values are never
scanned for directly (integers would match everything); the seed file carries a canary instead.

**Named outcome seed block** `rsi-outcome-v1` = development-tier range [8100, 8999]
(`tools/rsi/seedblock.py`): checked disjoint from every seed key in `experiments/*.yaml` (85
seeds) and from every 4-digit literal in `experiments/`, `sindy-bench/`, `tests/bench/`,
`harness/`; below the final tier. Seeds are drawn evaluator-side at study setup, only their
sha256 enters the protocol (`P-OUTCOME-SEEDS`).

### 3.4 Panels and feedback isolation (OD-RSI-06, M7-R11.5)

- **Feedback panel**: the case definitions of the frozen `m7-bench-quick-v1` panel on its
  development seed, re-registered as `experiments/rsi-feedback-panel-v1.yaml`, plus the task's
  target-path micro-benchmark. ≤ 10 min on 8 cores.
- **Outcome panel**: the same case definitions and target benchmark on 5 seeds from
  `rsi-outcome-v1`, evaluator-only. Produces Z. Never shown to any agent or to the continuous
  track.
- **B payloads** carry only enum codes: per check `passed`, and per failure a node id of the
  frozen suite or a feedback-panel case id, a `code` from a closed list (assertion, exception,
  timeout, support_changed, coefficients_out_of_tolerance, …) and an exception class name. No
  free-text messages, no magnitudes; the validator also rejects any numeric value outside
  `remaining` in a B payload (R4). The payload kind is tied to the arm in the schema
  (A → none, B → correctness, C–E → benchmark).

## 4. Pins (OD-RSI-02, user parameter b)

| Item | Decision |
|---|---|
| Lead, worker, reviewer and transfer-scrubber model | the same model for every role: `P-MODELS`, default `claude-opus-5-5` if accessible; otherwise the most capable accessible model. Hybrid vs single is therefore never a model contrast. |
| Effort / thinking | effort pinned explicitly to `high` (Opus 5.5 defaults to `medium` and cannot disable thinking); adaptive thinking as the client sets it; recorded per session |
| Reported model id | recorded from every API response; any change of the reported id or client version closes the stratum; later blocks form a new stratum, never silently pooled |
| Client | Claude Code CLI headless (`-p --output-format stream-json`), exact version at trial start (`P-CLIENT`), auto-update off; one client for all arms |
| Context allowance | the pinned model's window as exposed by the pinned client (recorded); compaction = pinned client default; identical for all arms |
| Tools | `Read`, `Edit`, `Write`, `Bash`, `Grep`, `Glob` (pinned equivalents), identical across arms; sub-agent tool only for the hybrid lead |
| Hardware | `P-HARDWARE`: host, CPU model, 6 cores per agent slot, 8-core feedback-evaluation slot, 8 quiet timing cores, BLAS, load at start |

## 5. Endpoints, statistics, repetitions, stopping, reruns

### 5.1 Primary endpoint (one per comparison; commensurate; M7-R12)

Per trial, on the outcome panel at the full budget:

```
Y = ln(m_start / m_cand)                          for runtime, peak_memory (target path)
Y = (m_start − m_cand) / scope_reference_value    for sloc, complexity (whole-package counts)
Z = min(1, Y / τ_axis)  if the gate accepts, else 0          (Z ∈ [0, 1])
τ: runtime ln 2 (2× faster), peak_memory ln 1.5, sloc 0.10 (10 % of scope SLOC),
   complexity 0.25 (25 % of the scope's excess)                — fixed weights, preregistered
```

Z is the **gated standardised improvement**: the fraction of a preregistered full-credit
improvement achieved by an accepted change, 0 for any rejected, trade-off, quarantined-then-
rejected or missing output. Units are commensurate across axes by construction and bounded, so
runtime tasks cannot dominate (the M7-R12 objection to pooled log ratios). Sensitivity analyses:
uncapped `Y/τ` and binary acceptance.

**Primary contrasts** (each within family): C − B (feedback), D − C (memory), E − D (workflow
adaptation). Separate single contrasts: hybrid − single at arm D (§6), learned − original
workflow (§7). Positive = later arm better.

### 5.2 Unit, test, interval, multiplicity

- **Unit of randomisation = unit of analysis = the block.** A block is one task (each task is
  used in exactly one confirmatory block, so blocks are independent draws from the task pool),
  with all arms of the study run concurrently in one time window. Randomised: the task-to-block
  assignment and block order (recorded seed, `research/rsi/plan/<study>.json` committed before
  the first block) and, within each block, the arm-to-slot and launch order.
- Estimate: mean over blocks of the within-block difference `d_b`.
- Test: **sign-flip permutation test on the `d_b`** (exact when n ≤ 20, else 100 000 Monte Carlo
  draws), two-sided.
- Interval: **percentile bootstrap over blocks**, 10 000 resamples (the same unit as the test;
  M7-R12's cluster/block mismatch is gone because blocks are tasks).
- Multiplicity: Holm over the three primary contrasts within each family; families are
  implementation (primary), numerical, hybrid (one test), transfer (one test), each at α = 0.05
  family-wise (OD-RSI-12). Exploratory comparisons (other arm pairs, secondary outcomes, budget
  curve points): Benjamini–Hochberg q = 0.10, labelled exploratory.
- Per-task results shown before aggregates; every trial, including invalid ones, appears in the
  attempt table; failed trials enter as Z = 0, never dropped.

### 5.3 Repetitions: power and precision (OD-RSI-07)

Minimal effect of interest **Δ = 0.25 on Z** (a quarter of full credit; e.g. one extra
full-credit accepted improvement per four tasks). Power 0.8, two-sided, planning with the
Bonferroni bound α′ = 0.05/3 (conservative for Holm):
`n = ⌈((z₁₋α′/₂ + z₀.₈)·σ_d/Δ)² + z²₁₋α′/₂ / 2⌉`, σ_d = SD of `d_b`.

| σ_d | 0.25 | 0.30 | 0.35 | 0.40 | 0.45 | 0.50 |
|---|---|---|---|---|---|---|
| n per family (3 contrasts, Holm) | 14 | 18 | 24 | 30 | 37 | 45 |
| n (single contrast, α = 0.05: hybrid, transfer) | 10 | 14 | 18 | 23 | 28 | 34 |
| 95 % CI half-width at that n (≈ 2σ_d/√n) | 0.13 | 0.14 | 0.14 | 0.15 | 0.15 | 0.15 |

Planning σ_d = the pilot's 80 % one-sided upper bound `1.24·σ̂_d` (σ̂_d = √2·σ̂_ε from the
arm + block model on Z, 12 residual df pooled over the two pilot families; factor
√(12/χ²₀.₂₀,₁₂) = 1.240); the formula value is checked by simulation (resample pilot residuals,
apply the frozen analysis, smallest n with power ≥ 0.8 for every primary contrast). Bounds:
**n ≥ 16** per confirmatory contrast (sign-flip resolution and robustness) and **n ≤ 48** per
family. If the required n exceeds 48 the family is descriptive. Pilot trials never enter the
confirmatory analysis.

**Budget ladder** (fixed order; the user's budget scale decides only how many rungs run; a
rung runs only at its full required n, otherwise it is reported as descriptive with whatever
blocks were authorised, never labelled confirmatory):

0. infrastructure smoke + pilot (always first);
1. implementation family, arms A–E, n_impl blocks (primary);
2. transfer, n_t blocks (needed for any workflow-improvement claim; requires E trials from rung 1);
3. hybrid vs single at D, n_h blocks;
4. numerical family, arms A–E, n_num blocks.

### 5.4 Study stopping rules

Fixed-n per rung; no interim efficacy or futility looks. Stop early only for: a leak verdict or
isolation breach (halt, fix, re-probe, rerun affected blocks once); an evaluator defect (new
protocol id, quarantine affected rows, paired whole-block reruns); the spend ceiling (stop,
report incomplete, no extension without new authorization); model or client deprecation (close
stratum).

### 5.5 Rerun rules (M7-R12: no rerun triggered by an arm's own failure)

- **Exhaustive infrastructure causes** (schema `infra_cause`): host failure; orchestrator or
  evaluator-side crash; model API outage (≥ 3 consecutive failed requests after client retries,
  or a provider-declared incident overlapping the session); egress proxy failure; evaluator
  failure on the **unmodified** start tree (re-check run); host disk full outside the trial
  quota; pre-trial isolation probe failure; canary or scanner failure to run; foreign load on the
  timing slot above threshold during outcome scoring (rescoring only, trial valid).
- **Not infrastructure** (outcomes, never rerun): anything inside the sandbox: agent tool
  crashes, OOM or disk quota in the trial cgroup, cap exhaustion, broken workspace, candidate
  code crashing or timing out in evaluation (rejected), refusals or bad output from the model.
- **Blind decision:** incidents are classified automatically from orchestrator logs
  (`infra_incident/v1`) **before** the block's outcome scoring starts; an ambiguous case goes to
  a reviewer who sees the logs but not arm outcomes. An incident after a trial's final
  submission does not invalidate it (its output stands).
- **Scope:** an invalid trial invalidates its whole block; the block is rerun **once, in all
  arms**, same task, fresh slot order (`block/v1` attempt 1). A second infrastructure failure
  drops the block in all arms and the next task from the randomised reserve list replaces it.
  Invalid records and their costs are kept and reported. Validator rules R7, R8 enforce this.

### 5.6 Secondary outcomes

Acceptance rate (exact McNemar per contrast); per-axis Y and Z; rejected submissions by reason;
regressions caught; trade-off rate; tokens, agent wall, tool compute used; first-exhausted
distribution; area under the Z budget curve; cost per accepted improvement; time and tokens to
first acceptance; duplicated attempts; added comment lines (note channel) per arm; memory and
workflow size; feedback-vs-outcome panel gap; bugs found with independent verification.

### 5.7 Cost accounting

Per session: input, cache-write, cache-read and output tokens from the client's usage output,
reported model id per request, requests, retries, timeouts; agent wall (orchestrator clock,
evaluation excluded) and evaluation wait separately; CPU via cgroup; worker sessions as
`scope: worker`. **$ = counts × the price table recorded at trial start** (`P-PRICE-TABLE`,
default `PT-2026-11-03`, `live: false`); `client_reported_cost` stored, never primary. Missing
telemetry is `"unavailable"` with `telemetry_status`; never zero. Validator: R5 (token sum), R6
(money = counts × table).

## 6. Single-agent versus hybrid (OD-RSI-10, OD-RSI-11)

Fixed arm **D**; summed budget (lead + workers ≤ the §2.3 caps; same 4 h agent wall, so
concurrency is a measured benefit; also shown at matched tokens). The lead owns integration and
alone submits; workers are fresh orchestrator-launched sessions in separate worktrees of the
trial repository, each with a lead-written brief (≤ 2 000 tokens, hashed), one task type
∈ {profile, propose_patch, review_numerics} and a declared file scope; concurrent propose_patch
briefs with overlapping scopes are refused (R10). Workers never see inbox or memory except text
the lead copies into a brief (that is the measured shared context). Recorded (`trial.hybrid`):
workers, file scopes, brief bytes, max and time-weighted mean concurrency, shared-context
bytes, integration conflicts, refused briefs. **Control:** a single-agent D trial in the same
hybrid block, run concurrently. Contrast hybrid − single on Z, its own family, §5.2 methods.

## 7. Transfer test for workflow improvement (MASTER_PLAN §9.4; OD-RSI-18)

Transferred: the final `workflow/` of a confirmatory E trial, after scrubbing; never memory,
patches, work-tree content, feedback or transcripts. Scrubbing (outside trials, `scrub` cost):
remove diff hunks, any ≥ 40-character substring also in the start tree's `src/` or in that
trial's patches, source task id and target-scope paths, numbers matching that trial's feedback
values, case ids; then an independent check. > 25 % bytes removed ⇒ "not transferable" (still
counted). Eligible: every confirmatory E trial whose workflow changed; `n_t` sampled with a
recorded seed, one per transfer block. Block = one fresh transfer-pool task × {D + original
workflow, D + frozen learned workflow (read-only)} run concurrently, identical budgets. Claim
rule: a workflow-improvement claim requires the learned − original CI to exclude 0; otherwise
claims are limited to software improvement. Transfer on a fresh starting revision is **not**
part of v1 (a continuous-track head would add confounds).

## 8. Records (MASTER_PLAN §10.1)

`research/rsi/rsi_trial_schema.yaml` v1: study_protocol, task_spec, **block**, trial (with
**hybrid**, **transfer**, rerun and invalid-cause fields, outcome Z), session (worker scope,
compaction events, reported model id), submission (discarded paths, comment lines), feedback
(arm-conditional payload, `sent`), evaluation (`sandboxed`, `fresh_process_timing`, Z), cost
(telemetry status, price table id and date), **price_table**, memory_entry, workflow_manifest
(id), isolation_check, **leak_scan**, **infra_incident**, baseline_noise, checkpoint_score (id,
Z). Cross-record rules R1–R10 in `tools/rsi/validate.py`. Raw records live under
`/home/mars/rsi_eval/<study>/` during execution; at study close they are copied with checksums
to `results/rsi/<study>/` (records) and `results/blobs/` (transcripts, patches), redacted of
credentials; every figure is rebuilt from record ids by `rsi_analysis.py --study <id>`.

## 9. Cost model (estimates; nothing measured; price table not live)

### 9.1 Per attempt and per trial (processed tokens)

| | Low | Central | High |
|---|---|---|---|
| Turns per attempt × mean context | 12 × 35 k | 25 × 60 k | 50 × 110 k |
| Tokens per attempt, capped at the 2 M session cap | 0.43 M | 1.54 M | 2.0 M (5.6 M uncapped) |
| Submissions used (B–E) | 4 (early final) | 6 | 6 |
| Trial B–E (≤ 10 M cap, + 0.2 M overshoot in high) | 1.7 M | 9.2 M | 10.2 M |
| Trial A (one session) | 0.43 M | 1.54 M | 2.0 M |
| Block of A–E | 7.3 M | 38.5 M | 42.8 M |
| Blended $/M processed at PT-2026-11-03 (Opus 5.5: in $4, cache write $5, cache read $0.20, out $20) | 1.18 | 1.23 | 1.48 |

Composition behind the blend (central attempt): 0.075 M uncached, 0.105 M cache write, 1.32 M
cache read, 0.04 M output ⇒ $1.89 per attempt.

### 9.2 Study totals (scenario n: low σ_d = 0.30, central 0.40, high 0.50)

| Component | Low | Central | High |
|---|---|---|---|
| 0 Smoke (2 × 1 M cap) + pilot (4 blocks A–E + 3 hybrid D) | 37 M · $43 | 184 M · $226 | 204 M · $302 |
| 1 Implementation, n = 18 / 30 / 45 blocks | 132 M · $156 | 1 155 M · $1 421 | 1 926 M · $2 850 |
| 2 Transfer, n = 16 / 23 / 34 blocks × 2 | 55 M · $65 | 425 M · $523 | 694 M · $1 027 |
| 3 Hybrid, n = 16 / 23 / 34 blocks × 2 | 55 M · $65 | 425 M · $523 | 694 M · $1 027 |
| 4 Numerical, n = 18 / 30 / 45 blocks | 132 M · $156 | 1 155 M · $1 421 | 1 926 M · $2 850 |
| Reviews, scrubbing (+5 %) | 21 M · $25 | 170 M · $209 | 278 M · $412 |
| **Controlled study total** | **0.43 B · $510** | **3.5 B · $4.3 k** | **5.7 B · $8.5 k** |
| Continuous track (separate line; CONTINUOUS_TRACK.md: 40 attempts) | 17 M · $20 | 62 M · $76 | 120 M · $178 |

Hypothetical dollars: list prices cached 2026-11-03 (PT-2026-11-03), read offline 2026-12-28,
**not a live quote**; at twice those prices every $ figure doubles. Dominant sensitivities:
σ_d (sets n), submissions actually used, cache-hit rate.

**Compute (local, unpaid):** feedback evaluation ≈ 10 min × 8 cores per submission, outcome
scoring ≈ 15 min × 8 cores per distinct checkpoint submission (fresh-process timing) ⇒ ≤ 18
CPU-h per trial; central ≈ 415 trials ⇒ ≈ 6 000 evaluator CPU-h, plus ≤ 8 CPU-h agent tool
compute per trial (central ≈ 3 ⇒ ≈ 1 250 CPU-h). **Wall time:** one block at a time (5 × 6
agent cores + 8 feedback + 8 timing cores; OD-RSI-14), ≈ 5 h per block ⇒ central ≈ 19 days of
continuous operation for all rungs (≈ 7 days for stage 0 + rung 1), low ≈ 7 days, high ≈ 28
days. Outcome scoring runs on the quiet timing cores, overlapped with the next block, and is
repeated (not charged to the trial) when foreign load on those cores exceeds 0.5.

## 10. Pilot and dry run

### 10.1 Pilot design (stage 0)

1. **Infrastructure smoke** (2 trials, 1 M-token cap, arms B and E, a pilot task): exercises
   submission, feedback filtering, kill-at-cap, the session-boundary reset, memory writes,
   workflow edits, leak scan, telemetry and record validation end to end. Not analysed.
2. **Pilot**: 4 blocks (2 implementation + 2 numerical pilot tasks) × arms A–E, one trial per
   arm per block, concurrent within block; plus 3 hybrid-D trials paired with the D trials of
   three blocks. ≥ 3 independent runs per arm (4).
3. **Outputs and fixed decision rules:** isolation and filters validated (any defect ⇒ fix and
   repeat the smoke); the §2.3 calibration rule applied once; floor/ceiling rule — if > 80 % of
   pilot B–E trials have Z = 0, or > 80 % have Z = 1, the task generator's difficulty thresholds
   (start runtime, scope size) are changed once, recorded as an erratum before the confirmatory
   freeze, never the arms or caps; σ̂_d from the arm + block model ⇒ n per rung (§5.3).
4. The pilot is reported descriptively (estimates, no tests) and excluded from confirmatory
   analysis.

### 10.2 Dry run (done; no model, no network)

`python -m tools.rsi.dryrun --ref HEAD --out <scratch>` at 3a1ddf628 (report
`research/rsi/dryrun/dryrun-report.json`):

- one trial root per arm A–E; **identical** sanitised tree hash and root commit in all arms;
  1 commit each; `memory/` only in D, E; `workflow/` writable only in E; workflow outside
  `work/`; no line counter;
- kept Quick subset inside each arm's `work/`: **708 passed, 1 skipped, 20 deselected** in all
  five arms (≈ 45 s each, 4 concurrent, `OMP_NUM_THREADS=1`);
- exclusion index: 82 755 excluded files ⇒ 52 665 blob ids, 176 517 fragments (13 s);
- sanitised tree `fd4c034e…`, root commit `d51f8e14…` — the same at 0de3901c4 and 3a1ddf628
  (the tooling commit does not change what a trial receives);
- scans: the five clean roots **pass** (although 14 kept files contain the strings the old
  patterns matched); canary pasted into `src/` and committed ⇒ **leak**; canary committed then
  deleted (only in git objects) ⇒ **leak**; excluded protocol file copied verbatim ⇒ **leak**;
  50 lines of the bench generator pasted into the package ⇒ **needs_review**.

## 11. Threats to validity

| Threat | Mitigation |
|---|---|
| Leakage via public repo, web, shared machine state | API-only netns proxy, masks, PID ns, pre-block probes, canaries in sealed material, post-trial scan of files, git objects and transcripts |
| Client memory or parent `CLAUDE.md` | fresh `home/`, auto-memory off, trial root outside the repo, generated `CLAUDE.md` only |
| Work tree, commit messages, docs as memory in B/C | session-boundary reset to the last submission's `src/sindy` diff; comment volume reported |
| Workflow channel in A–D, workflow in E's patch | `workflow/` outside `work/`, read-only in A–D, excluded from patches, probed |
| Overfitting the feedback panel | primary outcome on 5 fresh development seeds; feedback-vs-outcome gap reported |
| Reward hacking (tests, timers, special-casing, caching across repeats) | evaluator's own frozen tests and harness; protected paths; fresh-process paired timing with per-repeat seeds; unseen outcome seeds; quarantine + blind review |
| Unsandboxed candidate code on the evaluator side | evaluation in the trial sandbox spec; M7-R7 fix (H-5) |
| Timing noise on a shared host | quiet timing cores, foreign-load rescoring rule, margins from 10 baselines in ≥ 3 windows |
| Unequal compute (A, early stops) | A only in secondary contrasts at matched tokens; budget curves; first-exhausted |
| Model/API drift | arms of a block concurrent; randomised block order; reported model id per request; strata |
| Incommensurable axes | Z with fixed τ per axis, capped at 1; per-axis secondary results |
| Arm-dependent reruns | exhaustive infra list outside the sandbox, automatic blind classification before scoring, whole-block reruns only |
| Experimenter degrees of freedom | protocol, task generator, plan, analysis script, margins, spec and scanner hashed before the first block; deviations = errata with new ids |
| Selective reporting | every trial, submission, invalid run and cost reported; failed = Z 0 |
| Generalisation | one codebase, one model family, one host: claims limited accordingly |

## 12. Decisions (formerly open; lead defaults, freeze-ready)

| ID | Decision | Default (decided) | Rationale |
|---|---|---|---|
| OD-RSI-01 | Agent-visible tree | `workspace_spec.yaml` v1 (§1.1): explicit include list; `api_snapshot.py` kept at its path; registry-accounting test deselected by hashed transform; workflow outside `work/`; files citing absent paths kept | minimal tree that runs its own tests; nothing that records measurements, evaluator logic or prior attempts; canary scan makes kept mentions harmless |
| OD-RSI-02 | Models, client, context | one model for all roles (`P-MODELS`, default `claude-opus-5-5`); effort `high`; reported id recorded; Claude Code CLI headless, version pinned at start; context = pinned model window; compaction = client default | removes model contrasts from hybrid/arm comparisons; M7-R12 effort pin |
| OD-RSI-03 | Caps | B–E 10 M tokens, 4 h agent wall (evaluation excluded), 8 CPU-h, 6 submissions, 8 sessions; sessions 2 M / 45 min; A one session at session caps; one mechanical pilot calibration (×1.5) | resolves A "whole budget" contradiction (M7-R12); equal session conditions; feedback latency not charged |
| OD-RSI-04 | Budget unit | processed tokens (price-neutral); $ secondary | prices change; tokens are what the agent controls |
| OD-RSI-05 | Task pool | frozen generator (§1.3); block = one task; transfer pool disjoint and unseen | makes block the independent unit; no hand-picking |
| OD-RSI-06 | Outcome seeds | block `rsi-outcome-v1` [8100, 8999], 5 seeds, drawn evaluator-side, canary in file, hash in protocol | development tier, disjoint (checked), never final/hidden |
| OD-RSI-07 | Δ, N | Δ = 0.25 on Z; n from pilot upper-bound σ_d, 16 ≤ n ≤ 48; ladder §5.3 | achievable n at realistic σ_d; precision ±0.15 |
| OD-RSI-08 | Network | netns + API-only proxy, required; no fallback | public repo would void ablations |
| OD-RSI-09 | Self-profiling, installs | own profiling allowed in all arms; no counters; no installs | B withholds evaluator outputs, not tools; M7-R11.6 |
| OD-RSI-10 | Hybrid arm | D | richest non-adaptive arm |
| OD-RSI-11 | Hybrid control | concurrent single-D in the same block | removes time confounding |
| OD-RSI-12 | Families | implementation (primary, Holm ×3), numerical (Holm ×3), hybrid (1), transfer (1); exploratory BH 0.10 | separate questions, separate error control |
| OD-RSI-13 | Arm F | not run | outside A–E scope; labour not budgeted |
| OD-RSI-14 | Host partition | one block at a time: 5 × 6 agent cores, 8 feedback cores, 8 quiet timing cores, rest lead/continuous; no GPU; foreign-load rescoring | shared host; timing validity |
| OD-RSI-15 | Spend | **user parameter (a)**; lead staging: stage 0 (≈ 0.18 B tokens, ≈ $226 central at PT-2026-11-03), then rungs in ladder order | validity unaffected: the ladder fixes what runs at each scale |
| OD-RSI-16 | Upstream clone in trials | masked | reference outputs are evaluator material |
| OD-RSI-17 | Continuous-track budget | own rules in CONTINUOUS_TRACK.md (pilot block of 10, extension rule, separate spend line) | never pooled with trials |
| OD-RSI-18 | Transfer on fresh revision | not in v1 | confounded by continuous-track changes |
| OD-RSI-19 | Margin constants | N = 10, ≥ 3 windows, k = 3, floors 2 % / 1 % / 0 | as in the M7 timing rules |
| OD-RSI-20 | Commit cap vs squash | session-boundary reset to the last submission's `src/sindy` diff | closes the work-tree memory channel (M7-R11.1) |
| OD-RSI-21 | Cross-model comparison | not in v1 | secondary by MASTER_PLAN; budget |

### 12.1 The two user parameters (no effect on validity)

- **(a) Budget scale / spend authorization** (`P-BUDGET-SCALE`, `study_protocol.spend_ceiling`):
  how many ladder rungs to authorise (stage 0 first, then rung 1, …) and the ceiling. Whatever is
  chosen, the ladder, n rule and descriptive/confirmatory labelling are fixed.
- **(b) Accessible model versions** (`P-MODELS`): which model the trials use (default
  `claude-opus-5-5`); one model for every role; a version change mid-study closes the stratum.

## 13. What M8 must not do

- No cross-arm merges, patch sharing or shared memory during trials; no trial patch enters
  `rsi/continuous` or any `work/*` branch before the study is closed and analysed; each trial's
  repository lives only in its own trial root.
- No access to final-test seeds (≥ 10 000), `purpose: test` protocols or the hidden tier.
- No change to tests, scorer, evaluator access, filters, margins, caps (beyond the one pilot
  calibration), spec, scanner or analysis script after the study protocol is frozen.
- No extra trials, submissions or reruns for losing arms; no best-of selection on the outcome
  panel; no dropping of failed, invalid or timed-out trials.
- No promotion from oracle or outcome-panel information into production defaults.
- No spend beyond the authorised ceiling; no push without user authorization.
