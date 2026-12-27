# Master plan for a modern SINDy package and SINDy-Bench

**Execution contract v2.0 · Research and engineering · Install as MASTER_PLAN.md at the repository root**

Working paper title: *SINDy Revisited: A Modern Framework and Comprehensive Benchmark for Equation Discovery and Forecasting*

**What changed in v2.** A full upstream checkout, a reproducible feature inventory, upstream test accounting and independent review are now mandatory. A package installation alone cannot close M1. The first autonomous work block covers M0–M2. Report the backend recommendation at that boundary. Continue into M3 when the chosen dependencies are already authorized. A dispatch that explicitly limits the first block to M2 takes precedence.

## 1. Mission and decisions

Build a sparse identification of nonlinear dynamics (SINDy) package that researchers choose because ordinary tasks are easy, the mathematics is visible, and results are trustworthy. Deliver an independently usable public benchmark that establishes when different SINDy variants work. Treat equation discovery and forecasting as equally important scientific tasks.

The main paper combines the software contribution with **Re-benchmarking SINDy Algorithms and Variants**. Study agent-assisted software improvement (RSI-I) as a rigorous supporting contribution. Keep the project independent of other research programs. Reserve autonomous invention of new SINDy algorithms (RSI-II), including new uses of regression residuals, for future work.

| Decision | Execution rule |
|---|---|
| New implementation | Build a new core and a thin compatibility layer. Use PySINDy as an external reference only. Never call it to implement package functionality. |
| Coverage | Prioritize useful common capabilities. Omit low-value legacy behavior deliberately. Publish a versioned coverage matrix. No claim of universal drop-in compatibility. |
| Architecture | Fix user-facing behavior, evaluation rules and scientific constraints. Give the agent freedom to redesign internals, including replacing its own earlier designs. |
| Backend | Test a Torch-first design against NumPy/SciPy before committing. GPU support and differentiability are distinct questions. |
| Multiple trajectories | Support shared equations, independent fits and shared support with separate coefficients for ODEs and PDEs. Exclude personalization. |
| Improvement | Separate implementation, numerical solver and algorithm changes. Allow all three in development. Hold scientific algorithms fixed in RSI-I. |
| Benchmark | Build a reusable public suite with external adapters. Limit the main comparison to SINDy and relevant forecasting controls. |
| Agent operation | One persistent lead, optional independent workers, interchangeable model providers, reproducible single-agent mode. |
| Publication | Deliver software of publishable quality and seek strong scientific results. Keep agent research secondary. |

**Status convention.** These decisions are fixed. Names such as `sindy`, paths below, pilot sizes, numerical thresholds and command spellings are implementation defaults. Adopt them unless an existing repository convention or pilot result justifies a documented adjustment. Freeze each experimental protocol before collecting its confirmatory data. The examples specify interfaces to build. This document does not assert that any code or benchmarks already exist.

## 2. Start here and resume here

### 2.1 First session

1. Read this file, applicable repository instructions, README, package metadata, CI and existing work logs. Inspect the current branch, uncommitted work, available hardware, resource limits and installed tools. Never overwrite user changes. In an empty designated project directory, initialize local version control if needed.
2. Map existing files to the responsibilities in section 3. Preserve useful infrastructure. Add a short pointer to this plan in the repository's agent instructions. Record conflicting requirements and follow higher-priority instructions.
3. **Before the first implementation edit**, record the starting revision or empty-tree identity, environment, model and prompt versions where available, task, scope, start time and compute authorization. A manually written first event is sufficient. Keep this record even if building the harness fails.
4. Create the decision log, capability matrix, milestone ledger and experiment journal. Start a local work branch. Define the boundaries between development, validation, final testing and hidden evaluation. Never put private cases or credentials in the working tree.
5. Implement the smallest working runner in M0. Acquire the full upstream history and execute the audit in section 4.1. Obtain an external reference measurement in M1 before optimizing the new package. Proceed to the backend pilot. Do not start with a broad rewrite or an expensive sweep.
6. Work through the first unmet milestone gate in section 4. Continue through subsequent gates while resources and permissions allow. A plan, a passing import and a proposed benchmark are insufficient to mark a milestone complete.

### 2.2 Every subsequent session

Read `research/NEXT.md`, the current ledger, latest decisions, last completed event and any open attempts. Compare actual Git state and job status against recorded state. Adopt completed artifacts only after verifying hashes and manifests. Reconcile interrupted runs before launching replacements. Resume the highest-priority unblocked task. In controlled trials, the orchestrator supplies only the memory allowed for the assigned arm.

At every handoff write the active milestone, last verified commit, exact commands run, passing and failing checks, artifact locations, open job IDs, remaining budget, outstanding decisions and **one concrete next command or edit**. Separate measured results from expectations.

### 2.3 Authority and stopping rules

- Work autonomously on local branches, internal refactors, tests, benchmark runs within authorized resources, documentation and reversible local checkpoints. Use isolated worktrees for competing edits.
- Preserve the agreed public contract. Discuss material scope changes, breaking API changes, major new dependencies and new expenditure before adopting them. Never publish, push externally, contact maintainers or release packages without authorization.
- Never modify frozen tests, scoring, evaluator access or budgets to rescue a proposal. If an evaluation defect is suspected, save a reproducer, quarantine affected rows, continue unaffected work and request independent adjudication. A corrected protocol gets a new ID and paired reruns.
- If GPU access, data, a model endpoint or a solver is unavailable, record the exact missing resource, run feasible alternatives and keep the affected gate open. Never substitute a different experimental arm under the original label.
- Stop a run at its declared cap, on unsafe resource consumption or when its inputs are invalid. If the same failure recurs twice, change diagnosis or approach. When blocked, preserve evidence and advance another independent task. End a session cleanly when no authorized work remains.

## 3. Repository and execution harness

Use these responsibilities even if the actual layout differs.

| Path | Responsibility |
|---|---|
| `references/pysindy/` | Read-only upstream clone, ignored by the parent repository. Keep reference environments, caches and generated files outside this checkout. |
| `research/upstream/` | Reference lock, inventory, API and test mappings, audit reports, source links and categorized gaps |
| `src/sindy/` | Public interface, array operations, regressors, simulation, selection and forecasting |
| `src/sindy/compat/` | Explicit adapters for selected legacy calls |
| `tests/` | Unit, property, integration, differential, numerical and documentation tests |
| `sindy-bench/` | Standalone systems, adapters, splits, metrics, CLI and report generation |
| `harness/` | Model-independent orchestration, resource accounting, event validation, job recovery |
| `experiments/` | Versioned configurations, development seeds, search spaces, protocol locks |
| `results/` | Small indexes, manifests and aggregate reports. Store bulky artifacts separately with checksums. |
| `research/` | PROJECT.md, DECISIONS.md, PROGRESS.md, HYPOTHESES.md, FAILURES.md, NEXT.md, EXPERIMENT_LOG.jsonl |
| `skills/` | Versioned instructions for repository-specific agent tasks |
| `docs/` | Tutorials, migration guide, API, benchmark protocol, reproducibility and paper figures |

Maintain eight short task guides covering architecture, scientific computing, performance, testing, benchmarking, literature review, experiment tracking and independent scientific review. Each specifies inputs, allowed actions, checks and output format. Avoid duplicating policy across files. Hash the guides used in each controlled run.

### Runner contract

Implement a small CLI with these semantics. Prefer familiar repository tools over new infrastructure. The following commands are targets for M0 through M2. Document their actual equivalents in the README and exercise them in CI.

```bash
python -m harness doctor
python -m harness status
python -m harness test --suite quick
python -m harness bench --protocol experiments/smoke.yaml --adapter reference
python -m harness bench --protocol experiments/smoke.yaml --adapter candidate
python -m harness compare --base BASE_RUN_ID --candidate CANDIDATE_RUN_ID
python -m harness resume --run RUN_ID
python -m harness report --run RUN_ID
```

Use separate environments for the reference package, candidate, optional solvers and benchmark evaluator. Exchange versioned inputs and outputs via files or subprocesses. A candidate installation must function with the reference uninstalled. A reference process must prove which module and version it imported.

Give every run an immutable configuration, unique directory, explicit exit status, captured output and machine-readable result. Reject invalid configurations before scheduling. Derive retry-safe task keys from code, protocol, environment, inputs, seed and replicate. Write partial results atomically. Reuse identical verified artifacts for recovery only. Never substitute a cached measurement for a fresh timing replicate.

Use a single event writer or per-worker journals with deterministic merging. Emit a start event before running and a terminal event after completion, failure, rejection, interruption or timeout. Record missing telemetry as unavailable. Never fabricate costs or tokens. Store observable actions, concise hypotheses and decision rationales. Exclude secrets and private reasoning.

## 4. Milestones and acceptance gates

Track each gate as `pending`, `active`, `blocked` or `verified`. A verified gate requires a commit, commands, result manifest and review note. Reopen it on regression. The sequence below sets dependencies. Work on independent adapters and documentation in parallel when useful.

| ID | Deliverable and work | Evidence required to advance |
|---|---|---|
| M0 | Bootstrap the ledger, runner, environment inventory, role boundaries, CI and budget configuration. | A synthetic task succeeds, another fails visibly, and an interrupted multi-case run resumes without double counting. Verify a worker cannot read a private dummy fixture. |
| M1 | Complete the mandatory full upstream audit in section 4.1. Establish the benchmark schema and reference baseline. | Pass the inventory and independent review gates. Reproduce one ODE and one PDE with upstream outputs and timings. Demonstrate split isolation and a failing numerical control. |
| M2 | Run the backend pilot in section 5. Freeze first public contracts and dependency policy. | Matched CPU results, any available GPU results, correctness comparisons and a written backend decision with limitations. Mark missing GPU evidence provisional. |
| M3 | Implement a complete ODE path from arrays to printed equations and forecasts. Add a small compatibility path. | Analytic linear and nonlinear fixtures pass. A held-out initial condition rolls out successfully. A clean install runs both a minimal tutorial and a selected legacy example. |
| M4 | Implement multi-trajectory, discrete, controlled and irregular-time paths, plus diagnostics. | Scalar-loop equivalence, boundary isolation, shared-support recovery and leakage tests pass. Include unequal trajectory lengths and different sampling intervals. |
| M5 | Deliver PDE operators, weak forms, selected variants and compatibility matrix. | Verify derivatives on manufactured fields, recover terms on a small PDE, demonstrate a two-dimensional case and test all three trajectory modes. Document every unsupported combination. |
| M6 | Complete forecasting, validation-based selection, summaries and usability tests. | State, history and context examples run end to end. Both objectives select without test access. Future-data perturbations cannot change training or selection. |
| M7 | Freeze the construction checkpoint, benchmark protocol and RSI-I trial design. | All required contract tests pass. Baseline snapshots cover every declared development case. Independent review checks budgets, splits, scoring, exclusions and isolation. Tag the exact local revision. |
| M8 | Run long-term improvement and controlled RSI-I trials on separate branches. | Preserve every attempt, matched control runs, cost traces, benchmark deltas, failed changes and independent replication evidence. Never merge across experimental arms during a trial. |
| M9 | Freeze release candidates, execute the full comparison and obtain independent final evaluation. | Produce paired per-system results, uncertainty, failure counts, tuning costs, coverage and limitations. Reproduce headline results from a clean environment. |
| M10 | Prepare release artifacts and the main paper. | Build and test distributions, run tutorials, regenerate tables and figures, verify citations and attribution, prepare release notes. Stop before external publication. |

**Smallest useful first delivery.** By M3 a researcher can install locally, fit a two-state oscillator, inspect its coefficients, predict derivatives, forecast from a new state and compare the same data against the reference with one recorded command. Keep this example working through every later milestone.

### 4.1 M1 mandatory upstream audit

**Invariant: account for the entire declared upstream surface. Reimplement only the selected capabilities.** Coverage of an inventory and proof of functional equivalence are different claims. A missing upstream record is an audit failure. A deliberate omission with rationale is an explicit scope decision.

#### A. Acquire and lock the reference

1. Add the reference checkout and separate environments to the parent ignore rules before cloning. Preserve existing ignore rules. Do not commit an embedded repository or vendor third-party code. Store small manifests and a reproducible setup script in the project.
2. If no checkout exists, run the following from the project root. If one exists, first inspect its origin, status and completeness. Never reset, clean or switch someone else's working tree. Use a separate verified clone if necessary.

```bash
mkdir -p references
git clone https://github.com/dynamicslab/pysindy.git references/pysindy
git -C references/pysindy remote get-url origin
git -C references/pysindy rev-parse --is-shallow-repository
git -C references/pysindy fetch --tags origin
git -C references/pysindy tag --list
git -C references/pysindy rev-parse HEAD
git -C references/pysindy status --porcelain
```

3. Require a full, non-shallow clone with source, tracked tests, examples, notebooks, release tags and reachable history. Check for partial-clone configuration, missing objects, submodules and large-file pointers. Resolve required content before claiming completeness. If direct cloning fails, try an authorized complete mirror or local bundle and verify provenance. A wheel, source archive or documentation can support provisional work only. Record the blocker and keep M1 open.
4. Choose the latest stable non-prerelease available at project start as the primary comparison unless the repository already specifies a baseline. Verify the release against authoritative metadata. Resolve the release tag to an immutable commit. Capture the upstream default branch tip separately for drift analysis. Select earlier releases representing meaningful API or algorithm changes for secondary comparisons. Do not silently mix versions.
5. On a fresh agent-owned clone, check out the primary commit detached. Pin secondary versions in separate worktrees or isolated checkouts. Save URL, tag, full SHA, tree ID, retrieval time, license, environment, installation command, dependency versions and reproducible checkout instructions in `research/upstream/reference.lock.json`. Keep the locked trees read-only during analysis. Run tests that write files against disposable copies of the exact tree. Verify clean status and tree identity before and after each reference run.
6. Install from the pinned checkout in an isolated environment. Capture imported module path, version and source identity. Run its own documented tests before comparing implementations. Reference failures must remain visible. No candidate fallback to PySINDy is allowed.

#### B. Enumerate the surface before choosing omissions

Implement a deterministic inventory command with machine-readable outputs in `research/upstream/`. Generate `FEATURE_MATRIX.md` at the project root from these records. Include the exact regeneration command. Index the complete primary release. For each secondary release record an explicit delta and coverage scope.

| Inventory | How to build it | Required output |
|---|---|---|
| Tracked files | Enumerate the pinned Git tree. Classify every source file, test, notebook, example, documentation page, fixture and remaining file by role. | `files.jsonl` |
| API surface | Scan definitions, exports, signatures, defaults, aliases, inherited public methods and deprecations. Cross-check static results against runtime imports and documented API pages. Classify private helpers separately. | `api.jsonl` |
| Scientific behavior | Enumerate optimizers, libraries, derivatives, shape conventions, trajectory modes, controls, PDE grids, scoring, simulation, normalization, solver options, error behavior and important combinations. | `capabilities.jsonl` |
| Test inventory | Enumerate source tests and collect actual test IDs, including parameterized cases. Reconcile module-level skips, collection errors and optional dependencies with source files. | `tests.jsonl` |
| Usage examples | Index every script and notebook. Map meaningful workflows to capabilities. Run representative cases in isolated copies. Classify every skipped workflow. | `examples.jsonl` |
| Historical evidence | Scan relevant bug-fix commits, release notes, regression fixtures and accessible linked issues. Prioritize silent numerical changes and boundary failures. Record search scope and unavailable sources. | `regressions.jsonl` |

Use stable IDs with versioned source locations. Each capability records its documented behavior, related API IDs, test and example IDs, usage rationale, disposition, implementation owner, target milestone, candidate entry point, parity evidence, limitations and replacement guidance. Include undocumented behavior exposed by tests even when no public symbol advertises it.

Choose exactly one scope disposition per capability: **native**, **compatibility adapter**, **benchmark-only**, **deferred** or **intentionally omitted**. Track implementation status independently: pending, implemented, verified or blocked. An omitted optional behavior needs a reason. Deferring an already required behavior cannot pass its release gate. No unclassified rows are allowed at M1. Native coverage can still be zero at M1.

#### C. Measure accounting and parity separately

For each inventory category publish the numerator, denominator and unmatched IDs. Compute accounting as classified unique in-scope IDs divided by all enumerated unique IDs. Require 100% accounting in each primary inventory, with no duplicates, orphan records, unresolved classification gaps or unexplained collection mismatches. Report unknown runtime behavior and inaccessible external issues honestly. This check establishes completeness relative to the declared inventory, not proof that all possible behaviors are known.

Report verified feature coverage over **all** upstream capabilities and separately over the committed subset. Report original test outcomes on both sides with explicit denominators. Count native, adapter, benchmark-only, deferred and omitted rows separately. Freeze the initial denominator before optimization. Any later discovery appends a versioned correction and regenerates affected comparisons.

Run the full original suite against the reference where feasible. Classify every case, including skips and failures. At M1 assign a candidate replay strategy to every test. From M3 onward run all applicable tests against the candidate through an isolated import bridge or minimal documented test adapter. Preserve original assertions, tolerances and inputs. Never redirect a missing candidate symbol to upstream. Include a negative control that fails when the candidate is deliberately broken. Record any adapted assertions as separate behavioral tests, never as unchanged upstream passes.

Use explicit replay outcomes: unchanged pass, adapted pass, failure, intentional exclusion, pending implementation, missing environment, upstream failure or collection error. Preserve raw outcomes and reasons separately for each implementation. A green run that silently skipped optional modules is insufficient. At M7 every required behavior needs evidence and every applicable failed replay needs resolution or a documented, independently verified correction.

#### D. Build a paired differential runner

Feed identical serialized inputs, seeds, preprocessing choices, dtype, term order, solver settings and integrator tolerances to isolated reference and candidate processes. Verify input hashes. Capture intermediate derivatives, library columns and names, normalized values, selected support, coefficients, equations, predictions, rollout times and states, warnings, failures, runtime and peak memory. Store both raw and canonicalized results. Compare mathematical representations after documented unit, sign and ordering transformations.

At M1 prove the comparator using reference-versus-reference replay and a deliberately perturbed copy. At M2 compare available prototype operations. At M3 and later replay the growing matched surface. For each mismatch store a minimal case, expected and observed values, tolerances, classification, investigation, resolution and regression-test ID. Use analytic solutions or an independent solver to adjudicate questionable reference behavior. Show accuracy and cost of corrected behavior separately from strict parity runs.

#### E. Independent milestone review

At every milestone, commission a fresh-context reviewer with read-only access to the relevant artifacts and locked public upstream tree. No private benchmark access. The reviewer independently samples upstream sources, checks inventory denominators and tests omissions, edge cases, unsupported claims and evidence. Require a report in `research/upstream/reviews/MN.md` using the actual milestone ID, with evidence, severity, recommended action and disposition. At M0 review infrastructure and the isolation design. Starting at M1 review upstream coverage as well.

If an independent agent is unavailable, prepare a review packet and continue unblocked work. Keep independent sign-off pending. A self-check cannot substitute for it. For controlled RSI-I arms, perform reviews outside the trial and withhold their feedback until the arm is closed. Count review costs separately.

**M1 exit checklist**

- [ ] Verified full clone and reproducible locked release. Primary and secondary scopes identified.
- [ ] All inventory categories reconcile. Every selected and excluded capability has a reason and evidence links.
- [ ] Original suite collection and execution outcomes saved. Candidate replay strategies assigned.
- [ ] One reference ODE and one PDE reproduced with raw data, scientific metrics and timings.
- [ ] Comparator passes identical inputs and detects injected discrepancies.
- [ ] Independent reviewer confirms the accounting boundary and all blocking findings are resolved.

### 4.2 Milestone report and escalation

After each gate write a short report with the revision, gate status, evidence paths, measured results and regressions, accounting and parity counts, unresolved issues, resource use and next action. For a decision requiring the project lead, give one concrete question, the evidence, options, your recommendation and what can continue while waiting. Batch nonblocking questions. Keep moving on independent work. Never silently turn a provisional result into a verified milestone.

## 5. Backend experiment before architecture lock-in

Implement only polynomial features, finite differences, STLSQ, a fixed-step rollout and batched independent fitting in minimal NumPy/SciPy and Torch prototypes. Use the same generated arrays, term order, solver formulas, stopping rules, dtype and tolerances. Include a scalar-loop reference. Keep prototype code separate from production code counts.

| Pilot axis | Initial development grid |
|---|---|
| Small CPU task | One oscillator and one Lorenz trajectory, 128 and 2,048 samples |
| Shared and independent batches | 1, 32 and 1,024 trajectories, 128 steps, 3 and 16 variables |
| Feature growth | Polynomial degrees 2 and 3. Estimate feature count and peak allocation first. |
| PDE workload | A Burgers field with spatial derivatives, then a larger grid that fits the measured memory budget |
| Forecast | Single and batched 64-step rollout with matched integrators |
| Environment | NumPy/SciPy CPU, Torch CPU and available Torch GPU, float64 and float32 where supported |

Use representative cells first. Avoid a blind Cartesian product. For 16 variables, 128 time samples and a large polynomial library, label underdetermined fits explicitly. Throughput on that case says nothing about reliable support recovery.

Measure cold import, setup, warm fit, prediction, rollout, transfer-inclusive and device-resident time, peak host/device memory, numerical error, support agreement, implementation complexity and installation cost. Pin threads and synchronize accelerator timings. Record transfer and conversion overhead from ordinary NumPy input.

Write a decision record before M3. Prefer Torch-first or a single Torch backend if small CPU workloads remain acceptable, accuracy is preserved and batching or integration benefits justify the dependency. Predeclare what counts as acceptable using M1 user workloads. Otherwise retain a lightweight CPU core with selected optional Torch paths. Introduce a second backend only where measured gains justify maintaining it. Keep solver-specific dependencies optional. Do not require every algorithm to run natively on every device. Document device transfers and reject unrequested silent fallback.

Test gradients for differentiable operations if exposed. Hard support changes in STLSQ require special treatment. Never advertise end-to-end differentiable fitting solely because tensors are accepted.

## 6. Package contract

### 6.1 User experience

Design the shortest correct path first. The following examples define target behavior. Turn them into executable documentation using generated fixtures.

```python
import sindy

model = sindy.fit(X, dt=0.01)
print(model.equations())
dx = model.predict_derivative(X)
future = model.forecast(x0, steps=100)
```

```python
model = sindy.SINDy(
    library=sindy.Polynomial(3),
    optimizer=sindy.STLSQ(threshold=0.1),
    differentiation=sindy.FiniteDifference(),
)
model.fit(trajectories, t=times, mode="shared")
future = model.forecast(initial_states, t=future_times)
```

```python
model = sindy.fit(X_train, dt=dt, objective="discovery",
                  tune=True, validation=X_valid)
print(model.summary())
pred = sindy.forecast(context, dt=dt, horizon=64)
```

Accept simple library callables without inheritance. Provide a documented mechanism for feature names and output dimensions. Keep differentiation, feature construction, sparse regression and simulation independently callable. Start with small modules for these operations plus a lightweight fitted model. Add abstractions only where they eliminate demonstrated duplication or enforce a useful invariant.

Expose fitted coefficients, stable ordered term names, intercept convention, normalization transforms, time units, solver status, selected configuration, active terms and diagnostics. Print equations in original physical units. Preserve full precision internally. Make training state serializable in a documented versioned format. Test round-trip prediction and term ordering.

### 6.2 Data and trajectory semantics

| Input | Canonical shape |
|---|---|
| Single ODE | `(T, D)` |
| Batched ODE | `(B, T, D)` |
| 1D PDE | `(B, T, X, D)` |
| 2D PDE | `(B, T, X, Y, D)` |
| Higher-dimensional PDE | `(B, T, *space, D)` with explicit grid metadata |
| Ragged observations | List of individual trajectories with aligned time and control arrays |

Keep coordinates last. Validate at the boundary. Require explicit PDE grid, axis and boundary metadata where shape alone is ambiguous. Accept positive scalar spacing or strictly increasing time arrays, one per trajectory when needed. Validate supplied derivatives, controls, finite values and sample count. Provide clear failures for unsupported missing data, time grids, partial fields or boundary conditions. Never infer uniform sampling from irregular data.

For design matrix Θᵢ with P features and targets Yᵢ with D outputs, standardize coefficient convention to P × D. Continuous targets are derivatives. Discrete targets are next states. Form derivatives, delay windows, weak integrals and shifted targets **within each trajectory and split** before concatenation.

| Mode | Model | Required verification |
|---|---|---|
| `shared` | One Ξ minimizes the pooled residual across trajectories. Default to equal sample weights. Offer equal trajectory weights explicitly. | Match a correctly stacked regression. Duplicate a trajectory to test weighting. |
| `independent` | One Ξᵢ per trajectory, returned as B × P × D. | Match individual fits. Permuting inputs permutes results. Altering one sample group cannot affect another fit. |
| `shared_support` | Separate coefficients with a common selected support per output across trajectories. | Compare against synthetic systems with known common terms, different amplitudes and deliberately violated assumptions. |

For shared support, start with a documented multi-task group penalty or group threshold across trajectories for each feature-output pair. Specify selection, scaling, per-trajectory refitting and the treatment of near-zero coefficients. Distinguish selected group membership from an individual coefficient that happens to be zero. For PDEs, align units and library terms across grids before pooling. Batch simulation must match the corresponding independent simulation within tolerance.

### 6.3 Scientific capability matrix

At M1 inventory each capability with reference version, public example, usage rationale, priority, owner, status, tests, supported devices, limitations and replacement instructions. Track native support separately from benchmark-only access.

| Class | Scope |
|---|---|
| Required core | Continuous and discrete systems, controls, supplied derivatives, multiple trajectories, finite differences, smoothed differentiation, polynomial, Fourier and custom libraries, STLSQ, ordinary SR3, Lasso, equations, scoring, simulation and forecasts |
| Required scientific paths | Regular-grid PDE discovery, a tested weak-form path, shared-support solver, ensemble evaluation, validation selection, numerical diagnostics and all three main forecast interfaces |
| Evaluate for native inclusion | More PDE operators, spectral derivatives, constrained and trapping variants, implicit SINDy-PI, parameterized libraries, MIOSR, Bayesian variants and specialized ecosystem integrations |
| Compatibility | Support selected common PySINDy constructor, fit, predict, simulate, score and equation calls. Include legacy examples for single and multiple trajectories. Document different defaults and shapes. |
| Deferred | Low-use historical aliases, exact internal array classes, exhaustive estimator compatibility, general missing-data inference, mandatory native implementations of every variant and unrelated research extensions |

Use external adapters to compare important algorithms even when a native implementation would add little value. Require a capability-specific fixture before advertising support. Unsupported requests must raise actionable errors. Removing a feature never counts as a simplification at constant coverage.

### 6.4 Numerical changes and correctness

Label every proposed change before measurement.

1. **Implementation.** Hold formulas and solver settings fixed. Profile allocations, vectorize libraries, cache reusable indices, batch independent regressions, reuse safe sufficient statistics and evaluate only active terms during rollout. Compare direct sparse RHS evaluation with generic prediction. Measure compilation cost separately.
2. **Numerical method.** Preserve the mathematical objective. Evaluate QR, SVD, Cholesky, precision, conditioning safeguards, scaling with correct penalty transformations and stable derivative estimators. Normal equations can square the condition number. Specify rank thresholds and failure fallbacks. If scaling changes effective regularization or support rules, move the change to class 3.
3. **Algorithm.** Evaluate changed objectives, adaptive thresholds, noise-aware procedures, selection rules and new estimator behavior on distinct branches. Establish class 1 and 2 baselines first. A human-defined algorithm study can proceed outside RSI-I. Keep open-ended agent-led algorithm invention for RSI-II.

Use manufactured ODE/PDE solutions, independent analytic derivatives, controls with known forcing, irregular spacing, boundary stencils, constant and zero columns, nearly collinear features, underdetermined systems, zero models, noisy trajectories and unstable integration. Test dtype, device, input mutation, reproducibility, invalid inputs and mismatched time grids. Check derivative convergence under mesh refinement. Verify numerical integration separately from equation recovery.

For each differential discrepancy, save a minimal reproducer and classify it as a candidate bug, reference bug, convention mismatch, numerical ambiguity or unresolved issue. Verify against mathematics or an independent implementation before claiming a bug. Add a regression fixture and rerun affected cells. Near a threshold, report support differences and coefficient margins. Never require bitwise equality across solvers.

## 7. Forecasting and model selection

### 7.1 Four forecast paths

| Path | Contract | Baseline and guardrail |
|---|---|---|
| State | Forecast from the last observed full state using continuous integration or discrete iteration. | Match direct integration of the fitted equations. Return future samples only by default. |
| History | Fit on causal delay coordinates, then roll forward from an ordered observation window. | Compare with the last-state baseline. Build windows within split boundaries and track feature growth. |
| Context | Given an unseen context, identify a model and forecast without seeing the future. Support batches of independent contexts. | Include fitting and tuning in latency. Permit only context-internal validation or previously frozen settings. |
| Direct multi-step, experimental | Learn a separate map to each horizon or a multi-output equivalent. | Compare against recursive rollout at equal information and tuning budgets. Require enough training windows. |

Expose explicit derivative, next-state and forecast methods. Preserve legacy `predict` meaning inside the adapter. Define horizon in steps for regular grids and require target times for irregular forecasts. For controlled problems declare which future inputs are known at prediction time, their interpolation and extrapolation policy. If future controls are required but absent, fail clearly. Report unsuccessful integration and the last valid time. Never silently truncate a forecast.

### 7.2 Selection protocol

A sparse optimizer selects terms inside a training fit. The outer selector chooses among fitted candidates. Keep these operations separately testable.

- **Training** fits preprocessing, derivatives, candidate libraries, coefficients and support. Generate search spaces without hidden labels.
- **Validation** selects hyperparameters and models. With several trajectories, hold out complete trajectories for generalization across initial conditions. For independent systems, tune shared settings across development systems or validate within each context. Never apply one system's coefficients to a different independent system without a defined task.
- **Test** estimates performance after selection. Keep the final test out of agent feedback. **Hidden evaluation** additionally measures transfer to withheld systems, regimes, sizes or hardware under independent custody.
- With one trajectory, use chronological blocks or rolling origins. Split raw observations before smoothing, differentiation, delays or windowing. Purge boundary overlap based on the longest filter, lag and target reach. Use only information available at the forecast origin. Keep correlated windows from the same parent trajectory together in uncertainty analysis.
- For short contexts with no reliable split, use frozen defaults and flag the fallback. Predeclare whether to refit on train plus validation after selection. Apply the same rule to every eligible method.

Keep `objective="discovery"` and `objective="forecasting"` separate. For discovery, pilot validation derivative residual, short rollout, support stability, information criteria where likelihood assumptions hold, and a sparsity versus error frontier. For forecasting, use prespecified validation errors over horizons and charge failed rollouts. Start with the simplest stable model within one standard error of the best validation loss when independent validation units support that estimate. Otherwise use a frozen tolerance and deterministic tie-break. Confirm the rule on development data before M7.

Compare selectors as an experiment on shared candidate pools. Avoid giving one method cleaner validation derivatives or a different smoothing target. Evaluate ground-truth term recovery only after selection. A summary should show active terms, selected hyperparameters, conditioning, support stability when measured, validation scores, cost and warnings. Show unavailable metrics explicitly.

## 8. SINDy-Bench research protocol

### 8.1 Questions and comparison structure

Answer three questions independently. Which implementation is faster or simpler at equivalent behavior? Which algorithm works best under comparable tuning and data access? Does the preferred method change between discovery and forecasting?

Build two linked panels.

- **Horizontal.** Compare pinned reference releases, the new package and independent implementations. Within each, identify algorithm, optimizer, library, differentiation, ensemble strategy, normalization, solver and selection rule separately. Cross compatible factors to isolate causes. A weak formulation and a sparse optimizer can be combined.
- **Longitudinal.** Index every attempted edit by parent and candidate revision. Record all metrics on all cases actually run, including regressions. Compare each accepted change with its parent and the fixed construction baseline. Keep a replayable patch for rejected changes. Backfill the frozen common development panel for every accepted milestone and significant optimization before claiming per-system trends. Mark unmeasured cells explicitly. Never interpolate them or repeatedly query the final test.

Use [PySINDy](https://github.com/dynamicslab/pysindy), its [stable documentation](https://pysindy.readthedocs.io/en/stable/) and the [prior large-scale benchmarking example](https://pysindy.readthedocs.io/en/latest/examples/sindy-addl-examples/30ed6b7/16_benchmark_paper.html) as starting points. Resolve and archive exact release identifiers, source revisions, papers and environments at M1. Verify each method against its original specification. Document prior benchmark overlap and the distinct questions addressed here.

### 8.2 System registry and test tiers

| Family | Starting systems | What to vary or verify |
|---|---|---|
| Linear dynamics | Harmonic and damped oscillators | Analytic solutions, phase and damping |
| Nonlinear oscillators | Pendulum, Van der Pol, Duffing | Missing versus appropriate basis terms, stiffness, forcing |
| Chaotic dynamics | Lorenz, Rössler, Lorenz-96 | Initial conditions, dimension, valid prediction time |
| Coupled dynamics | Lotka–Volterra, FitzHugh–Nagumo | Interaction terms and observation noise |
| Hamiltonian | Hénon–Heiles, double pendulum | Energy drift and coordinate choice |
| Controlled | Forced Duffing and a known-input linear system | Control excitation and known future inputs |
| 1D PDE | Burgers, KdV, Kuramoto–Sivashinsky | Spatial resolution, derivative order, weak versus strong forms |
| 2D PDE | Reaction–diffusion, Navier–Stokes where feasible | Boundary conditions, computational cost and observed fields |
| Experimental | At least one redistributable or reproducibly obtainable measurement dataset | Provenance, units, repeatability and forecast validation without true equations |

For each system register governing equations, units, canonical basis, observation operator, parameter distributions, initial conditions, domain, boundary conditions, generator and solver tolerances, sampling, seed hierarchy, expected data shapes, allowed tasks, known limitations and reference checks. Generate clean trajectories independently of the fitted estimator. Verify numerical resolution by refinement. Preserve clean latent data separately. Expose observations only to fitters.

Start with oscillator, Lorenz and small Burgers fixtures. Expand by scientific coverage. Pilot noise at 0, 1, 5 and 10 percent of a declared clean per-channel scale, with an explicit constant-channel rule. Store distribution and injection point. Vary temporal and spatial resolution, observation count, trajectory count, initial conditions, parameter shifts, partial observations, context length and forecast horizon. Separate coarser sampling at fixed duration from shorter duration at fixed spacing. Include both correctly specified and missing-term libraries. Declare support recovery inapplicable if no unique representable truth exists.

Use a balanced core grid and targeted stress sweeps. Estimate cost before scheduling. Freeze the case list and failure policy. Require a public reason for each deferred family. Never drop a hard system because it lowers a score.

| Suite | Trigger | Target and scope |
|---|---|---|
| Quick | Every candidate edit | Under one minute on named hardware. Invariants, representative ODE, tiny PDE, forecast and changed-path checks. |
| Standard | Significant changes and promotion | Under 30 minutes on named hardware. Development system panel, seeded stress cases and paired timings. |
| Full | Milestones and frozen comparisons | Hours to days within budget. Registered broad sweeps, adapters, repeats, resource and scientific reports. |
| Sealed | Frozen finalists only | Independent test and hidden transfer evaluation. No iterative feedback. |

Runtime targets are planning estimates. If exceeded, measure the cause, shard the suite or revise the next protocol transparently. Preserve the current scientific case list.

### 8.3 Adapters and fair search

Build a minimal adapter interface with capabilities, fit, equation export, derivative or next-state prediction, forecast, diagnostics and cost reporting. An external contributor must be able to add a method without editing the scorer. Validate units, feature order, signs, state coordinates, intercepts, derivatives and output shapes. Test against a toy adapter with known coefficients.

- Include STLSQ, SR3, Lasso, weak and ensemble variants as the initial comparison. Expand to constrained, implicit, MIOSR, Bayesian and independent implementations where reproducible. Record solver availability and licensing restrictions. Report missing coverage.
- Forecast controls include persistence, linear autoregression, DMD and reservoir computing. Include selected time-series or physics foundation models when accessible under a fair protocol. Declare pretraining, data exposure uncertainty, adaptation, context, future covariates and inference costs. Keep methods that cannot recover equations out of support rankings.
- Run a common-input comparison with aligned derivatives, basis and preprocessing where mathematically meaningful. Also run native pipelines. Separate provided-derivative and observations-only tracks. Preserve weak-form assumptions instead of forcing a pointwise derivative pipeline.
- Publish three settings. **Default** uses documented defaults. **Validation-selected** uses registered search spaces, identical split information and a matched budget. **Oracle** selects from the same saved candidate pool using evaluator-only truth as a post hoc diagnostic. Never choose production settings from oracle results or use oracle scores in the main ranking.
- Freeze a primary budget unit, trial limit, timeout and maximum compute per fit. Report actual compute, failed trials, search overhead and best-so-far validation curves. Repeat key comparisons at matched wall time and matched trial count. Treat a tuning timeout as consumed budget. Isolate estimator cost from orchestration.
- Ask whether variant rankings persist under matched selection. Compare default-to-tuned gains, selector sensitivity and oracle gaps for each method, with paired uncertainty. An oracle gap measures missed opportunities within the evaluated pool only.

### 8.4 Metrics and inference

| Dimension | Required reporting |
|---|---|
| Discovery | Support precision, recall, F1, exact recovery rate, coefficient error, estimated term count, derivative error and support stability |
| Forecast | Per-horizon RMSE and normalized RMSE, multi-horizon aggregate, valid prediction time, trajectory failure rate and long-run physical diagnostics where meaningful |
| Robustness | Noise and resolution curves, conditioning, convergence, divergence, timeout, out-of-memory and other failures |
| Efficiency | Cold and warm fit, library build, solve, single prediction, complete rollout, throughput, peak memory and tuning time |
| Scaling | Batch, state dimension, feature count, grid, trajectory length and number of independent systems |
| Simplicity | Physical and logical source lines, AST size, complexity, duplication, coupling and direct dependencies |
| Usability | User-written lines, required decisions, installation steps, error quality and success on fixed tasks. Use human studies only with a separate protocol. |

Map coefficients to a common physical basis before scoring. Define activity tolerance and equivalence rules per representation in advance. Use relative Frobenius error for nonzero truth and absolute error for zero truth. Define empty support separately. For implicit equations fix scale and sign or use an invariant comparison. Never penalize an equivalent representation without marking the ambiguity.

For forecasts, compute per-channel RMSE over aligned evaluation points. Normalize by a frozen training or context scale with a documented lower bound. Report the denominator and aggregation order. Define valid prediction time as first crossing of a prespecified normalized error threshold. Report censoring at the final horizon. For chaotic cases distinguish short-term prediction and invariant statistics. For PDEs account for spatial cell weights.

Record every eligible attempt. Separate unsupported, failed, censored and completed results. Report failure rates beside conditional errors and use a preregistered failure-aware selection rule. Report per-system estimates first, then equal-weight family aggregates. Pair data, seeds and budgets. Use independent trajectories, systems or independent agent runs as appropriate units. Report effect sizes and 95% intervals using a paired or hierarchical bootstrap when supported. Predeclare primary contrasts and account for multiple exploratory comparisons. Never count time samples or repeated timing calls as independent scientific replicates.

For timing, isolate the process, pin threads, log device, drivers, BLAS and load, warm up, synchronize and alternate method order. Start with two warmups and seven measured repeats for fast paths. Calibrate longer jobs separately. Use median and spread. Flag unstable comparisons. Compare matched precision and quality. Report peak resident memory and device allocations separately.

Count core, compatibility, optional extensions, tests, docs, generated code, benchmark and harness separately. Report total shipped source and matched-feature subsets for both projects using the same counting rules. Label native dependency work and externally delegated computation. Never count removed coverage, minification, deleted documentation or moved code as an engineering gain.

## 9. RSI-I controlled study

### 9.1 Two tracks

**Construction and continuous development.** Record M0 onward, including failures. Tag the first feature-complete checkpoint at M7. From there, run an open-ended engineering branch in bounded blocks. Start with a ten-attempt pilot. Extend to tens or hundreds of attempts only within authorized budgets and with meaningful open hypotheses. Report construction separately from constant-coverage improvement.

**Controlled trials.** Clone the same frozen state into isolated worktrees and environments. Randomize run order within matched hardware and model blocks. Pin model version, context allowance, tools, access, initial prompt, task, dependencies and external resource limits. Use fresh sessions and prevent cross-arm memory. Preserve the fixed scientific objective. Evaluate implementation-only and objective-preserving numerical changes separately. Keep autonomous algorithm invention outside these trials.

### 9.2 Arms and contrasts

| Arm | Permitted information and actions |
|---|---|
| A. One-shot | One proposal and patch submission with the same starting materials. No evaluator feedback before final submission. |
| B. Iterative correctness | Repeated proposals with correctness feedback. Withhold performance and benchmark outputs. |
| C. Benchmark-guided | B plus development metrics and per-case diagnostic feedback. |
| D. Persistent memory | C plus structured hypotheses, decisions and failed attempts across iterations. |
| E. Adaptive workflow | D plus edits to a private copy of strategy, task guides and analysis tooling. Keep evaluator, permissions and quotas immutable. |
| F. Human-guided, optional | Scheduled human guidance under a declared time allowance. Log interventions and labor separately. |

Primary controlled study covers A–E. Pilot each on a development checkpoint before locking budgets. Treat A as a practical baseline with potentially different actual compute. For B and C, standardize context resets and allowed current-state summaries. Retain a complete external journal even when the agent cannot read it. Isolate benchmark visibility at the process level. A visible results folder or Git history can invalidate a memory ablation.

Estimate B versus C for feedback, C versus D for memory and D versus E for workflow adaptation. Compare single-agent and hybrid operation separately at a fixed arm and summed budget. In hybrid mode the lead owns integration. Workers receive disjoint tasks such as profiling, proposing a patch or reviewing numerical correctness. Track worker costs, shared context and wall-clock concurrency. Use the same harness interface across model providers. Treat cross-model comparisons as secondary.

Run a small feasibility pilot, estimate between-run variance, then set independent replicate count, primary outcomes and stopping rules before confirmatory execution. Use at least three independent pilot runs per arm where authorized. Do not present an underpowered pilot as conclusive. Match total allowable tokens, elapsed time, tool compute and worker budgets. Record actual use and the first exhausted resource. Report budget curves at common checkpoints. No extra attempts solely for losing arms.

### 9.3 Operational loop and promotion

1. Identify one measurable bottleneck, record evidence, intended benefit, risk, affected cases and a falsifiable hypothesis.
2. Reproduce the current parent result. Save a patch in an isolated worktree. Keep unrelated changes separate.
3. Run Quick and targeted adversarial tests. Run paired Standard before promoting material changes. The external harness scores all arms while returning only permitted feedback.
4. Reject correctness failures, leakage, coverage loss, altered objectives, disallowed dependencies or evaluation tampering. Retain failed artifacts. Quarantine uncertain numerical differences for review.
5. For eligible changes, compare against frozen measurement noise and non-inferiority margins derived from repeated baseline runs. Promote a verified improvement on at least one declared axis with no material regression on protected axes. Keep genuine trade-offs on a Pareto branch for review. Do not use a single weighted reward.
6. Update the external journal, preserve parent and candidate identities, checkpoint accepted changes and revert rejected edits only in agent-owned worktrees. Route arm-specific feedback through the orchestrator.
7. At each block boundary review marginal gain, unresolved regressions, duplicated attempts and remaining budget. For the engineering branch, redirect effort after a plateau and stop if no new testable hypothesis remains. For controlled trials follow the frozen stopping rule.

### 9.4 Required analyses

Plot complexity, runtime, memory, discovery, forecast quality and coverage against attempt count, tokens, compute and cost. Show both incumbent and attempted changes. Quantify acceptance, repeated failures, bug discovery with independent verification, improvement per unit cost, performance versus simplicity and movement of the Pareto frontier. Compare development and hidden gains. Test for diminishing returns without presuming a scaling law.

To evaluate actual workflow improvement, freeze the learned strategy and run it against the original strategy on fresh unseen starting revisions or tasks with identical budgets. Transfer only permitted workflow artifacts. Exclude prior patches, solution text, benchmark answers and task-specific memory. If transfer fails or cannot be tested, limit claims to software improvement. A better package alone does not establish recursive self-improvement.

## 10. Evidence, review and release

### 10.1 Minimum records

Define machine-readable schemas and enforce them in CI. The following is a starter configuration for development. Replace the example IDs with registered values before execution. Customize budgets for the available machine. Money and external compute require explicit authorization.

```yaml
protocol_id: dev-smoke-v1
purpose: development
suite: quick
systems: [oscillator, lorenz, burgers_small]
tasks: [discovery, forecasting]
modes: [shared]
seeds: [11, 29]
dtype: float64
splits: by_trajectory
selection: default
hardware: cpu
threads: 1
max_concurrent_jobs: 1
allow_paid_jobs: false
```

| Record | Minimum fields |
|---|---|
| Protocol | ID, purpose, stage, allowed adapters, data generators, splits, seed policy, metrics, failure handling, budgets, statistical unit, scoring version and lock hash |
| Attempt | ID, parent, candidate patch hash, base commit, arm, model, provider, guide versions, hypothesis, edits, timestamps, observable tool actions, checks, disposition and reason |
| Case | Run and task IDs, system, parameters, conditions, split ID, data hash, seed, method, solver, library, selection, configuration, hardware, dtype, replicate and status |
| Measurements | Raw scientific metrics, timings, memory, uncertainty units, failure reason, missing-value reasons, trajectory and coefficient artifact references |
| Costs | Input, output and cached tokens when available, worker totals, wall time, CPU/GPU time, monetary cost, retries, timeouts and accounting source |
| Snapshot | Revision, matched coverage, code counts by component, dependencies, per-case scores, paired parent deltas, fixed-baseline deltas, pending cells and evidence links |

Each attempted edit needs a durable identity even when it never becomes an accepted commit. Use a patch plus parent tree or a retained local commit. Store raw records apart from derived summaries. Validate uniqueness and referential integrity. Reconstruct every figure from immutable input IDs with one documented command. Redact proprietary inputs, credentials and private prompts from exportable artifacts.

### 10.2 Independent evaluation

Separate the writable project, read-only versioned scorer and private evaluation environment. A folder ignored by Git is insufficient isolation. Have an independent custodian provision hidden cases and run frozen candidates without revealing inputs, per-case hints or private seeds during development. Test access boundaries with harmless fixtures. If no custodian or isolated runner exists, complete public work and label the hidden evaluation pending. Never describe a self-accessible split as sealed.

Freeze candidate hashes before final scoring. Export only the registered reports. A test-informed fix requires a new declared evaluation cycle with untouched cases for fresh confirmatory claims. Preserve the original outcome. For public reproducibility release the public test protocol and permitted artifacts separately from any retained private challenges.

### 10.3 Release checklist

- [ ] Verify isolated source and wheel installs on the declared Python and platform matrix, including a CPU-only environment and accelerator checks where advertised.
- [ ] Run reference-free package tests, downstream examples, public API and compatibility snapshots, serialization, control, irregular-grid and failure-path tests.
- [ ] Provide a quick start, conceptual guide, executable ODE and PDE notebooks, multi-trajectory cookbook, history/context forecasting examples, custom library tutorial, tuning guide, diagnostics and migration table.
- [ ] Document actual backend limitations, dependency extras, data shapes, units, defaults, time semantics, unsupported combinations, reproducibility and failure recovery.
- [ ] Provide standalone benchmark installation, one-command smoke comparison, full-run configurations, external adapter example, result schema, case catalog and contribution instructions.
- [ ] Verify dependency and data provenance, applicable licenses, attribution, citation metadata and release version. Keep reference code out of production. Review redistribution rights before bundling third-party material.
- [ ] Prepare changelog, contribution guide, maintenance policy, issue templates, known limitations, archived manifests, release candidate and local release notes. Obtain approval for external release.

### 10.4 Main paper and final artifacts

Lead with usability and scientific findings. Treat software publication as a standalone viable outcome. Consider software venues such as JOSS, SoftwareX or Computer Physics Communications. For strong scientific findings consider Journal of Computational Physics, SIAM Journal on Applied Dynamical Systems, Chaos, Communications Physics or Machine Learning: Science and Technology. Consider NeurIPS, ICML or ICLR if results establish broader methodological or benchmark value. Verify current venue rules before submission. Keep the paper focused on SINDy.

Required figures and tables:

1. User workflows and matched capability matrix, including the cost of compatibility.
2. Parent-by-parent simplification and performance trajectories with per-ODE and per-PDE drill-down.
3. Re-benchmarking SINDy Algorithms and Variants under default, matched validation and diagnostic oracle selection.
4. Discovery versus forecasting rankings, selector sensitivity, noise and resolution curves, failure rates and uncertainty.
5. Backend crossover measurements, memory and scaling, including cases in which the new implementation loses.
6. A supporting RSI-I analysis of feedback, memory, workflow, cost, generalization and failed attempts.

Report negative results. Distinguish predeclared comparisons from exploratory findings. State which systems, algorithms, hardware and budgets constrain generalization. Do not claim superiority based on a reduced feature set or selected successful examples.

## 11. Definition of done and first dispatch

The project reaches release-candidate status when required capabilities have reproducible evidence, the agreed coverage matrix is public-ready, both scientific tasks work end to end, independent comparisons can be rerun, controlled trials have auditable records and the release checklist is complete. Mark incomplete research gates explicitly even when a usable software release is ready. Never invent measurements to close a gate.

**First dispatch to the lead agent**

> Read this plan and repository instructions. Start at the first unverified milestone. If the repository is new, log the initial state, build M0 and demonstrate a successful run, an observable failure and an interrupted run that resumes correctly. Continue into the full upstream audit and backend pilot without waiting for routine approval. Report M0–M2 evidence and identify any dependency decision before production implementation. Keep the package independent of PySINDy. Protect evaluation integrity. Record every attempt, preserve user work and leave a precise next action whenever execution must pause.

