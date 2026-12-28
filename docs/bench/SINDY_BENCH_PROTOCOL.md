# SINDy-Bench protocol v1

**Status: FROZEN at M7.** Written for the M7 freeze (MASTER_PLAN §4 M7, §8, §10;
docs/plans/M7.md workstreams 2 and 3). The lead freezes it: until then every number below is a
proposal. After the freeze, a change to anything listed in the freeze manifest (§12) needs a new
protocol version and a decision record; earlier results are never rescored silently.

Machine-readable parts (all generated, never edited by hand):

| artefact | path | produced by |
|---|---|---|
| panel spec (core grid + stress sweeps) | `research/bench/panel_spec_v1.yaml` | hand-written (this protocol) |
| case catalog | `research/bench/case_catalog_v1.jsonl` | `sindy-bench/tools/case_catalog.py` |
| baseline protocols | `experiments/m7-baseline-{default,selected,reference,history}-v1.yaml` | same tool |
| tier protocols | `experiments/m7-bench-standard-{default,selected}-v1.yaml`, `experiments/m7-bench-quick-v1.yaml` | same tool |
| cost probe | `research/bench/cost_probe_v1.json` | `case_catalog.py --probe` |
| library roles, weak settings | `sindy-bench/sindy_bench/panel.py` (`panel-v1`) | — |
| per-case metrics | `sindy-bench/sindy_bench/bench.py` (`bench-v1`) on top of `metrics.py` (`score-v1`) | — |
| analysis | `sindy-bench/tools/bench_analysis.py` (`bench-analysis-v1`) | — |
| freeze manifest | `research/bench/FREEZE_MANIFEST_v1.json` | `sindy-bench/tools/freeze_manifest.py` |

Tests: `tests/bench/test_case_catalog.py` (stable ids, coverage, exclusions, protocol/catalog
agreement, reproducible data hashes), `tests/bench/test_m7_panel.py` (library roles, transforms,
bench-v1 metrics, adapter options, analysis), `tests/bench/test_bench_freeze.py` (manifest).

## 1. Questions

The benchmark answers three questions separately (§8.1). Each has its own primary comparison
and none is folded into a single league table.

1. **Implementation.** At equivalent behaviour, which implementation is faster or simpler? New
   package vs pinned PySINDy 2.1.0 on identical serialized inputs, with parity (same support
   and coefficients within the declared numerical equivalence) established before speed or
   size is compared. Measured by the timing protocol (§10) and the code-count rules (§11) on
   matched-functionality subsets; the development panel supplies the behavioural parity.
2. **Algorithm.** Under comparable tuning and data access, which algorithm works best?
   Settings default and validation-selected (§4) on the same cases, budgets matched (§5).
3. **Objective.** Does the preferred method change between discovery and forecasting? Every
   case is scored on both discovery and forecast metrics; the validation-selected setting
   selects with the objective of the case task (`discovery`: validation derivative error;
   `forecasting`: validation rollout error), so the same data yield a discovery-selected and a
   forecasting-selected model whose discovery and forecast scores are compared.

## 2. Panels

**Horizontal panel.** Pinned reference releases (PySINDy 2.1.0, `docs/reference/PINNED_REFERENCE.md`),
the new package and, from M8 on, independent implementations, each described by separate
factors: algorithm, optimizer, library, differentiation, ensemble strategy, normalization,
solver and selection rule. The development panel v1 fixes the factors that are case attributes
(library specification, weak vs strong form, trajectory mode) and varies the method factors
through settings; factor crosses beyond the settings of §4 (for example a weak formulation with
SR3 or an ensemble) are separate method entries registered under the same case list, never new
cases.

**Longitudinal panel.** Every attempted edit (M8) is indexed by parent and candidate revision
and records all metrics on every case actually run, including regressions. Each accepted change
is compared with its parent and with the fixed construction baseline (the M7 development
baseline, §3.3). Rejected changes keep a replayable patch. Before a per-system trend is
claimed, the frozen development panel (all catalog rows, all development seeds) is backfilled
for every accepted milestone and every significant optimization. Cells not measured are marked
`pending` (`bench_analysis.py`), never interpolated. The final test is never queried during
the longitudinal panel.

## 3. Registry, panel and tiers

### 3.1 Registry
The registry is `sindy-bench/sindy_bench/systems.py` (generator `gen-v1`), documented family by
family in `docs/bench/SYSTEMS.md` (equations, units, canonical basis, observation operator,
parameters, ICs, domain and boundary conditions, solvers and tolerances, refinement and
reference checks, shapes, tasks, limitations). Clean latent data are generated independently of
every fitter; fitters see observations only. The truth for scoring is
`systems.truth_for(name, params)` at the parameters the data were generated with.

Panel v1 covers 21 of the 22 registered systems:

| family (equal weight in aggregates) | systems in panel v1 |
|---|---|
| linear | oscillator (damped; harmonic through the parameter-shift case `shift-harmonic`) |
| nonlinear oscillators | cubic_oscillator, pendulum, van_der_pol, duffing, hopf |
| chaotic | lorenz, rossler, lorenz96 |
| coupled | lotka_volterra, fitzhugh_nagumo |
| Hamiltonian | henon_heiles |
| controlled | forced_oscillator, forced_duffing, hopf_mu (parameter as a known input) |
| discrete map | henon |
| 1-D PDE | burgers_pde, burgers_nu, kdv, kuramoto_sivashinsky |
| 2-D PDE | lambda_omega |

Excluded registered system: `burgers_small` (M1 legacy encoding of Burgers; superseded by
`burgers_pde`, identical equation; the candidate adapter has no `pde1d` path). Deferred
families and systems are listed in §13.

### 3.2 Core grid and stress sweeps
A balanced **core grid** crosses every system with both library specifications (§3.4) and the
four noise levels, for both tasks where allowed (ODE/map: discovery and forecasting; PDE:
discovery). **Targeted stress sweeps** vary one axis at a time on a declared subset at two noise
levels (§3.3). The case list is frozen; a hard system is never dropped because it lowers a score.

| condition | axis | systems | noise | rows |
|---|---|---|---|---|
| core-correct | core | 16 ODE/map | 0, 1, 5, 10 % | 128 |
| core-missing | library | 14 ODE/map (not oscillator, forced_oscillator) | all four | 112 |
| coarse-x2, coarse-x4 | sampling at fixed duration | oscillator, van_der_pol, lorenz, lorenz96, fitzhugh_nagumo | 0, 5 % | 40 |
| short-f0.5, short-f0.25 | duration at fixed spacing | same five | 0, 5 % | 40 |
| ntrain-2, ntrain-4 | trajectory count | van_der_pol, duffing, lorenz, fitzhugh_nagumo | 1, 5 % | 32 |
| ic-lowE | initial conditions | henon_heiles (E ∈ [0.02, 0.06], regular orbits) | 0, 5 % | 4 |
| shift-harmonic, shift-rho35, shift-F10, shift-delta0.1 | parameter shift | oscillator (damping 0), lorenz (ρ = 35), lorenz96 (F = 10), forced_duffing (δ = 0.1) | 0, 5 % | 16 |
| pde-strong-correct, pde-strong-missing | core / library | burgers_pde, kdv, kuramoto_sivashinsky, lambda_omega | all four | 32 |
| pde-weak-correct | form | burgers_pde, lambda_omega | all four | 8 |
| pde-{strong,weak}-correct-{independent,shared_support} | trajectory mode | burgers_nu (three viscosities) | all four | 16 |
| pde-space2, pde-time2 | spatial / temporal resolution | burgers_pde, kuramoto_sivashinsky | 0, 1 % | 8 |
| hist-x0 | partial observation (x only) | oscillator, lorenz, rossler | all four | 12 |
| ctx-f0.3, ctx-f0.6 | context length | oscillator, van_der_pol, lorenz | all four | 24 |

Totals: **472 catalog rows** (436 main-panel rows + 36 partial-observation/context rows), each
on 5 development seeds: 2,180 instances per main setting and 180 history instances; plus 5
rows declaring PDE forecasting unsupported and 1 excluded system.

### 3.3 Tiers

| tier | content | protocol(s) | target (§8.2) | estimate on this host |
|---|---|---|---|---|
| Quick | `./h test --suite quick` (contracts, representative ODE, tiny PDE, forecast, changed paths; docs/TESTING.md) plus 3 bench cases (oscillator forecast, Lorenz discovery, KdV strong), default setting, seed 7001 | `m7-bench-quick-v1` | < 1 min | ≈ 40–50 s pytest; bench cases ≈ 49 case-s (≈ 20 s at 3 jobs) |
| Standard | every panel system once (seed 7001), core-correct / pde-strong-correct / burgers_nu strong independent, noise 0 and 5 %: 74 cases × (default, selected) | `m7-bench-standard-{default,selected}-v1` | < 30 min | ≈ 2,840 case-s (default 1,341 + selected 1,494), ≈ 6 min at 8 jobs, ≈ 12 min at 4 |
| Full | every catalog row × 5 development seeds × all settings (default, selected, reference; history) | `m7-baseline-*-v1` | hours | ≈ 53.8 case-h (§9), ≈ 7 h at 8 concurrent jobs |
| Sealed | final test seeds and hidden transfer cases of the frozen finalists, no iterative feedback | — (M9, independent custody) | — | not generated (§12) |

The Standard and Quick protocols use the same presets and case ids as the baseline protocols,
so their results are comparable with the frozen baseline instance by instance. Paired timings
for Standard come from the timing protocol (§10), not from the panel runs. Runtime targets are
planning estimates (§9 of the plan): if exceeded, the cause is measured and the suite sharded or
the next protocol revised transparently; the scientific case list stays.

**Development baseline snapshots** (M7 gate: "baseline snapshots cover every declared
development case") are the runs of the four baseline protocols at the frozen revision. Every
catalog row lists the harness case id of each setting, so `bench_analysis.py` marks any missing
instance `pending`.

### 3.4 Library specifications and representability
A panel case names its library by role; the evaluator resolves it from `panel.py` before the
adapter is called (`evaluate.prepare`, opt-in `panel` key), so the adapter sees a concrete
library and never the truth.

- **Correctly specified** (`correct`): the smallest library of the declared family containing
  every true term. ODE/map: `Polynomial(max(2, d))` with bias, d = the largest total degree of a
  true term (degree 2, the default of both packages, whenever it suffices); pendulum:
  `Polynomial(2) + Fourier(1)`; hopf_mu: parameterized library (feature degree 3 × parameter
  degree 1); PDE: function degree 2 with derivative order 3 (Burgers, KdV) or 4 (KS); λ–ω:
  degree 3, order 2, no interaction products.
- **Missing-term** (`missing`): the same family with the highest-order true terms removed.
  ODE: `Polynomial(d − 1)` for d ≥ 2; pendulum: `Polynomial(2)` without Fourier; hopf_mu: feature
  degree 2; PDE: derivative order one below the highest true derivative (Burgers 1, KdV 2, KS 3);
  λ–ω: degree 2 (no cubic reaction). Linear systems have no missing-term case (removing the
  linear terms leaves only the constant; declared `n/a`).
- **Representability** is a declared rule, not a fit: `panel.representable` checks that every
  true term belongs to the library's term set. Each catalog row records it. A missing-term case
  has no representable truth: support metrics are still computed (unrepresentable true terms
  count as false negatives) and exact recovery is structurally 0, which the row states.
- **Support recovery is inapplicable** where no unique representable truth exists: partial
  observation (`hist-x0`) except the oscillator, whose observed coordinate obeys a known delay
  recursion (`evaluate.m6c_delay_truth`); deferred systems with non-polynomial or non-local
  dynamics (§13).

### 3.5 Case axes
- **Noise.** Additive Gaussian, std = level × the per-channel standard deviation of the clean
  training data (`systems.channel_scale`), injected after generation on every split with the
  stream `default_rng([seed, 99])`. Levels 0, 1, 5 and 10 %. **Constant-channel rule:** a channel
  whose clean training std is ≤ 1e-12 uses max(|mean|, 1) as its scale (e.g. the hopf_mu
  parameter column). Distribution and injection point are recorded in every row.
- **Resolution.** Two separate axes, applied to the training and validation data only so that
  the test trajectories, forecast origins, horizons and scoring grid are unchanged:
  *coarser sampling at fixed duration* (`train_stride` k = 2, 4: every k-th sample over the same
  time span) and *shorter duration at fixed spacing* (`train_fraction` f = 0.5, 0.25: the first
  f·T samples). PDE: spatial resolution (`space_stride` 2 on training and test fields, true
  derivatives and grid: a coarser observation grid of the same continuous solution) and
  temporal resolution of the training fields (`train_stride` 2).
- **Trajectory count.** `n_train` = 1 (default), 2, 4 training trajectories from disjoint IC
  streams; the controlled systems use their registered counts (2, hopf_mu 3).
- **Initial conditions.** Every seed draws new ICs from the registered samplers; test
  trajectories come from IC streams disjoint from training and validation (held-out ICs). The
  IC-range sweep `ic-lowE` moves Hénon–Heiles from the mixed regular/chaotic band
  E ∈ [0.08, 0.14] to the regular band [0.02, 0.06] (all splits).
- **Parameter shifts.** Truth parameters overridden on all splits with the truth recomputed
  (`truth_for`): harmonic oscillator (damping 0, which also covers the "harmonic" member of the
  linear family), Lorenz ρ = 35, Lorenz-96 F = 10, forced Duffing δ = 0.1.
- **Partial observation.** x-only observation of oscillator, Lorenz and Rössler, forecast with
  history (delay) models (`m6c_pilot`, family `history`).
- **Context length.** Context forecasting from the first 30 % or 60 % of each observed
  forecast-set trajectory (`ctx-f0.3`, `ctx-f0.6`). The context forecast horizon is
  min(H, T − T_c); contrasts between context lengths use the horizons common to both.
- **Horizon.** Every forecast is scored at four horizons, 10 %, 25 %, 50 % and 100 % of the test
  window (ODE panel; e.g. Lorenz 1, 2.5, 5 and 10 time units), plus VPT; the partial-observation
  and context cases use the step horizons (1, 10, 100, 500; Lorenz 1, 50, 500, 2500).
- **Splits.** Train / validation / test trajectories from disjoint IC seeds; the test split is
  divided into a derivative-query set and a disjoint forecast set (F-0004). ODE panel cases use
  `n_test = 4` (2 + 2). Forecasts in the main panel start from the clean initial state of each
  forecast-set trajectory (a *known-initial-state* track); the partial-observation and context
  cases use observed data only (`observed_test`: no clean state reaches any adapter file,
  M6.5c). Derivative queries use clean test states (derivative-level scoring of the identified
  vector field); they are never the trajectories whose futures are scored.

## 4. Adapters and settings

Adapter contract v1 (`harness/schemas.py`, `sindy-bench/adapters/*`): the evaluator writes
`fit.npz` (observed train and validation data, time and space grids) and `query.npz` (test
inputs only); the adapter writes `output.npz` (canonical coefficients and terms, derivative
predictions, forecasts) and reports timings and diagnostics; test targets and the scoring scale
stay in the evaluator's memory. Units, feature order, signs, state coordinates, intercepts and
output shapes are validated by the scorer (`adapter_contract_error`), and the scorer is tested
against the known-coefficient adapter `toy_known`. A new method is added by writing an adapter
and registering it in `harness/adapters.yaml`; the scorer is not edited.

| setting | definition | adapters |
|---|---|---|
| **default** | documented defaults of both packages: STLSQ(threshold 0.1, ridge α 0.05, 20 iterations), second-order finite differences, the case library; LSODA rtol = atol = 1e-12 for rollouts. ODE/map cases fit the training *and* validation trajectories (`method.fit_data: train+valid`), so default and validation-selected receive the same data; PDE cases fit the training fields. | candidate (`m7-baseline-default-v1`), reference (`m7-baseline-reference-v1`) |
| **validation-selected** | `sindy.fit(train, tune=True, validation=valid, objective=<case task>, refit=True)` with the **registered search space**: the production candidate pool with the polynomial degree fixed to the case library (`degrees: case`): base configuration + 4 differentiations (FD order 2 and 4, smoothed FD windows 7 and 15 where they fit) × 10 data-scaled thresholds; production rule (one standard error with independent validation units, else the frozen 5 % tolerance; ties → fewer terms, larger threshold, pool order); validation horizons 10/25/50 steps; 8 bootstrap refits for support stability; refit on train + validation. The library specification is a case attribute that tuning cannot change. | candidate (`m7-baseline-selected-v1`); PDE and discrete maps are recorded as unsupported (the package refuses `tune=True` there) |
| **oracle** (diagnostic) | post hoc, evaluator-only: the best support F1 over the saved selection pool (training-block fits of every candidate) and the gap to the selected candidate. Never used to choose settings, never in a ranking or an aggregate. | candidate selected runs (`bench.oracle`); m6c_pilot pool oracle |
| partial observation / context | new-package default arms (H0 history model with frozen lags, CX0 context forecast with `tune=False`) and validation-selected arms (HT: `tune_context` over lags, degree and threshold; CXT: `tune=True`), persistence and LinearAR controls | m6c_pilot (`m7-baseline-history-v1`) |

PySINDy (pinned 2.1.0, `sindy-ref` environment) is run with the default setting only. Its
unsupported combinations (2-D PDE grids, `shared_support`, history and context forecasting) are
declared per row in the catalog and recorded as `unsupported` by the adapter. A validation-
selected PySINDy setting needs an external tuner over the same search space and is deferred
(§13); comparisons between the packages at M7 are therefore default vs default, and
default-to-tuned gains are reported for the new package only.

**Selection defaults.** The validation-selected setting uses the production selection rule as
frozen at the M7 revision. If the user adopts a different discovery or forecasting selection
default from the M6.5 findings, the selected protocols are regenerated with that rule before the
freeze (open decision O-1).

## 5. Budgets
- **Primary budget unit:** candidate fits — one fit of one configuration on the training data
  (`SelectionReport.n_fits`, which includes the 8 bootstrap refits per candidate and excludes
  the final refit).
- **Trial limit:** the validation-selected setting evaluates at most **200 candidates**
  (`budget` = production `DEFAULT_BUDGET`; the deterministic thinning keeps the base and
  evenly spaced entries); the registered pool has ≤ 41 candidates per case, so the limit is not
  binding in panel v1. The default setting is one fit.
- **Timeout (per case, wall):** default 900 s, validation-selected 1800 s, history 3600 s; the
  harness kills the worker and records `timeout`.
- **Maximum compute per fit:** one CPU thread (`threads: 1`, BLAS pinned to 1 thread), no GPU,
  the case timeout as the hard cap; memory is unbounded below the host limit and the peak is
  recorded where measured.
- **Tuning timeout counts as consumed budget:** a selected case that times out is a failed case
  (charged, §7) with its full wall time and fits counted; it is never retried or replaced by the
  default.
- **Reporting:** actual fits, failed trials (`n_failures`), selection wall time (`wall_time`),
  search overhead (selected − default wall per case) and the per-case selection table (chosen
  configuration, validation scores). Best-so-far validation curves are reconstructible from the
  saved table order. Key comparisons are repeated at matched wall time and matched trial count
  when a second tuned method is registered (M8). Estimator cost (worker `fit_s_*`) is reported
  separately from orchestration (`harness_wall_s`, data generation, scoring).

## 6. Metrics (scoring versions `score-v1` + `bench-v1`)

Raw per-case metrics keep the `score-v1` keys (`sindy_bench/metrics.py`, unchanged). Panel
cases add the frozen benchmark metrics under `metrics.bench` (`bench_scoring_version:
bench-v1`, `sindy_bench/bench.py`); the partial-observation and context cases use the
`m6c_pilot` scorer (`evaluate.score_m6c`), which already charges failures and reports completed
forecasts separately.

### 6.1 Discovery
- **Coefficient mapping.** Every adapter exports coefficients in the canonical physical basis
  (ODE: exponent tuples over states and controls; Fourier `("sin", k, i)`; PDE `("pde", f, α, c)`)
  in original physical units (no normalization); duplicates are summed before scoring.
  Equivalent representations of the same term (e.g. feature-order permutations) map to the same
  canonical key; an equivalence the mapping cannot resolve is marked, never penalized.
- **Activity tolerance:** |c| > 1e-8, absolute, after mapping (`ACTIVE_TOL`).
- **Support** precision, recall, F1 over (output, term) pairs, exact recovery (identical active
  sets), estimated term count `n_active`; **empty support** is flagged separately
  (`empty_support`; precision is 0 against a nonempty truth).
- **Coefficient error:** relative Frobenius over the true support,
  ‖Ĉ − C‖_F / ‖C‖_F (`coef_err_true_rel`), and absolute Frobenius over every other term,
  ‖Ĉ‖_F (`coef_err_false_abs`); the score-v1 union value `coef_rel_error` is kept. Implicit
  equations are not in panel v1 (SINDy-PI is adapter-only, Q-05).
- **Derivative error:** RMSE per channel / std of the true derivative, mean over channels
  (`deriv_nrmse`) on the derivative-query trajectories; PDE: cell-weighted (§6.3).
- **Support stability** (inclusion frequency under bootstrap refits) is reported where measured
  (selected setting: the production stability criterion; ensembles); it is not a ranking metric.

### 6.2 Forecast
For forecast-set trajectory b at aligned samples k = 1 … T − 1 after the origin:
e_bk = sqrt(mean_d ((x̂_bkd − x_bkd) / s_d)²), with s = the frozen per-channel std of the clean
training data, lower bound 1e-8 (the denominator is reported in the case record as the scale).
This equals the root-mean-square over channels of per-channel normalized RMSEs. A trajectory
**fails** from its first non-finite sample (or on a shape mismatch, which also covers silent
truncation); every later sample is charged **CAP = 10**; finite errors are capped at 10.
nRMSE_b(h) = sqrt(mean_{k ≤ n_h} e_bk²), n_h = max(1, round(h (T − 1))), h ∈ {0.1, 0.25, 0.5,
1.0}. **Aggregation order:** samples → channels (inside e) → horizon window (RMS) → trajectories
(mean) → horizons (mean = `score`) → seeds → cells → system → family → panel (§8).
- **Valid prediction time** VPT_b = time of the first sample with e_bk > **0.5** (a failed sample
  counts as a crossing); **censored** at the final horizon when never crossed
  (`vpt_censored_frac` is reported beside every VPT mean).
- **Failure rate** (non-finite or shape mismatch) and **divergence rate** (failed, or e > CAP at
  any sample) over all forecast trajectories of all eligible cases.
- **Completed-trajectory errors** (`completed_nrmse_h*`, `completed_score`) over trajectories
  without a failure, reported separately; they never replace the charged values.
- **Chaotic systems** (Lorenz, Rössler, Lorenz-96, Hénon–Heiles, Hénon, KS): short horizons and
  VPT are the primary forecast metrics; invariant statistics (attractor histograms, Lyapunov
  spectra, power spectra) are deferred (§13). **Long-run physical diagnostic:** Hénon–Heiles
  energy drift max_k |H(x̂_k) − H(x̂_0)| / |H(x̂_0)| over completed forecasts.

### 6.3 PDE
Discovery only (§13). Support and coefficient metrics per training member against that
member's truth (a shared model is scored against every member), then the mean over members.
Field time-derivative error with **spatial cell weights**: periodic axes use the uniform cell
width, non-periodic axes the trapezoidal weights; per channel sqrt(Σ w (p − t)² / Σ w) divided by
the weighted std of the true derivative, mean over channels (`weighted_derivative_error`).

### 6.4 Robustness, efficiency, scaling, simplicity, usability
Robustness curves (noise, resolution, trajectory count) are read off the stress sweeps;
conditioning and convergence come from the solver status records (`extra.solver`); divergence,
timeouts, out-of-memory and other failures from the outcome classes (§7). Efficiency (cold/warm
fit, library build, solve, single prediction, rollout, throughput, peak memory, tuning time) and
scaling (batch, state dimension, features, grid, trajectory length, independent systems) are
measured by the timing protocol (§10); the panel records per-case fit, predict and simulate
times as secondary information only (one repeat, concurrent load: never a timing claim).
Simplicity follows §11. Usability (user-written lines, decisions, installation steps, error
quality, fixed-task success) is measured on the tutorials and legacy examples; human studies
need a separate protocol.

## 7. Failure policy
- **Outcome classes** per instance (row × seed × setting): `unsupported` (declared in the
  catalog `support` field before running; outside every error aggregate, reported as coverage),
  `failed` (status failed / timeout / rejected / interrupted, adapter contract error, non-finite
  coefficients, or an *undeclared* refusal), `completed`; within a completed forecast case each
  trajectory is completed, censored (VPT never crossed) or failed. `pending` marks an instance
  without a record (never interpolated).
- **Eligible** = every declared instance whose setting is not declared unsupported for it.
  **Failure rates over all eligible instances are primary** and are reported beside every error
  aggregate (case failure rate; forecast failure and divergence rates).
- **Charging (primary values):** a failed discovery counts as the empty model (precision =
  recall = F1 = exact = 0, `coef_err_true_rel` = 1, `coef_err_false_abs` = 0); a failed forecast
  case has every nRMSE and the score = CAP, VPT = 0, failure and divergence rates = 1. **Failed
  forecasts never disappear** from the primary evaluation.
- **Completed-case errors** (completed instances, completed trajectories) are reported
  separately and labelled as conditional.
- **Failure-aware selection:** the validation-selected setting charges failed validation
  rollouts MAX_ERROR = 10 (production rule); a selection or refit failure is a failed case.
- Failed, timeout and unsupported results are final; the runner never retries them (resume
  re-runs only interrupted cases). Quarantine (`./h quarantine`) is the only way to set a record
  aside and is journalled with a reason; quarantined instances count as `pending`.

## 8. Statistical units and analysis (`bench-analysis-v1`)
- **Unit:** the dataset seed — the cluster of all cells of one seed within a system (noise
  levels and conditions of one seed share ICs). Time samples, trajectories within a case and
  repeated timing calls are never independent replicates.
- **Estimates:** per system first (mean over its cells and seeds), then **equal-weight family
  aggregates** (mean over the family's systems), then the panel (mean over families). Every
  table shows per-system values before aggregates.
- **Paired comparisons** on instances eligible in both settings (identical data, seeds and
  budgets), with coverage reported beside them. 95 % CI from a stratified cluster bootstrap
  (seeds resampled within each system, B = 2000, RNG seed 20261228); two-sided sign-flip test
  over (system, seed) clusters with the aggregate weights (10,000 flips).
- **Predeclared primary contrasts** (estimate A − B; core-correct cells; Holm over the four):
  P1 forecast score, selected − default (forecasting task); P2 support F1, selected − default
  (discovery task); P3 support F1, default − reference; P4 forecast score, default − reference.
- **Exploratory:** the same contrasts on every other condition, per-family and per-system
  breakdowns, settings × objective interactions (discovery-selected vs forecasting-selected on
  both metric sets), oracle gaps. Benjamini–Hochberg q-values; labelled exploratory.
- **Robustness curves:** per system and family, metric vs noise level / stride / fraction /
  trajectory count with the paired CI per point.

## 9. Cost estimate and scheduling
Per-case cost (case-seconds; a run's wall time ≈ sum / `max_concurrent_jobs`) = data
preparation (measured while generating the catalog) + worker wall (cost probe
`research/bench/cost_probe_v1.json`: one worker subprocess per system and setting on smoke seed
9401, noise 5 %, sequential, host load recorded) + a declared runner overhead of 15 s (in-process
preparation of concurrent cases, sandboxed interpreter start, scoring, journalling: the M7 smoke
R20261228-024758 measured 19–26 s beyond the worker at 4 jobs and host load ≈ 50, earlier
candidate runs 3–23 s at 12 jobs); trajectory-count cases scale the worker time by the data size;
partial-observation and context cases use the worker medians of the frozen M6c run
(R20261227-230132). Estimates per catalog row are in `cost_est_s`.

Cost probe (seed 9401, noise 5 %, host load average ≈ 50 on 80 logical CPUs while frozen
M6.5 runs were active; worker wall including interpreter start-up: `import sindy` 0.6 s,
`import pysindy` 3.0 s). Worker seconds per case, default / selected / reference:

| systems | default | selected | reference |
|---|---|---|---|
| oscillators, coupled, Hénon–Heiles, hopf_mu (2–4 states) | 0.6–1.1 | 2.2–7.0 | 4.3–21 (cubic oscillator 41) |
| lorenz, lorenz96 | 0.8–1.1 | 5.5–5.9 | 21–35 |
| rossler | 10.5 | 7.9 | **474** (PySINDy rollout without divergence guard) |
| forced_oscillator, forced_duffing | 1.5–2.6 | 3.6–6.3 | 14–38 |
| henon (map) | 0.6 | refused (0.6) | 3.5 |
| PDE (discovery) | 0.7–2.1 | refused (0.6) | 3.0–3.4 (λ–ω refused) |

Estimated totals over every catalog row and the 5 development seeds (`summary` of
`case_catalog.py`; worker-only seconds in brackets show what the runner overhead adds):

| setting | instances | estimate (case-s) | [worker + prepare only] | largest worker contributors |
|---|---|---|---|---|
| default | 2,180 | 36,634 (10.2 h) | [6,114] | rossler, lorenz |
| selected | 2,180 | 42,574 (11.8 h) | [12,054] | lorenz, fitzhugh_nagumo, lorenz96 |
| reference | 2,180 | 103,000 (28.6 h) | [72,480] | rossler 38,057 s, lorenz 6,659 s, lorenz96 6,630 s |
| history | 180 | 11,491 (3.2 h) | [8,971] | lorenz (≈ 100 s per case) |
| **total** | 6,720 | **≈ 193,700 ≈ 53.8 case-h** | [≈ 99,600] | |

At the protocols' `max_concurrent_jobs: 8` the Full baseline takes ≈ 7 h of wall time (four
runs, run back to back or two at a time within the host budget), longer when the reference
Rössler cases run to the 900 s timeout. Standard: ≈ 2,840 case-s (≈ 6 min at 8 jobs); Quick
bench cases: ≈ 49 case-s. These are planning estimates from one probe per system under heavy
host load; the run records give the actual costs and replace them.

Plumbing smoke (not evidence; seeds 9401–9402, ≤ 4 concurrent jobs): R20261228-024758
(candidate: lorenz96 default forecasting, forced_duffing selected forecasting with the pool
oracle, kdv strong default, kdv selected recorded `unsupported` by the package as declared) and
R20261228-024851 (reference: henon_heiles forecasting). All five instances ended as the catalog
declares (4 completed, 1 unsupported).

## 10. Timing protocol (§8.4)
Timing claims come only from dedicated timing protocols (workstream 4), never from panel runs:
an isolated process per measurement, threads pinned (`OMP/MKL/OPENBLAS_NUM_THREADS = 1` unless
the thread count is the factor), CPU affinity to allowed cores, device, driver, BLAS and host
load logged; **2 warm-ups and 7 measured repeats** for fast paths (< 1 s), longer jobs
calibrated separately (≥ 3 repeats, fixed wall budget); GPU work synchronized before reading the
clock; method order alternated (ABAB…) across repeats; median and spread (IQR, min–max)
reported; a comparison is flagged unstable when the IQRs overlap or the host load changed by
more than 25 % during the measurement; comparisons only at matched precision (float64 unless the
factor) and matched quality (the same support and coefficients within the numerical
equivalence of `docs/contracts/CONTRACTS-v0.md` C6); peak resident memory (`ru_maxrss`) and
traced allocations (`tracemalloc`) / device allocations reported separately. Repeated baseline
runs give the measurement noise used for RSI-I non-inferiority margins.

## 11. Code-count rules (§8.4)
Counted separately for both projects with the same tool (`sindy-bench/tools/code_counts.py`)
and the same rules: core, compatibility layer, optional extensions, tests, documentation,
generated code, benchmark and harness. Physical lines, logical lines (statements), AST node
count, cyclomatic complexity, duplication, coupling (imports between modules) and direct
dependencies. Totals of shipped source and **matched-feature subsets** (only the modules that
implement capabilities both projects provide, from the functionality audit). Native-dependency
work and externally delegated computation (e.g. cvxpy, scikit-learn solvers) are labelled.
Removed coverage, minification, deleted documentation or code moved between components is never
counted as an engineering gain.

## 12. Seeds, data tiers, custody and change control
- **Seed hierarchy.** Development seeds are < 10,000. Panel v1 uses the fresh block
  **7001–7005** (disjoint from every earlier protocol's seeds — 6001–6215 for M6c/M6.5,
  9101–9304 for smokes, ≤ 137 for M1–M5 — so no design decision was tuned on these datasets);
  Standard and Quick use 7001; smoke runs use 9401–9402. Within a seed, trajectory k of split s
  draws its IC from `default_rng([seed, s, k])`, known inputs from stream 100 + k and noise from
  `default_rng([seed, 99])` (docs/bench/SYSTEMS.md).
- **Final test seeds** are drawn by the custodian at M9 and registered in a `purpose: test`
  protocol, which the harness refuses to run outside independent custody. None exists.
- **Hidden evaluation** (withheld systems, regimes, sizes or hardware) needs an independent
  custodian and an isolated runner (§10.2 of the plan). **Neither exists yet: hidden evaluation
  is pending.** `/home/mars/sindy_private` holds only a harmless dummy fixture used to test the
  access boundary; it is self-accessible and is never described as sealed. The Sealed tier
  stays unevaluated through M8.
- **Freeze manifest.** `research/bench/FREEZE_MANIFEST_v1.json` records the SHA-256 of every
  generator, scorer and metrics module, adapter, runner component, analysis script, protocol
  yaml, the panel spec, catalog and cost probe, the environment locks and this document, with
  the git commit. `tests/bench/test_bench_freeze.py` recomputes it in CI. Candidate hashes of
  the frozen finalists are added before final scoring (M9).
- **Change control.** A test-informed fix needs a new declared evaluation cycle with untouched
  cases for confirmatory claims, and the original outcome is preserved.

## 13. Deferred, with public reasons
- **Double pendulum, Navier–Stokes, experimental measurement dataset** — see
  docs/bench/SYSTEMS.md (no representable truth in the frozen bases / non-local vorticity form
  and unbudgeted cost / no dataset with a verified redistribution licence and provenance).
- **PDE forecasting** — the bench PDE case path has no forecast origins, horizons, rollout
  outputs or field forecast metrics at `gen-v1`, and neither adapter forecasts PDE fields;
  every PDE row is discovery-only and the catalog declares PDE forecasting unsupported.
- **Weak form for KdV and Kuramoto–Sivashinsky** — no verified window and test-function setting
  (derivative orders 3 and 4 need p ≥ order + 1 and window widths not yet validated); weak-form
  cases cover burgers_pde, burgers_nu and λ–ω with the M5b-verified settings.
- **Validation-selected PySINDy and oracle forecasts** — need an external tuner over the
  registered search space with matched budgets, and saved per-candidate forecasts; the
  discovery oracle is computed from the saved pool.
- **Further method entries** (SR3, Lasso, ensembles, weak + sparse-optimizer crosses,
  constrained, MIOSR, Bayesian, independent implementations; DMD, reservoir and foundation-model
  forecast controls) — registered as method entries over this case list at M8 with their own
  availability and licensing records; persistence and LinearAR are in the history protocol.
- **Invariant statistics for chaotic systems** — need a validated estimator and reference
  values per system; VPT and short horizons are reported meanwhile.
- **Lorenz-96 dimension sweep** — dimension studies register `lorenz96_n<N>` systems
  (SYSTEMS.md); not in panel v1 to keep Full within budget.
- **Independent-system scaling and batch throughput** — timing protocol (§10).

## 14. Open decisions for the user
- **O-1 Selection defaults.** The selected setting uses the production rule at the freeze
  revision. If M6.5 leads to a new default for `objective="discovery"` or `"forecasting"`, the
  selected protocols must be regenerated (`case_catalog.py`) before the freeze.
- **O-2 Degree axis in the search space.** Proposed: fixed to the case library
  (`degrees: case`) so the correct / missing-term axis survives tuning. The production default
  pool also searches degrees 1–3; a `degrees: package` variant would measure the package as
  shipped but would let tuning repair a missing-term library.
- **O-3 Default setting data.** Proposed: default fits train + validation (`fit_data`), the
  same data the selected setting refits on. The adapter's historical default (train only) is
  kept unchanged for every earlier protocol.
- **O-4 Seeds and power.** Five development seeds per row (7001–7005) keep Full within an
  overnight run; more seeds would narrow the per-system intervals at proportional cost.
- **O-5 Known-initial-state track.** Main-panel forecasts start from the clean initial state
  (the derivative and forecast-origin queries are clean test inputs by design; the targets stay
  evaluator-only). An observed-origin track for every ODE case would need an observed-origin
  mode in the candidate and reference adapters; at v1 only the partial-observation and context
  cases are observed-only.
- **O-6 Default thresholds at small true coefficients.** Burgers ν = 0.1, λ–ω d = 0.1 and the
  oscillator damping 0.1 equal the documented default threshold 0.1, so the default setting is
  expected to drop these terms (the cost probe shows oscillator support F1 0.67 under the
  default). Proposed: keep, since that is the documented default behaviour of both packages and
  the selected setting measures the tuning gain.
- **O-7 Reference rollout stalls.** PySINDy 2.1.0 rollouts have no divergence guard and can
  run until the 900 s timeout (cost probe: §9); such cases are charged as failed. Accept, or
  register a lower reference rollout timeout (it would be a protocol change of the reference
  setting only).
- **O-8 Noise in the history cases.** The partial-observation and context cases use all four
  noise levels (M6c used 0–5 %), for a balanced noise axis.

### 14.1 Resolution at the M7 freeze (lead, D-0031; user decisions marked)
- **O-1** (user decision pending): the frozen revision keeps the current production selection
  defaults (D-0030: the user instructed that defaults are not changed automatically). If the user
  approves the M6.5 recommendations, a versioned re-freeze (`-v2` selected/history protocols,
  M7.1) regenerates and re-runs the validation-selected and history settings only.
- **O-2** adopted as proposed: `degrees: case` (the search space keeps the case library degree);
  the departure from the shipped degree search is part of the registered search space.
- **O-3** adopted: default setting fits train + validation.
- **O-4** adopted: 5 development seeds (7001–7005) per row.
- **O-5** adopted as a declared **known-initial-state track** for the main panel (forecast origins
  are clean test states given to the adapter; targets evaluator-only); observations-only
  forecasting is measured by the partial-observation/context rows. The two tracks are reported
  separately and never pooled.
- **O-6** adopted: keep; small true coefficients at the default threshold are a documented
  property of the default setting.
- **O-7** adopted: reference rollout stalls are charged as timeouts (consumed budget, failed).
- **O-8** adopted: all four noise levels in the history rows.
