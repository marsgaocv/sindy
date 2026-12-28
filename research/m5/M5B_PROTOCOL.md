# M5b PDE science gates — preregistration

Status: **preregistered and frozen before any result-producing run of `m5b-pde-v1`.**
Protocol: `experiments/m5b-pde-v1.yaml` (`frozen: true`). Adapters: `candidate`
(`sindy-bench/adapters/sindy_candidate.py`, `run_pde`) and `reference`
(`sindy-bench/adapters/pysindy_ref.py`, `run_pde_ref`, PySINDy 2.1.0 in `sindy-ref`).
Evaluator (additive): `sindy_bench.evaluate.prepare_pde` / `score_pde`; systems
`burgers_pde`, `burgers_nu`, `lambda_omega` in `sindy_bench/systems.py`.
Dispatch: `M5_DISPATCH.md` §3; plan §6.2 (layout), §6.4 (labels), §8.4 (metrics).

## 1. Questions

1. Does the package recover a known 1-D Burgers equation u_t = −u u_x + ν u_xx (ν = 0.1)?
2. Does it recover a 2-D reaction–diffusion system (λ–ω, β = 1, d = 0.1) on a periodic grid?
3. Strong vs weak form on **matched** observations (same data, library, threshold) at 0, 1
   and 5 % noise: which recovers support and coefficients better?
4. Trajectory modes on PDE data with a known varying coefficient (Burgers, ν = 0.1, 0.2, 0.3
   per trajectory): do `independent` and `shared_support` recover the common support
   {u u_x, u_xx} with the right per-trajectory ν, and does `shared` fail as it must?
5. Parity with PySINDy 2.1.0 on the matched 1-D cases (reported separately from accuracy).

## 2. Systems and data (generator `gen-v1` conventions; evaluator holds truth and test targets)

| system | equation | grid | sampling | members |
|---|---|---|---|---|
| burgers_pde | u_t = −u u_x + 0.1 u_xx | periodic [−8, 8), 256 points (spectral solve on 512, 2/3 dealiased, DOP853 rtol 1e-10) | dt 0.1, 101 samples | 1 |
| burgers_nu | same, ν = 0.1, 0.2, 0.3 | same | same | 3 (one per ν) |
| lambda_omega | u_t = (1−A²)u + βA²v + d∇²u, v_t = −βA²u + (1−A²)v + d∇²v | periodic [−10, 10)², 64 × 64 (pseudo-spectral ETDRK4 on 128², h = 0.005) | dt 0.05, 81 samples | 1 |

ICs: Burgers Gaussians exp(−((x−c)/w)²), c ~ U(−3, 3), w ~ U(0.7, 1.3); λ–ω smooth random
periodic fields (Fourier modes |k| ≤ 2, max |A| = 1 on a fixed 128² reference grid).
Train, validation and test fields use disjoint IC streams (`_ic_rng(seed, split, k)`).
Noise: additive Gaussian, std = noise × per-channel std of the clean training fields, applied to
every split (`systems.observe`). The adapter receives the **observed** training fields, the time
grid and the grid metadata (coordinates, periodic flags); it receives clean test fields only as
query inputs. Generator verification (refinement) is in `results/reports/m5b_verification.json`.

Truth (canonical terms ("pde", f, α, c) = ∏ u_j^{f_j} · ∂^α u_c): Burgers {u u_x: −1, u_xx: ν};
λ–ω u: {u: 1, u³: −1, u v²: −1, u²v: 1, v³: 1, u_xx: 0.1, u_yy: 0.1}, v: {v: 1, v³: −1,
u²v: −1, u³: −1, u v²: −1, v_xx: 0.1, v_yy: 0.1} (14 terms). All truths are representable.

## 3. Methods (fixed for every case; identical between strong and weak forms)

* Optimizer: STLSQ, threshold 0.05, ridge α = 1e-5, max_iter 20, no column normalization,
  unbiased refit (package and PySINDy defaults otherwise).
* Time derivative (strong form): FiniteDifference order 2 (one-sided boundaries).
* Burgers library: Polynomial(2, no bias) × spatial derivatives up to order 3, with bias and
  interactions: 12 terms (1, u, u², u_x, u_xx, u_xxx, u u_x, u² u_x, u u_xx, u² u_xx, u u_xxx,
  u² u_xxx). λ–ω library: Polynomial(3, no bias) on (u, v) + derivatives up to order 2 of both
  channels, with bias, no interactions: 20 terms per equation.
* Spatial derivatives: finite differences of accuracy order 2, periodic (wrapped) stencils.
* Strong form: `PDELibrary`. Weak form: `WeakPDELibrary`, 200 windows per trajectory,
  window points (t, x) = (31, 51) for Burgers and (t, x, y) = (21, 17, 17) for λ–ω, p = 4,
  window seed 0, composite trapezoid quadrature, integration by parts as in `sindy/weak.py`.
* Modes: `shared` for burgers_pde and lambda_omega; `shared`, `independent`, `shared_support`
  (group-thresholded STLSQ) for burgers_nu.
* Timing: fit wall time, 1 warm-up + 3 repeats, median; one thread per job, ≤ 12 concurrent
  jobs (`max_concurrent_jobs: 12`), the two adapters run one after the other. Memory: peak RSS
  of the worker; candidate also reports the tracemalloc peak of one extra (untimed) fit.
* Reference: PySINDy 2.1.0 `PDELibrary` (FiniteDifference `periodic=True`, order 2) and
  `WeakPDELibrary` (K = 200, H_xt matched to half the window extent, p = 4, cells from the
  global RNG seeded with the window seed); time FD order 2 on axis −2. Only 1-D cases in
  shared and independent modes (PySINDy has no shared-support mode; 2-D not matched).

Disclosure: the library sizes, threshold, ridge and window sizes were fixed after informal
scratch fits on `burgers_small` seed 1 and the development smoke runs
`R20261227-170659-m5b-pde-draft-v0-candidate-8e4b` and
`R20261227-170841-m5b-pde-draft-v0-reference-b8eb` (protocol `m5b-pde-draft-v0`, seed 1). The
measured seeds 11, 29, 37, 41, 53 are disjoint from the pilot seed; nothing is tuned on them.

Design: 3 systems; burgers_pde and lambda_omega 2 forms × 3 noise levels × 5 seeds; burgers_nu
2 forms × 3 noise × 3 modes × 5 seeds: **150 cases** per adapter (reference: 90 supported, 60
reported as `unsupported` with a reason).

## 4. Metrics (evaluator, scoring version score-v1)

* Support (per member; a shared model is scored against each member's truth; averaged over
  members): exact recovery, precision, recall, F1, false positives/negatives; activity
  |c| > 1e-8.
* Coefficient error: relative Frobenius error over the union of terms (score-v1 rule).
* Derivative-level error: cell-weighted nRMSE (plan §8.4; uniform periodic grids give equal
  weights) of the predicted u_t on the clean held-out test field of each member against the
  generator's exact u_t, per channel / weighted std, averaged over channels. This is a
  **field-derivative** metric. No state forecasts are made or scored: PDE forecasting (method
  of lines) is not implemented and raises `NotImplementedError`.
* Runtime (fit median), peak RSS, allocation peak.
* Parity (reference vs candidate, same case): equality of the active support, max |Δcoef| over
  canonical terms, relative coefficient difference, relative difference of the derivative
  predictions.

## 5. Hypotheses and analysis plan (stated before running)

* **H1** (clean recovery): at 0 % noise both forms recover the exact support of burgers_pde and
  lambda_omega in 5/5 seeds with coefficient error < 0.02.
* **H2** (noise): the weak form's exact-recovery rate is ≥ the strong form's at 1 % and 5 % noise
  in every system and mode except burgers_nu/shared. Expected from the pilot: the strong form
  with second-order FD fails on Burgers already at 1 %; the weak form holds to 5 %.
* **H3** (modes): on burgers_nu, `independent` and `shared_support` recover {u u_x, u_xx} with
  |ν̂_i − ν_i| small at 0 % for both forms and at 1 % for the weak form; `shared` has exact
  recovery 0 (a single ν cannot fit three).
* **H4** (parity): strong form, same support in every matched case and max |Δcoef| < 1e-10
  (same numerical method, implementation-only differences, plan §6.4 class 1). Weak form:
  same support in the correctly specified cases (burgers_pde; burgers_nu independent) at 0 and
  1 % noise, max |Δcoef| ≤ 0.05; window placement, window shape and quadrature differ
  (documented deviations, §6.4 class 2), so no round-off parity is expected.

Reporting: per cell (system, mode, form, noise) the median and [min, max] over seeds, exact
recovery as a rate, failure/unsupported counts; strong vs weak paired by seed (count of seeds
where weak is better, median ratio of coefficient errors). With 5 seeds no significance test is
claimed; contrasts are descriptive. Every case is reported; failed cases count as failures.
Tables: `results/reports/m5b_pde.md` and `.json` (`sindy-bench/tools/m5b_pde_report.py`).
