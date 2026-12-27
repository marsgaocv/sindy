# Upstream PySINDy audit: tests, examples, benchmarks, packaging/CI, history

Scope: tests, examples/notebooks, `asv_bench`, packaging/CI/docs, dependencies, and the git
history of bug fixes. The core class, libraries and optimizers are covered in depth by other audit
reports. They appear here only where tests, examples or history touch them.

- Primary source: `/home/mars/sindy_upstream/pysindy-v2.1.0`. This is tag `v2.1.0`: annotated tag object `acdfe14`,
  commit `1edf31260fc000692776b1f4259877e8b85e56e5`, commit date 2026-01-05, tag date 2026-01-08.
- History: `/home/mars/sindy_upstream/pysindy` (2166 commits). `origin/main` = `c4421fc` (2026-03-24),
  111 commits past v2.1.0.
- Reference env: `~/anaconda3/envs/sindy-ref` has pysindy 2.1.0, numpy 2.4.6, scipy 1.17.1,
  scikit-learn 1.9.1 and derivative 0.6.3. **It does not have pytest, cvxpy, jax/numpyro, gurobipy or
  hypothesis.** See §4.4. The upstream suite cannot even be collected in this env as is.
- Scratch reproduction scripts: `/tmp/claude-1038/s/872701439633/scratchpad/audit_hist/`
  (`repro_checks.py`, `nb.py` for notebook cataloguing, `ex16/` = the deleted benchmark-paper files).

Each finding is tagged:
- **[CONFIRMED]**: reproduced by running code, or unambiguous from reading the diff or code.
- **[HYPOTHESIS]**: plausible from reading, but not reproduced.

---

## 1. Test suite (v2.1.0)

### 1.1 Layout and size

| File | Lines | `def test_*` | `parametrize` decorators | Main subject |
|---|---:|---:|---:|---|
| `test/conftest.py` | 483 | 0 (≈40 fixtures) | 1 | shared data fixtures, CLI options |
| `test/test_pysindy.py` | 581 | 32 | 10 | SINDy fit/predict/simulate/score, discrete time, multi-traj, PDE |
| `test/test_sindyc.py` | 426 | 26 | 12 | SINDy with control (continuous + discrete) |
| `test/test_feature_library.py` | 757 | 28 | 12 | all libraries, concat/tensor/generalized, PDE/weak, SINDy-PI |
| `test/test_differentiation.py` | 441 | 30 | 6 | FD, smoothed FD, spectral, SINDyDerivative wrapper |
| `test/test_optimizers/test_optimizers.py` | 1242 | 55 | 47 | all optimizers, prox, constraints, unbias, ensembles, SSR, pickle |
| `test/test_optimizers/test_trapping.py` | 221 | 9 | 3 | TrappingSR3 PL/PQ tensors & constraint construction |
| `test/test_optimizers_complexity.py` | 56 | 1 (**skipped**) | 1 | hypothesis-based monotone complexity |
| `test/test_scikit_time.py` | 79 | 7 | 0 | `pysindy.deeptime` estimator/model wrappers |
| `test/test_notebooks.py` | 96 | 3 | 2 | runs `examples/*/example.py` scripts and `.ipynb` |
| `test/utils/test_axes.py` | 697 | 58 (8 skipped) | 0 | `AxesArray` semantics (indexing, einsum, tensordot, reshape) |
| `test/utils/test_utils.py` | 130 | 7 | 5 | constraint reordering, prox/regularization lookup |
| `test/utils/test_odes.py` | 89 | 2 | 1 | ODE zoo in `pysindy.utils.odes` + Galerkin models |
| **Total** | **5298** | **258** | | |

The parametrized case count could not be measured because pytest is absent from `sindy-ref`.
The lead's `--collect-only` run should be the reference number.

The ODE-level tests never assert recovered dynamics. `test/utils/test_axes.py` has 58 functions for a
private array subclass, which is 22% of all test functions. This reflects the large effort spent on
`AxesArray` (see §5.3).

### 1.2 Fixtures, markers and configuration

- `conftest.py` **imports `jax` unconditionally** and sets `jax_platform_name=cpu`. Without the `sbr`
  extra (jax+numpyro), the whole suite fails at collection. **[CONFIRMED by reading]**
- Custom CLI options are `--external-notebook` (runs `example.py` from an external example repo) and
  `--jax-pcc` (persistent JAX compile cache in `/tmp/jax_cache`, said to make the slowest tests ≈2x faster).
- `pyproject.toml [tool.pytest.ini_options]` sets these options:
  - `addopts = -m "not slow and not notebooks"`
  - markers `slow` and `notebooks`
  - `filterwarnings = ignore::RuntimeWarning`. This globally hides numerical warnings such as
    overflow, divide-by-zero and invalid value.
- CI overrides this with `pytest test -m "not slow"`. A later `-m` wins, so **notebook-script tests DO
  run in CI**, but `.ipynb` execution (`slow`) does not.
- Uses `pytest.lazy_fixture`, from `pytest-lazy-fixture`. That package is unmaintained and incompatible
  with pytest 8, which is why upstream pins `pytest<8`. This is dependency rot.
- Data fixtures are mostly `scope="session"`. They include:
  - `data_1d` (10 points)
  - `data_lorenz` (**12 points on t∈[0,1]**)
  - `data_multiple_trajectories` (Lorenz, 100/200/500 points)
  - random PDE data in 1D/2D/3D/5D
  - `data_derivative_1d/2d` (**linear functions**) and quasiperiodic sin/cos data
  - diffusion (`diffuse_multiple_trajectories`, SpectralDerivative + LSODA rtol 1e-8)
  - discrete logistic map with and without control
  - Lorenz with 1D/2D control
  - `data_linear_oscillator_corrupted` and `data_linear_combination`
  - library fixtures: custom, custom+bias, generalized, sindypi, ode, pde
- Seeding: only ≈8 explicit seeds or `random_state` across the suite. There are ≈26 uses of unseeded
  `np.random.*`, in conftest and in the optimizer, trapping and ODE tests. Several random-PDE fixtures
  and `test_sr3_quadratic_library` (`np.random.standard_normal((100,3))`) are non-deterministic.
  **[CONFIRMED by grep]**
- Misplaced fixture scope: in `test_trapping.py`, `def poly_lib_terms_coef_bias(scope="session")` puts
  `scope` in the function signature rather than in the decorator. The fixture is therefore
  function-scoped. This is harmless but sloppy.

### 1.3 What is covered

- **Input handling:**
  - shapes: 1D vs 2D, bad shapes, mixed inputs
  - `t` forms: scalar dt, array, list per trajectory, bad `t`
  - multiple trajectories as lists
  - control `u` (missing, extra, mis-shaped, callable for simulate, vector inputs)
  - discrete time
  - `x_dot` supplied
  - NaN derivative handling
- **API contracts:**
  - not-fitted errors and `check_is_fitted`
  - `get_feature_names` length, `equations`/`print`, `coefficients()` vs `complexity`
  - sklearn `cross_validation` (GridSearchCV over SINDy) and pickling of optimizers
- **Libraries:**
  - parameter validation for every library
  - output shape and feature-name types
  - concat (`+`) and tensor (`*`), GeneralizedLibrary with `inputs_per_library` and tensor arrays
  - ParameterizedLibrary
  - PDE/Weak 1D PDEs
  - SINDy-PI library
  - polynomial term-count identities (`test_polynomial_combinations`)
- **Optimizers:**
  - parameter validation for STLSQ/SR3/Trapping/SINDyPI/SBR
  - multi-target support
  - `sample_weight`
  - prox functions, plain and weighted
  - equality and inequality constraints satisfied (ConstrainedSR3, Trapping, MIOSR)
  - unbias semantics
  - SR3 trimming
  - `normalize_columns` (column norms equal 1)
  - EnsembleOptimizer (shapes and counts)
  - SSR criteria, history and inflection; FROLS linear dependence
  - STLSQ `sparse_ind` (semi-sparse)
  - verbose printing
  - Trapping PL/PQ tensors and energy/enstrophy constraint ⇔ symmetry equivalences (`test_trapping.py`,
    the most mathematical tests in the suite)
- **Differentiation:**
  - FD forward/centered at orders 1–8 on linear data
  - FD for derivative orders d=1..5 at uniform vs non-uniform dt
  - axis handling for nd arrays; `x_y` vs `y_x` mixed-derivative symmetry
  - spectral 1D/2D on sin/cos
  - SmoothedFD `smoothed_x_`
  - SINDyDerivative equivalence with `derivative.dxdt`, and kwarg update via `set_params`

### 1.4 What is NOT covered, and weak tests

- **No end-to-end recovery test** checks known coefficients of a canonical system to a tolerance.
  - There is no Lorenz σ=10, ρ=28, β=8/3 check anywhere. The only `28`/`-10` constants appear as
    constraint RHS values.
  - `data_lorenz` has 12 samples over one time unit, so it cannot identify Lorenz.
  - The only quantitative "recovery" asserts are coarse. One is `abs(coef[0,4]-1) < 1e-1` in a
    ParameterizedLibrary test. Others are small exact linear problems (constraints, SBR ≈ OLS at
    `atol=1e-3`).
- **Shape-only or tautological tests (many):**
  - `test_predict`: only checks `x.shape == x_dot.shape`.
  - `test_simulate`: only checks `len(x1) == len(t)`, with `rtol=0.1`.
  - `test_libraries` and `test_score`: `score <= 1`. This is always true for R², so it is tautological.
  - `test_fit` (optimizers): `complexity >= 0` plus a coef shape check.
  - `test_sr3_quadratic_library`: only `check_is_fitted`.
  - `test_ensemble_optimizer`: shape and `len(coef_list)` only.
  - `test_derivative_output_shape`: shape only.
  - `test_feature_library.py` has **zero** `assert_allclose`. Library numerics are never checked
    against hand-computed values beyond one case (`values.item() == 4`) and feature-name strings.
- **Differentiation accuracy:**
  - FD order tests use **linear data**, which is exact for every scheme. So the stencil order and
    accuracy are never verified.
  - No convergence-rate tests.
  - No tests on noisy data.
  - Endpoint (`drop_endpoints`) and periodic handling are only lightly tested.
  - The historical d=3 non-uniform scale-factor bug (§5) would not have been caught by
    linear-data tests.
- **Simulation:**
  - No accuracy test of `simulate` against `solve_ivp` of the true system.
  - No tests of `interpolator` correctness for `u`.
  - No discrete-simulation stop condition beyond error checks.
- **Weak form:** v2.1.0 has no weak-form numerical test against an analytic integral. Master adds
  `test/test_weak.py` (478 lines) when it replaces `WeakPDELibrary` with `WeakSINDy`.
- **Not tested at all, or test skipped:**
  - `test_optimizers_complexity.py` (hypothesis) is `@pytest.mark.skip`.
  - 8 `test_axes.py` tests are skipped (TODO).
  - `5_differentiation` notebook test is skipped ("runs too slowly"). The skip list also names
    `17_` and `8_`, which no longer exist.
- **Statistical behaviour:** none for EnsembleOptimizer (bagging/bragging), SBR posterior or MIOSR
  optimality.
- **Numerical-robustness tests:** none for ill-conditioning, column scaling, large libraries or
  float32.
- **Performance:** no performance regression tests in pytest. ASV covers only trivial cases (§3).

### 1.5 Tolerances used

The `assert_allclose`/`allclose` counts are:
- `test_differentiation`: 29
- `test_optimizers`: 15
- `test_trapping`: 6
- `test_scikit_time`: 2
- `test_pysindy`: 1
- all other files: 0

Explicit tolerances found: `atol=1e-15` (×5), `1e-14`, `1e-12` (×2), `1e-10`, `1e-8`, `1e-7` (×2),
`1e-5`, `rtol=1e-4` (×2), `1e-3` (×2), `1e-2`. Integrator tolerances in tests are deliberately loose
(`rtol=0.1`). Tests that rely on default `assert_allclose` use `rtol=1e-7`, which is sensible only for
exact or linear problems.

### 1.6 Lessons for our test design

1. Use golden-coefficient recovery tests on canonical systems with stated tolerances that are frozen
   before implementation.
2. Add convergence-order tests for every differentiation stencil, on uniform and non-uniform grids,
   with endpoints included.
3. Test library numerics against hand-computed columns and check that column names match columns.
4. Use a deterministic RNG everywhere (`np.random.default_rng(seed)` passed explicitly).
5. Do not blanket-ignore RuntimeWarning.
6. Avoid `pytest-lazy-fixture`. Use `request.getfixturevalue` or indirect parametrization.
7. Keep optional backends (jax, cvxpy, gurobi) out of `conftest` imports. Use `pytest.importorskip`.

---

## 2. Examples and notebooks

### 2.1 In-repo examples at v2.1.0

Runtime hints: the in-repo `example.py` scripts use `if __name__ == "testing"` branches to substitute
tiny mock data (`mock_data.py`), so the notebook tests only check that code executes. For example,
`tutorial_1/mock_data.py` sets `x_dot_test = x_test`. This is a wrong derivative, but harmless because
it is used for smoke testing only.

| # / dir | Title | Systems / data | Features exercised | External data / deps | Status at v2.1.0 |
|---|---|---|---|---|---|
| `tutorial_1/` (py+ipynb, 24 cells) | Generating data and fitting pysindy models | x=3e^{-2t}, y=0.5e^{t} (linear 2D) | SINDy, STLSQ, PolynomialLibrary, FiniteDifference; ways of passing data to `fit` | none | v2 API, CI-tested (script) |
| `tutorial_2/` (34 cells) | Evaluating a SINDy model | linear/Lorenz-type mock | coefficient evaluation, predict, simulate, metrics (sklearn) | matplotlib | v2 API, CI-tested |
| `1_feature_overview/` (107 cells, 1243-line script) | Feature Overview | Lorenz, Lorenz+control, Michaelis-Menten (enzyme), Burgers, KdV | **Nearly the whole API**: solve_ivp vs odeint; STLSQ (verbose), SR3 (trimming, regularizers, variable thresholds), ConstrainedSR3 (eq/ineq), MIOSR (target/group sparsity, constraints), SSR, FROLS, Lasso, Ensemble (bagging, library ensemble); differentiation (precomputed x_dot, drop endpoints, axis, smoothed FD, SINDyDerivative); libraries (custom names, Polynomial options, Fourier, Custom, Identity, concat, tensor, Generalized); SINDYc (predict, simulate with known/unknown u); SINDy-PI implicit ODEs; PDE-FIND; weak form; AxesArray | `examples/data/burgers.mat`, `kdv.mat`; cvxpy, gurobipy | v2 API, CI-tested (script, with skips under `testing`) |
| `4_scikit_learn_compatibility.ipynb` (17) | Working with Scikit-learn | Lorenz | GridSearchCV with TimeSeriesSplit and without; sklearn sparse regressors (Lasso, ElasticNet, OMP) wrapped | none | **Stale v1 API** (`t_default`, `multiple_trajectories=`) |
| `5_differentiation/` (28) | Compare differentiation methods | sine/abs/step toy fns, linear oscillator, Lorenz, noisy | FD, SmoothedFD, SpectralDerivative, SINDyDerivative kinds: finite_difference, savitzky_golay, spline, trend_filtered, spectral, kalman; save_smooth | `derivative` pkg | **Stale**: `SINDy(t_default=dt)`, `fit(quiet=True)`. Skipped in tests. **Timing bug**, §2.4 |
| `6_deeptime_compatibility.ipynb` (9) | Deeptime objects | Lorenz | `ps.deeptime.SINDyEstimator`/`SINDyModel` | none (deeptime API only mimicked) | **Stale**: `SINDyEstimator(t_default=dt)`, `SR3(threshold=0.5)`. Both raise TypeError in 2.1.0 **[CONFIRMED]** |
| `9_sindypi_with_sympy.ipynb` (28) | SINDy-PI Feature Overview | Michaelis-Menten 1D, high-order ODE, implicit PDE (Burgers-type) | SINDyPILibrary (variants), SINDyPI optimizer, PDELibrary/WeakPDELibrary with implicit terms, sympy post-processing of implicit models | sympy, cvxpy | stale v1 args (`thresholder=`, `nu=`) |
| `10_PDEFIND_examples.ipynb` (33) | PDEFIND Feature Overview | KdV, Kuramoto-Sivashinsky, Burgers, 2D and 3D reaction-diffusion; Rudy et al. Alg. 2 | PDELibrary (incl. spatial derivative checks), STLSQ/SR3/ConstrainedSR3/SSR/FROLS, EnsembleOptimizer, CustomLibrary | `data/kdv.mat`, `kuramoto_sivishinky.mat`, `burgers.mat`; RD generated in-notebook | stale (`SR3(threshold=…, thresholder=…, nu=…)`, `unbias=`). Removed on master (`46021ba`, consolidated into `howto_PDE`) |
| `11_SSR_FROLS_examples.ipynb` (20) | SSR and FROLS (greedy) | Lorenz | SSR (coefficient & model_residual criteria), FROLS, tracking test MSE per iteration, noise sweep with 10 noise instances | none | mostly v2-compatible (feature_names in fit) **[HYPOTHESIS]** |
| `12_weakform_SINDy_examples.ipynb` (45) | Weak/Integral SINDy Feature Overview | Lorenz (weak ODE), Burgers 20% noise, 2D compressible isothermal flow, KS, 2D/3D RD | WeakPDELibrary (ODE and PDE), mixed function-derivative terms, comparison with strong PDELibrary under noise, SmoothedFD | `burgers.mat`, `kuramoto_sivishinky.mat` | stale v1 args. Removed on master |
| `13_ensembling.ipynb` (32) | Ensembling Feature Overview | Lorenz, KS (weak) | Ensemble-SINDy (Fasel et al. 2022): bagging, bragging, library ensembling (V3/V4/P5 variants), coefficient distributions, ~1000 models, 95% bounds on trajectories, achievability plots (Maddu 2019) | `kuramoto_sivishinky.mat` | **stale** (`fit(ensemble=True, library_ensemble=True, quiet=)` v1 API). Also documents the **v1 pitfall: `print` used median coefs, `simulate`/`predict` used the last fitted model** |
| `15_pysindy_lectures.ipynb` (68) | PySINDy YouTube tutorials summary | Lorenz, Lorenz+control, enzyme, KS | hyperparameter choice, derivative methods, more data, ensembles, constraints, TrappingSR3, weak form, SINDy-PI, PDEs, regularizer choice | `kuramoto_sivishinky.mat`; cvxpy | stale v1 API |
| `data/` (101 MB) | – | `burgers*.mat` (3), `cavityGalerkin.mat`, `cavityPOD.mat` (15.6 MB), `kdv.mat`, `kuramoto_sivishinky.mat`, plasma trajectories/SVs (.txt), `vonKarman_pod/` (POD modes, Galerkin 3/9 models, nek snapshot), `auto/` (AUTO continuation files for snaking/pattern formation, SINDy-CP), `optimizer_summary.jpg` | – | used by in-repo and some external examples |

Notebook status:
- Last v2.1.0-era edits of notebooks 4, 6, 9, 11 and 15 are dated 2023-02-25. Notebooks 10, 12 and 13
  were last edited 2023-11-30, which is before the v2 API changes (2024–2025).
- `.github/workflows/notebooks.yml` executes every `.ipynb` twice a month. With the stale arguments
  above, those runs must fail. **[HYPOTHESIS: CI status not observable offline]**
- `examples/README.rst` links `./4_scikit_learn_compatibility/example.ipynb`, but the file is a top-level
  `4_scikit_learn_compatibility.ipynb`. The docs build relocates files, so this link may only resolve
  in the built docs.

### 2.2 External examples (`examples/external.yml`, pulled at docs-build time)

All external examples come from dynamicslab GitHub repositories, pinned by short SHA. The docs build
needs network access.

| key | repo@ref | Content |
|---|---|---|
| `original` | sindy-original-example@30f4dcd | Reproduces the PNAS 2016 paper: linear 2D, cubic 2D, linear 3D, Lorenz, cylinder wake, logistic map, Hopf |
| `plasma` | sindy-addl-examples@1374625 | ConstrainedSR3 on plasma POD modes (old example 7) |
| `trapping` | sindy-addl-examples@eba3fdb | TrappingSR3 (Kaptanoglu 2021 PRF), local trapping + enstrophy (Peng et al.), dysts, von Kármán (old example 8/19) |
| `cavity-flow` | sindy-addl-examples@2640223 | Shear-driven cavity Re=7500 (Callaham 2021) (old example 14) |
| `benchmarks` | sindy-addl-examples@30ed6b7 | **Noise-robustness benchmark paper** (old `16_noise_robustness`) |
| `sindy_cp` | sindy-addl-examples@36401db | SINDy-CP parameterized pattern formation (old example 17) |
| `stable_linear_sr3` | sindy-addl-examples@0fef3c8 | StableLinearSR3 on POD and state-space models (old example 18) |
| `sbr` | sindy-addl-examples@ba5b7b66 | Bayesian SINDy post-analysis with ArviZ (old example 19) |

"Most are meant to be run on a specific version of pysindy and are not necessarily kept up to date"
(README). `notify-experiments.yml` sends a `repository_dispatch` to both external repositories on every
push to main.

### 2.3 Example numbering history

- **v1.7.5:** examples 1–18. Example 1 was a single notebook. 2 = introduction_to_sindy, 3 =
  original_paper, 7 = plasma, 8 = trapping_sindy_paper, 14 = cavity_flow, 16 = noise_robustness,
  17 = parameterized_pattern_formation, 18 = linear_stable_models.
- **Later additions:** 19 = bayesian_sindy and 19 = trapping_models_extended (the number 19 was used twice).
- **v2.0.0:** 2, 3, 7, 8, 14, 16–19 were removed from the repo and externalized
  (`4935e78` "Remove example 16 to remote repo", 2025-08-21). `external.yml` was added.
- **v2.1.0:** `tutorial_1`/`tutorial_2` were added and `2_introduction_to_sindy` was replaced.
- **Master:** notebooks 10 and 12 were removed and `howto_PDE/` was added.

### 2.4 Confirmed defects in examples

- **[CONFIRMED]** `5_differentiation/example.py` lines ≈305–322 are meant to time
  `SINDyDerivative(kind="spectral")` against `ps.SpectralDerivative`. The second call is
  `ps.SpectralDerivative(y_noisy, x)`, and the signature is `(self, d=1, axis=0)`. So it **constructs an
  object with d=array, axis=array and differentiates nothing**. The published timing comparison measures
  only the constructor.
- **[CONFIRMED]** `6_deeptime_compatibility`: `SINDyEstimator(t_default=dt)` and `SR3(threshold=0.5)`
  raise TypeError in 2.1.0.
- **[CONFIRMED]** `5_differentiation`, `4_*`, `9_*`, `10_*`, `12_*`, `13_*` and `15_*` use v1-only
  arguments: `t_default`, `quiet`, `multiple_trajectories`, `ensemble=`, `thresholder`, `nu`, and
  `threshold` for SR3.

### 2.5 The benchmark-paper example (old `16_noise_robustness`, now external `benchmarks`)

Files were recovered from `4935e78^` into `scratchpad/audit_hist/ex16/`: `16_benchmark_paper.ipynb`
(21 cells), `optimizer_comparison.ipynb`, `visualization.ipynb`, `run_all.py`, `utils.py` (1700+ lines)
and precomputed `data/errors_*`.

It reproduces Kaptanoglu, Zhang, Nicolaou, Fasel & Brunton (2023), arXiv:2302.10787, "Benchmarking
sparse system identification with low-dimensional chaos".

- **Systems:** 70 polynomial chaotic systems from Gilpin's `dysts` database. Arneodo,
  HindmarshRose and AtmosphericRegime are excluded. True coefficient matrices come from
  `dysts.equation_utils.make_dysts_true_coefficients`.
- **Data:** 1000 points per trajectory, 100 points per dominant period, 5 train trajectories + test
  trajectories per system, initial conditions on the attractor.
- **Noise:** 0%, 10% and 100% of the RMS of the training data (Gaussian).
- **Algorithms:**
  - STLSQ
  - SR3 (ν=1 and ν=0.1)
  - Lasso
  - MIOSR (requires a Gurobi licence)
  - STLSQ with weak form
- **Model selection:**
  - Pareto scan over `tol_iter=300` thresholds.
  - Each candidate is an `EnsembleOptimizer` with `n_models=10`, `n_subset=50%` and `replace=False`.
  - The best model minimizes the finite-sample-corrected AIC (Mangan 2017) on test trajectories.
- **Metrics:**
  - normalized ẋ RMSE on test data
  - normalized total coefficient error ‖Ξ_true − Ξ‖/‖Ξ_true‖
  - per-term relative coefficient errors
  - best thresholds
  - condition numbers
  - compute time
  - a stringent test: integrate 10 new initial conditions and compare attractors
- **Correlation analysis:** errors against dynamical properties: max Lyapunov exponent, scale
  separation, mean-equation description length (MEDL, as in AI Feynman 2.0) and nonlinearity degree.
  Reported conclusion: "to leading order optimizer performance is independent of the dynamical
  properties".
- **Methodological issues found by reading `utils.py`** (relevant for our own benchmark design; do
  not copy):
  - **[CONFIRMED]** `normalized_RMSE` and `total_coefficient_error_normalized` call
    `np.linalg.norm(A, ord=2)` on 2-D arrays. That is the **spectral norm (largest singular value), not
    Frobenius/RMSE**.
  - **[CONFIRMED]** `AIC_c` uses `N*log(‖·‖₂²)` with the same spectral norm, not the residual sum of
    squares. `N` is the sample count only, not samples × states.
  - **[CONFIRMED]** `coefficient_errors` divides by the signed `xi_true[i,j]`, which gives negative
    "relative errors".
  - **[CONFIRMED]** `success_rate` is unimplemented (`print("to do")`).
  - **[CONFIRMED]** `run_all.py` suppresses all warnings with `warnings.filterwarnings("ignore")`.
  - **[CONFIRMED]** In the commit history, weak-form library ordering forced manual reordering of true
    coefficients (`weakform_reorder_coefficients`). Commits `1d45892` and `453ed8d` record that this
    reordering produced **incorrect published-intermediate numbers** until it was fixed.
  - **[CONFIRMED]** `f773f34`: the Rudy Alg. 2 example scored `xtest` without the matching `ttest`, so
    errors were computed incorrectly.

**Lesson:** our benchmark harness must use Frobenius/RMS metrics with explicit definitions and
canonical, name-keyed coefficient alignment rather than positional reordering. It must use seeded
noise and not suppress warnings. Selection criteria must be frozen before results are seen.

---

## 3. `asv_bench` (airspeed velocity)

At v2.1.0 the setup is minimal. The two benchmark docstrings are copy-paste from the ASV template
("iterating over dictionaries").

| File | Benchmark | What it measures |
|---|---|---|
| `finite_difference_1D.py` | `FiniteDifferenceBM.time_derivative`, `peakmem_derivative` | `FiniteDifference()` on t=arange(0,2π,0.01) (≈629 points). Note: it differentiates `t` with respect to `t`, so x_dot is 1 |
| `inference.py` | `InferenceBM.time_a_predict`, `peakmem_a_predict`, `time_batch_predict`, `peakmem_batch_predict` | default `SINDy()` fit on a 100-point 2-state exponential, then `predict` on 1 row and on 1000 rows |

Configuration:
- `asv.conf.json`: virtualenv, branch `main`, builds with `python -m build`.
- CI runs `asv continuous base pr -e` on PRs. On main it runs `asv run` and `asv publish`, and pushes to
  gh-pages.

Not benchmarked at v2.1.0:
- `fit` of any optimizer
- library transform scaling (polynomial degree, number of states)
- PDE and weak libraries
- `simulate`
- ensembles
- memory for large libraries

Master (post-2.1.0) adds:
- `defaults.py`: `SINDy` and `WeakSINDy` on Lorenz via the external `sindy_exp.gen_data`. It tracks
  `time_fit`, `peakmem_fit` and `track_score_fit`, plus the same three metrics for `fit_predict`.
- `special.py`: steady PDE-FIND and weak steady PDE. It tracks coefficient MAE via
  `sindy_exp.coeff_metrics`, plus time and peak memory.

The `sindy_exp>=0.4.0` package becomes a dev dependency.

**Lesson:** upstream has almost no performance baseline. Our M1/M2 baselines must be produced by our own
harness, not inherited.

---

## 4. Packaging, CI, docs, dependencies

### 4.1 `pyproject.toml` (v2.1.0)

- Build: setuptools + setuptools-scm, which writes `pysindy/version.py`. `packages=["pysindy"]` lists
  only the top-level package. Subpackages are still shipped: the installed 2.1.0 RECORD lists 26 files
  under `pysindy/optimizers/` **[CONFIRMED]**. The likely mechanism is setuptools-scm's git file finder
  combined with `include_package_data`, which ships them as package data. **[HYPOTHESIS]** This is
  fragile packaging, so we should use explicit package discovery.
- `requires-python >=3.10`. Classifiers list 3.10–3.13. Master bumps the minimum to 3.11 (`f10ff1f`).
- **Runtime dependencies:**
  - `scikit-learn>=1.1, !=1.5.0, !=1.6.0, !=1.7.1`. The exclusions record repeated breakage from
    sklearn private-API and behavioural changes, e.g. 1.6 squeezing single-target ridge output (`8b8f0a5`).
  - `numpy>=2.0` (since `f393d42`, 2025-07)
  - `derivative>=0.6.2`
  - `scipy`
  - `typing_extensions`
- **Extras:**
  - `dev`: asv, matplotlib, seaborn, **pytest>=6.2.4,<8**, black, build, pytest-cov,
    pytest-lazy-fixture, flake8-builtins-unleashed, jupyter, jupytext, pre-commit, hypothesis,
    jupyter-contrib-nbextensions. Master adds `sindy_exp>=0.4.0`.
  - `docs`: ipython, nbsphinx, pandoc, requests, sphinx-rtd-theme, sphinx==8.2.3, pyyaml,
    sphinxcontrib-apidoc, matplotlib.
  - `miosr`: `gurobipy>=9.5.1,!=10.0.0`. This is a commercial solver, and large problems need a licence.
  - `cvxpy`: `cvxpy>=1.5`, `scs>=2.1,!=2.1.4`. Used by ConstrainedSR3, TrappingSR3, SINDyPI and
    StableLinearSR3.
  - `sbr`: `numpyro`, `jax`, for SBR.
- **Optional-import pattern [CONFIRMED]:**
  - `pysindy/__init__.py` and `optimizers/__init__.py` wrap ConstrainedSR3, MIOSR, SINDyPI,
    TrappingSR3, StableLinearSR3 and SBR in `try/except (ImportError, NameError): pass`.
  - In `sindy-ref` (no cvxpy, jax or gurobipy), `ps.ConstrainedSR3` and the others **silently do not
    exist**.
  - `optimizers.__all__` still lists them, so `from pysindy.optimizers import *` raises.
  - The user gets `AttributeError` with no hint about the missing extra.
  - Lesson: use lazy imports with an explicit "install extra X" error.
- Tooling:
  - black (line length 88)
  - flake8 (configured in `.flake8`, ignoring W503 and E203)
  - pre-commit: reorder-python-imports, black 22.3, flake8 5.0.4, rst checks, sphinx-lint, codespell,
    EOF/whitespace, and large files capped at 775 kB
  - `.readthedocs.yml` (Ubuntu 22.04, py3.11, extras docs+cvxpy+miosr+dev)

### 4.2 CI workflows (`.github/workflows`)

| Workflow | Trigger | What |
|---|---|---|
| `main.yml` › Linting | push/PR to main | `pre-commit run --all-files` (py3.10). Master changes this to lint the diff only |
| `main.yml` › Build | push/PR | `pip install .` and `import pysindy` (py3.10) |
| `main.yml` › Docs | push/PR | `pip install -e .[docs,cvxpy,miosr,sbr]`, then `sphinx -W` (warnings are errors), artifact upload |
| `main.yml` › Tests | after lint | matrix **py3.10 and 3.12** only. `pip install .[dev,miosr,cvxpy,sbr]`, `pip freeze` saved as an artifact, `coverage run -m pytest test -m "not slow"`, Codecov |
| `main.yml` › Benchmarks | after tests | ASV continuous (PR) or run+publish (main → gh-pages), py3.12 |
| `notebooks.yml` | cron on the 6th and 21st of each month | runs every `examples/*.ipynb` via nbconvert on py3.10, installing `.[cvxpy,miosr] sympy nbconvert jupyter matplotlib seaborn pandas dysts` |
| `notify-experiments.yml` | push to main | repository_dispatch to sindy-original-example and sindy-addl-examples |
| `release.yml` | GitHub release published | `python -m build`, PyPI publish (token) |
| `main-to-master.yml` | push to main | force-resets the legacy `master` branch to `main` |
| `draft-pdf.yml` | push/PR | JOSS paper draft (`docs/JOSS2/paper.md`) |

CI gaps:
- Tests always run with all extras installed, so the "no optional deps" import path is untested.
  Only the Build job does a bare `import pysindy`.
- No macOS, Windows or GPU runners.
- No numpy/sklearn version matrix.
- Lint uses black 22.3, which is old.

### 4.3 Docs

- Sphinx 8.2.3 + nbsphinx + autosummary (`7298915` replaced apidoc) + napoleon + mathjax + intersphinx.
- A custom `pysindy-example` directive in `docs/conf.py` copies examples and **fetches external
  notebooks from GitHub at build time** (`_grab_external_examples`, `fetch_notebook_list`), so builds
  need network access.
- Pages: index, api, objects, summary, tips, academic, contributing, Youtube.
- JOSS papers: JOSS1 (de Silva et al. 2020) and JOSS2 (Kaptanoglu et al. 2022).

### 4.4 Consequence for the local reference environment

To run the upstream suite as CI does, `sindy-ref` needs these packages installed into it:
- pytest<8
- pytest-lazy-fixture
- pytest-cov
- hypothesis
- jax
- numpyro
- cvxpy
- scs
- nbformat, nbconvert and ipykernel for the notebook tests
- optionally gurobipy (size-limited licence)

Without jax the suite does not collect. Without cvxpy many tests fail with NameError or ImportError,
because optimizers are missing from the namespace.

---

## 5. Git history of bug fixes

### 5.1 History provenance and release dates

- Tags `v0.1.0`–`v0.10.0` (2017-02 to 2019-04) are inherited **sparsereg** history (Markus Quade):
  root commit `3a9a0d5` 2017-01-29, tree `sparsereg/`.
- PySINDy proper begins with `506819d` (2019-05-13, "Renamed project to sindy") and `2f800df`
  (2019-10-22, "Initial minimal working version").
- Non-merge commits per year: 2019: 95, 2020: 404, 2021: 261, 2022: 361, 2023: 217, 2024: 247, 2025: 55,
  2026 (to 03-24): 102.
- Top authors: Jake Stevens-Haas (≈508, combining aliases), Brian de Silva (≈410), Alan Kaptanoglu
  (≈414), Zachary Nicolaou (143), Kathleen Champion (108).

| Tag | Date | Tag | Date | Tag | Date |
|---|---|---|---|---|---|
| v0.1.0* | 2017-02-02 | v1.0.0 | 2020-05-13 | v1.6.1 | 2022-01-12 |
| v0.2.0* | 2017-02-14 | v1.0.1 | 2020-06-23 | v1.6.2 | 2022-01-25 |
| v0.6.2* | 2017-07-25 | v1.0.2 | 2020-06-30 | v1.6.3 | 2022-01-27 |
| v0.6.4* | 2017-08-22 | v1.0.3 | 2020-07-07 | v1.7 | 2022-04-30 |
| v0.7.0* | 2017-11-05 | v1.1.0 | 2020-07-15 | v2.0.0-rc1 | 2022-07-13 |
| v0.8.0–0.8.4* | 2017-11 – 2018-02 | v1.2.0 | 2020-08-29 | 1.7.1 (no "v") | 2022-07-26 |
| v0.9.0* | 2018-04-25 | v1.2.1 | 2020-09-18 | v1.7.2 | 2022-10-05 |
| v0.10.0* | 2019-04-06 | v1.2.2 | 2020-10-01 | v1.7.3 | 2023-01-16 |
| v0.11.0 | 2020-01-29 | v1.3.0 | 2020-12-08 | v1.7.4 | 2023-04-05 |
| v0.12.0 | 2020-02-07 | v1.4.0 | 2021-06-06 | v1.7.5 | 2023-04-07 |
| v0.13.0 | 2020-02-19 | v1.4.1/1.4.2 | 2021-06-07 | v2.0.0-rc2 | 2025-04-14 |
| v0.14.0/0.14.1 | 2020-04-10 | v1.4.3 | 2021-07-07 | v2.0.0-rc3 | 2025-07-28 |
| v0.15.0 | 2020-05-01 | v1.5 / v1.5.1 | 2021-12-05 | v2.0.0 | 2025-08-21 |
| v0.15.1–0.15.3 | 2020-05-04 | v1.6 | 2022-01-05 | **v2.1.0** | **2026-01-08** |

\* = sparsereg ancestry, not PySINDy. Note the 2.5-year gap between v1.7.5 (2023-04) and v2.0.0
(2025-08). v2.0.0-rc1 dates from 2022 and predates most v2 work.

### 5.2 Significant historical bug fixes

Mining method:
- `git log --since=2019-10` with grep for `bug|fix|wrong|incorrect|regression|numerical|sign|shape|transpose|axis|broken|nan|overflow`.
  This gave ≈595 matches, plus ≈173 matches for the stricter pattern.
- Diffs were read for every row marked †.

| Commit | Date | Area | What was wrong | Lesson for a new implementation |
|---|---|---|---|---|
| `7b149a0` | 2019-11-13 | core/diff | NaN derivatives (FD endpoints) broke fitting | Explicit NaN/endpoint policy: drop rows consistently in Θ and ẋ |
| `2671684`,`2e63975`,`324479f` | 2019-11 | input validation | `validate_input` mishandled `t=None`, and that broke `simulate` | Test every accepted form of `t` |
| `d2ac11a` | 2019-11-08 | Lasso wrapper | `max_iter` not forwarded | Parameter plumbing tests (`get_params` round trip) |
| `a7fcfbc` | 2020-01-13 | `coefficients()` | Returned only part of the coefficient matrix | One canonical coef array (n_targets × n_features) |
| `0c337f9`,`3f7f7ce`,`56d1a52`,`4ebd906` | 2019-10 – 2020-01 | printing | Precision ignored; equations printed incorrectly | Generate equations from the same (name, coef) pairs used for predict; test strings |
| `95a8b60`, `de63070` | 2020-02 | unbias | Unbias step bug | Unbias = OLS on the support, tested against lstsq |
| `1ac6126`† | 2020-02-10 | STLSQ | When the threshold removed all terms for one target, regression/unbias crashed (guard used `np.any` over all rows) | Handle empty supports per target; warn and return zeros |
| `03fff93`,`788d1c6` | 2020-02-10 | SR3 | Coef matrix initialized and stored in history with the wrong (transposed) shape | Fix one layout and assert shapes internally |
| `f2d34e1`† | 2020-02-12 | equations | Scalar vs vector intercept: one intercept applied to all equations | Avoid intercept special cases; the bias is a library column |
| `1245fdf`† | 2020-02-12 | wrapped sklearn optimizers | Single-target external regressors return 1-D predictions | Normalize shapes at the wrapper boundary |
| `49eb9f6`† | 2020-04-27 | SINDyC | predict/score split the control columns incorrectly | Controls as a separate argument end to end |
| `a5443a5`† | 2020-06-30 | `score` | `metric(x_dot_predict, x_dot)`: **arguments swapped, so R² was computed with the wrong reference** (R² is asymmetric) | Always `metric(y_true, y_pred)`; test against hand-computed R² |
| `8afdc83` | 2020-06-23 | sklearn compat | `check_is_fitted` signature changed in sklearn 0.22 | Do not depend on sklearn internals |
| `9d58553` | 2020-09-29 | SINDyC simulate | Bad assumption about the shape returned by a callable `u(t)` | Validate the output shape of `u(t)` once |
| `6075bb4`† | 2020-10-21 | ConstrainedSR3 | Constraint matrix column order (target-major vs feature-major) was ambiguous, so constraints landed on the wrong coefficients. `constraint_order` added | Define constraint vectorization explicitly and test it with a known constrained solution |
| `bd157c7`† | 2021-02-13 | trapping (clSR3) | `pinv` of an ill-conditioned H blew up small singular values, so `rcond=1e-8` was hacked in; `eig` used on a symmetric matrix | Use `eigh` for symmetric matrices and regularized or Cholesky solves; report conditioning |
| `6e925c1`/`762f882` | 2021-06-06 | discrete SINDyC simulate | A multi-dimensional `u[i]` passed as 1-D was misinterpreted as several samples | Keep explicit 2-D control rows |
| `75b3aa7`† | 2021-08-02 | SINDyPILibrary | A constant function was duplicated r times, giving an oversized and collinear library | Deduplicate constant/bias terms in combinatorial libraries |
| `db619fb` | 2021-09-28 | PDELibrary + sklearn 1.0 | Sparse-grid misuse gave poor PDE identification; `n_input_features_`→`n_features_in_` rename | – |
| `3af5ada`† | 2021-10-20 | `normalize_columns` | `np.linalg.norm(x, 2)` with no axis returned the **spectral norm of the whole Θ (one scalar)**, so no column normalization happened | Always pass `axis`; test that column norms equal 1 |
| `a4d454b`† | 2021-11-18 | ConstrainedSR3/Trapping (cvxpy) | Weighted L1/L2 penalties changed from `w*xi` to `np.ravel(w) @ xi`. That is a **scalar inner product, so the penalty became \|Σwξ\|, not Σw\|ξ\|**. The "fix" introduced a bug that stayed in v1.7.5 until `3d791e2` (2024). v1.7.5 also used an unsquared `norm2` for L2 and `prox_l2 = 2λx`, which is not a proximal operator | Test each penalty and prox against a NumPy reference definition; prox(L2) = x/(1+2λ) |
| `ec26dba`† | 2021-12-05 | TrappingSR3 | "Trivial constraint" check `np.all(PL_) and np.all(PQ_)` had **inverted logic** (should be `== 0`) | Unit-test guard conditions |
| `cd76ce4`† | 2021-12-21 | FiniteDifference | 3rd-derivative **non-uniform-grid scale factor wrong** (`(Δt/2)^3` → `(Δt/4)^3`, Δt being a 4-step span) | Convergence-order tests for every (d, order, uniform/non-uniform, endpoint) combination |
| `c60e4b7`, `737b1d4` | 2021-12 | weak library | Mixed-derivative weak terms "not quite right"; FD d=3 with axis bug | Analytic test functions for weak integrals |
| `a0e6f57`,`642989c`,`b947826` | 2022-01 | PDE/Weak libraries | Multiple trajectories and ensembling reshaping broken | Use one trajectory abstraction everywhere |
| `660e56b` | 2022-01-20 | PDE/Weak libs | Attribute typo `n_input_features_` | – |
| `bdf929a`† | 2022-06-01 | PDE/Weak libraries | Zero-order multi-index (0,…,0) included as a "derivative", duplicating function terms | Exclude the trivial multi-index; check the library has no duplicate columns |
| `0ded480`† | 2022-06-06 | EnsembleOptimizer (library ensemble) | Coefficients from reduced libraries appended to `coef_list` without re-embedding into the full feature index, so averages were misaligned | Always scatter back to the full index set before aggregating |
| `a350dad`, `e3dc2ce` | 2022-06 | predict with controls | Time axis relabelled before concatenating controls; predict shaping wrong | – |
| `3861b04`,`f9ed6b9` | 2022-06-08 | sample concatenation | `concat_sample_axis` did not actually concatenate or flatten spatial axes (vstack relied on implicit axis) | Flatten (space × time) samples explicitly in one place |
| `9dce514` | 2022-06-08 | PolynomialLibrary | Broken on sparse inputs | Decide whether sparse input is supported; if so, test it |
| `965be47`† | 2022-06-12 | GeneralizedLibrary | Preallocated output had the wrong shape for weak PDE (output size ≠ n_samples) | Concatenate library outputs; do not presume shapes |
| `5d34052` | 2022-06-14 | AxesArray | `np.mean(AxesArray, axis=0)` recursed infinitely (ufunc `out=`) | ndarray subclassing is fragile; avoid it |
| `7165a5a`† | 2022-06-14 | TrappingSR3 verbose | `q % (max_iter//10)` caused ZeroDivisionError when max_iter<10 | – |
| `7b16aec`/`a7f94bf` | 2022-06-17 | SINDyDerivative | `set_params` did not follow the sklearn interface | Implement get/set_params generically |
| `1128a5a8`† | 2022-06-30 | PDELibrary.transform | Mixed partials applied each axis derivative to `x` instead of the accumulated `derivs`, so **u_xy was computed as u_y** | Test mixed partials on an analytic field |
| `b4f9043`† | 2022-07-08 | SINDyDerivative | `smoothed_x_` read from a nonexistent attribute; fell back silently to the raw x | Never use `except AttributeError` fallbacks for numerics |
| `e23acb8`† | 2022-09-12 | SmoothedFiniteDifference | Superclass call overwrote `smoothed_x_` after it was set | Avoid stateful side effects in differentiators; return values |
| `f773f34` | 2022-08-31 | example (Rudy Alg. 2) | Scored `xtest` without `ttest`, so errors were wrong | – |
| `1d45892`, `453ed8d` | 2023-01 | benchmark paper | True coefficients reordered inconsistently for the weak library, giving wrong error numbers | Align coefficients by term name, not position |
| `2008cc2`† | 2023-04-25 | WeakPDELibrary (#321) | Mixed function×mixed-derivative terms used the wrong differentiated inputs | Analytic weak-integral tests |
| `f83bf20`,`0af7426`† | 2023-04-25 | PDE/Weak feature names (#315) | **Feature names did not match column order** of the transform | Generate names and columns from one term list |
| `14f4af9`† | 2023-07-07 | PolynomialLibrary (#365, #367) | Fast CSR expansion relied on a **private sklearn Cython function and a pysindy bug**; broke with sklearn 1.3 | Do not import private APIs |
| `06f8a40`† | 2023-07-24 | unbias design | Unbias applied by the SINDy-level wrapper, so optimizers could not refuse it | Unbias belongs to the optimizer contract |
| `0c33870`,`6281cb4`,`8a357fd`† | 2023-07-29 | SR3/ConstrainedSR3/MIOSR | Unbiasing silently undid trimming and constraints (nonsensical); now raises ValueError | Make incompatible options errors, not silent overrides |
| `f51475c`† | 2023-07-29 | BaseOptimizer | **Regression**: NaN-sample dropping lost when the SINDyOptimizer wrapper was removed | Regression tests for every refactor of data flow |
| `f8adda3`,`b863f03` | 2023-07 | WrappedOptimizer | `ind_`, `intercept_` and `coef_` set incorrectly | – |
| `8b4a667`† | 2023-08-14 | STLSQ `sparse_ind` (#385) | `coef_` wrong when only some indices were sparsified | – |
| `d014af4`† | 2023-09-02 | STLSQ semi-sparse unbias | Index mask for `_unbias` incorrect | – |
| `80f2363` | 2023-08-23 | EnsembleOptimizer | `n_subset=None` rejected despite being the documented default | – |
| `21e13aa` | 2023-11-27 | cvxpy solves | Solver `ValueError` not caught | Explicit solver-failure handling and status reporting |
| `f737ae1`† | 2024-01-03 | PDE/Weak libraries | **Mutable default** `function_library=PolynomialLibrary(...)` instance shared across all instances (fitted state leaked) | Never use estimator instances as defaults |
| `3730a91`† | 2024-01-08 | trapping `_make_constraints` | Term count ignored `include_bias` | – |
| `b8c8739`,`17842da`,`264f8b3`,`3dacb89`,`323d115`,`93f14a7`,`f0fc6b3`,`e0eb87e`,`098d231` | 2024-01 – 02 | AxesArray | About 20 commits: axis sort on insert/remove, `transpose` and `einsum` bugs, `linalg_solve` alignment, `tensordot` int axes, infinite recursion in einsum, `np.ravel` | Same lesson as above: plain arrays plus documented shape conventions |
| `d6ee083`,`280869a` | 2024-01, 06 | trapping | Cholesky failed on ill-posed problems; switched to `pinv` with a warning; rcond increased for MHD | Report conditioning and choose solvers deliberately |
| `efb1ec7`,`f419409`† | 2024-05-07 | TrappingSR3 PQ | PQ projection assumed a **nonstandard polynomial term ordering** different from `PolynomialLibrary.powers_` | Derive structure from the library's own term metadata |
| `76b7dbf`† | 2024-06-19 | TrappingSR3 | Non-accelerated gradient step taken from the **previous** iterate instead of the current one, so it did not converge | Write each algorithm against its paper equation and test convergence on a toy problem |
| `6444890`† | 2024-06-27 | trapping constraints | `zip(range(n_tgts), mixed_terms)` truncated the a_i²a_j constraints to n_tgts (need C(n,2)), so **constraints were missing for n≥4** | Never truncate by `zip` when counts differ |
| `263dea1`,`e2be296`,`7120b19` | 2024-07 – 08 | enstrophy trapping | Constraints on Q instead of PQ; projections in wrong axis order (tensordot); missing √P factors; symmetrized L used instead of L | – |
| `c152b59`† | 2024-08-21 | TrappingSR3 local | PQᵀPQ computed after the mod-matrix projection, so not all nonlinearities were minimized | – |
| `3d791e2`† | 2024-09-10 | SR3 prox/regularization (#394) | Weighted-L0 prox used **transposed thresholds**; regularizer values wrong; weights relied on broadcasting; cvxpy weighted penalties wrong (see `a4d454b`) | One prox/penalty module with a reference test table |
| `a4a7729`,`6747bf7`,`9b5130a`,`4d27145`† | 2024-09-18 | SSR (#532) | `history_`/`err_history_` misaligned by one (initial guess); model chosen by **argmin of training error, which is degenerate** (always the densest model); replaced with an inflection-point criterion (still on training error) | Model selection on training error is meaningless; use held-out data or an information criterion |
| `42e12e7`, `a7eb890` | 2024 | SR3, MIOSR | Not picklable (closures) | Avoid closures stored as attributes |
| `8b8f0a5`† | 2025-01-11 | SSR | sklearn 1.6 `ridge_regression` squeezes single-target output | Do the linear algebra yourself (lstsq/cho) |
| `069afc9`† | 2025-05-04 | EnsembleOptimizer (#618) | Default `n_subset=0.6n` even when bootstrapping with replacement (should be n) | – |
| `6f3b882` | 2025-08-12 | SINDy.fit (#628) | **Silent default `t_default=1`** (dt=1 when t omitted) removed; t is now required | Never silently assume dt |
| `0d5f6cf` | 2025-09-05 | TensoredLibrary (#540) | Nested tensored libraries assigned `inputs_per_library` incorrectly | – |
| `f37390a` | 2026-01-05 | BaseOptimizer (#667) | Used sklearn private `_preprocess_data` | – |
| *Post-2.1.0 (bugs present in the pinned release):* | | | | |
| `467a8ca` | 2026-03-12 | SINDy.predict | "Was silently broken for PDEs". Output reshaped via the fitted spatial grid, not the input shape | **[HYPOTHESIS, not reproduced]** v2.1.0 predict is wrong for PDE inputs whose grid differs from the fit |
| `43d695d` | 2026-03-12 | predict/fit with controls | Prediction shapes wrong with controls (shapes recorded after concatenating u) | Check in differential tests |
| `426d98f`, `b3de43f`, `9159c23`, `8d51234` | 2026-02 – 03 | new WeakSINDy | Weak u̇ calculation, feature-name alignment, term ordering, multi-trajectory handling | – |
| `56ddb85` | 2026-02-24 | general | Size-1 arrays used as scalars fail on Python 3.14 / numpy | Use `.item()` explicitly |

### 5.3 Recurring problem areas (churn)

Non-merge commits touching each file since 2019-10, with the subset whose messages match
bug/fix/wrong/incorrect in parentheses:

| Module | Commits (bug/fix) | Lines changed (+/−) | Notes |
|---|---:|---:|---|
| `pysindy.py` → `_core.py` (renamed) | 195+33 = 228 (50+12) | 6230 + 2130 | Input shape/trajectory handling dominates |
| `optimizers/trapping_sr3.py` | 133 (47) | 6239 | Highest bug density among algorithms; plus deleted variants `trapping_generalized_sr3.py` (1560), `constrainedlasso_sr3.py`, `proxgrad_bounded_sr3.py`, `wminimization_sr3.py`, `sr3_enhanced.py` |
| `utils/base.py` | 119 (32) | 2667 | Validation, prox, reshaping |
| `utils/axes.py` (AxesArray) | 83 (31) | 2626 | ndarray subclass with named axes |
| `feature_library/pde_library.py` | 82 (28) | **9681** (most churned file) + `pde_library_old.py` 2289 | |
| `feature_library/weak_pde_library.py` | 76 (23) | 7837 | Replaced by `_weak.py`/`WeakSINDy` on master (2921) |
| `optimizers/constrained_sr3.py` | 73 (24) | 2119 | |
| `feature_library/base.py` | 71 (29) | 2064 | Concat/tensor/generalized machinery |
| `optimizers/base.py` | 68 (27) | 981 | Unbias, ensemble, NaN, normalize |
| `optimizers/sr3.py` | 59 (22) | 1194 | |
| `optimizers/stlsq.py` | 55 (17) | 753 | |
| `feature_library/polynomial_library.py` | 45 (19) | 1268 | |
| `feature_library/generalized_library.py` | 41 (19) | 986 | |
| `optimizers/ssr.py` / `frols.py` | 22 / 20 | – | |
| `differentiation/finite_difference.py` | 31 (11) | 1902 | |

Main themes:
1. Data-shape and trajectory plumbing: AxesArray, multiple trajectories, spatial grids, controls.
2. TrappingSR3 mathematics.
3. PDE and weak-form libraries: term ordering, names, mixed derivatives.
4. Regularizer and prox definitions.
5. Unbias semantics.
6. Breakage from sklearn private APIs and behaviour changes.

Algorithmic cores such as STLSQ and FD have relatively few, but non-trivial, numerical bugs.

### 5.4 Additional confirmed issues in v2.1.0 (found during this audit)

Reproduced with `scratchpad/audit_hist/repro_checks.py` on pysindy 2.1.0:
- **[CONFIRMED]** `SR3(regularizer="weighted_l1", reg_weight_lam=W)` transposes `W` inside `__init__`
  (`sr3.py` ≈ lines 192–194). As a result:
  - `sklearn.base.clone` raises RuntimeError ("Cannot clone object… constructor either…").
  - `SR3(**opt.get_params()).fit(...)` raises a shape ValueError.
  - So weighted SR3 cannot be used in GridSearchCV or pipelines that clone estimators.
- **[CONFIRMED]** `EnsembleOptimizer.fit` writes `self.n_subset`, mutating a hyperparameter. After
  `fit` on 100 samples, `get_params()['n_subset']` is 60. A refit on 50 samples without replacement
  only warns "cannot bag" and silently uses all samples for every model, so the ensemble degenerates.
- **[CONFIRMED]** EnsembleOptimizer has no `random_state` and uses global `np.random.choice`.
  It is reproducible only via a global seed.
- **[CONFIRMED by reading]** `TrappingSR3` calls `np.random.seed(1)` (`trapping_sr3.py:344`), which
  mutates global RNG state as a side effect. Its default `m0 = (rand-1)*2` lies in [-2, 0), an odd
  asymmetric range. **[HYPOTHESIS: unintended]**
- **[CONFIRMED by reading]** `SINDy.simulate(..., integrator_kws={"method":"LSODA","rtol":1e-12,"atol":1e-12})`
  uses a mutable dict default. The very tight default tolerances also make simulation slow.
- **[CONFIRMED by reading]** `_validate_prox_and_reg_inputs` checks the scalar case with
  `isinstance(w, (int, float))`. It rejects `np.float32` and numpy integer scalars.
  **[HYPOTHESIS: user-visible]**

### 5.5 Breaking API changes v1 → v2 (for a compatibility layer)

| v1.7.5 | v2.x | Commit |
|---|---|---|
| `SINDy(…, feature_names=, t_default=1, discrete_time=False)` | `SINDy(optimizer, feature_library, differentiation_method)`; `feature_names` moved to `fit()`; `t` required; discrete time is a separate `DiscreteSINDy` class (2.1.0) with `fit(x, t, x_next=, u=)` | `5096ba3` (#635), `6f3b882` (#628), `8031977` (#654) |
| `fit(x, t, x_dot, u, multiple_trajectories=False, unbias=True, quiet=False, ensemble=False, library_ensemble=False, replace=True, n_candidates_to_drop=1, n_subset=None, n_models=None, ensemble_aggregator=None)` | `fit(x, t, x_dot=None, u=None, feature_names=None)`. Multiple trajectories inferred from list input. Ensembling moved to `EnsembleOptimizer(opt, bagging=, library_ensemble=, …)`. `unbias` moved to optimizer constructors. `quiet` removed | `95e178a`, `684fde6`, `06f8a40` |
| `score(…, multiple_trajectories=)` | `score(x, t, x_dot=None, u=None, metric=r2_score)` | |
| `simulate(…, stop_condition=)` (continuous) | `stop_condition` only in `DiscreteSINDy.simulate` | |
| `SR3(threshold=0.1, thresholds=None, nu=1.0, thresholder="L0", …, fit_intercept=False)` | `SR3(reg_weight_lam=0.005, regularizer="L0", relax_coeff_nu=1.0, …, unbias=False)`. Default λ=0.005 = 0.1²/(2ν) keeps the same effective L0 threshold; `calculate_l0_weight(threshold, nu)` helper. `cad` regularizer removed | `3d791e2` (#544) |
| `fit_intercept` on all optimizers | removed (bias is a library term) | `d3e9736` |
| `SINDyOptimizer` wrapper | `WrappedOptimizer` (for sklearn regressors) | `06f8a40` |
| `IdentityLibrary` class | factory returning `PolynomialLibrary(degree=1, include_bias=False)` | `476b59f` (#533) |
| Polynomial `interaction_only` arg in some libraries | removed (`90464db`, #537) | |
| ConstrainedSR3 "target"-format constraints | deprecated (`f4a8f80`); TrappingSR3 builds constraints automatically (`7b2622b`) | |
| `model.model` (sklearn `Pipeline`) | removed in 2.1.0; SINDy calls the library and optimizer directly | `1edf312` (#668) |
| `pkg_resources` versioning; global `warnings.filterwarnings("ignore", UserWarning)` at import | `importlib.metadata`; suppression removed | `b3d0b1a` (#414) |
| Optional optimizers always imported (needed cvxpy) | silent try/except optional imports | `a3489cb` (2022) |
| *Master after 2.1.0* | `WeakSINDy` model class replaces `WeakPDELibrary` (#678); `ParallelImplicitSINDy` (SINDy-PI as a model class); `BINDy`/EvidenceGreedy Bayesian optimizer; `sample_weight` support (#673); Python ≥3.11 | `c4421fc`, `ac8572c`, `af23ad9`, `3518a9b`, `f10ff1f` |

Compatibility-layer implications:
- A v1-compatible shim would need to map the `fit()` ensemble kwargs to an `EnsembleOptimizer` wrapper,
  `t_default` to an explicit dt, `discrete_time=True` to `DiscreteSINDy`, and SR3 `threshold`/`nu` to
  `reg_weight_lam = threshold²/(2ν)`.
- The v1 ensemble semantics differ: `print` used the median while `predict`/`simulate` used the last
  model (documented in notebook 13). A shim should not reproduce that.
- Most published notebooks and external research examples use v1 arguments.

---

## 6. Summary of implications for the new package

1. **Reference baselines:** the upstream suite is a smoke and contract suite, not a correctness
   oracle. Differential testing against PySINDy must be complemented by analytic and golden tests.
   PySINDy outputs are not ground truth: R² arguments were swapped until 2020, weighted penalties were
   wrong in 2021–2024, the FD d=3 non-uniform factor was wrong until 2021, and SSR selection was
   degenerate until 2024.
2. **Highest-risk areas to re-derive from papers rather than port:**
   - TrappingSR3
   - weak-form integrals
   - PDE mixed derivatives and term ordering
   - prox and regularizers
   - ensemble aggregation
   - SSR/FROLS selection
3. **Design simplifications backed by history:**
   - plain arrays with documented shapes instead of `AxesArray`
   - no `Pipeline`
   - no sklearn private imports
   - unbias owned by the optimizer
   - a single term list driving columns, names and coefficient alignment
   - explicit `t` and no silent dt=1
   - an explicit RNG and `random_state`
   - no hyperparameter mutation in `__init__` or `fit`
4. **Environment:** reproducing upstream CI needs the extras and pytest<8 (§4.4). The commercial
   gurobipy dependency (MIOSR) and the jax/numpyro stack (SBR) should be isolated behind lazy imports
   that give clear errors.
5. **Benchmarks:** upstream ASV is trivial. The benchmark-paper methodology (dysts, 70 systems, noise
   levels, AIC-selected Pareto scans) is a useful *design template*, but its metric code has
   norm-definition problems (§2.5). Define our own frozen metrics.
