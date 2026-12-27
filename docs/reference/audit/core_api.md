# Upstream PySINDy audit: core model class, public API, data semantics, simulation

Scope: the `SINDy`/`DiscreteSINDy` model classes, the public API surface, data, trajectory and
axis semantics, predict/simulate/score, control inputs, discrete time, multiple trajectories,
`pysindy.utils`, the deeptime wrapper, sklearn integration, and changes on `main` after v2.1.0
(including the weak-SINDy promotion, #678).

- Reference snapshot: `/home/mars/sindy_upstream/pysindy-v2.1.0` (tag `v2.1.0`, commit
  `1edf31260fc000692776b1f4259877e8b85e56e5`, 2026-01-05).
- Post-release: `/home/mars/sindy_upstream/pysindy` branch `main` at `c4421fc` (2026-03-24),
  111 commits after `v2.1.0`. (The task brief says "master"; upstream's branch is `main`.)
- Probe environment: `sindy-ref` conda env, Python 3.11.13, numpy 2.4.6, scipy 1.17.1,
  scikit-learn 1.9.1, pysindy 2.1.0 (installed). Master probes import a `git archive` of `main`
  from `/tmp/claude-1038/s/872701439633/scratchpad/audit_core/master` via `sys.path`. Probe scripts
  `p1.py` to `p8.py`, `m1.py` and `m2.py` are in `/tmp/claude-1038/s/872701439633/scratchpad/audit_core/`.
- All file:line references are to v2.1.0 unless they are marked `main:`.
- PySINDy is not treated as mathematical ground truth here. "Bug" means that the code differs
  from its own documentation, from a mathematically sound expectation, or from sklearn conventions.

---

## 1. Architecture summary

### 1.1 Modules (v2.1.0, 11.4 kLOC in `pysindy/`)

| Module | LOC | Responsibility |
|---|---|---|
| `_core.py` | 1181 | `_BaseSINDy`, `SINDy`, `DiscreteSINDy`, plus input-adaptation helpers |
| `utils/_axes.py` | 895 | `AxesArray`, an ndarray subclass with named axes; `concat_sample_axis`, `SampleConcatter`, `comprehend_axes` |
| `utils/base.py` | 306 | validation, `drop_nan_samples`, proximal operators, misc. |
| `utils/odes.py` | 520 | about 25 benchmark RHS functions |
| `deeptime.py` | 199 | `SINDyEstimator` and `SINDyModel` (deeptime API shim) |
| `differentiation/*`, `feature_library/*`, `optimizers/*` | rest | pluggable components, used by the core through duck typing |

Public exports (`pysindy/__init__.py:1-76`): `SINDy`, `DiscreteSINDy` and `AxesArray`, which is
re-exported through `_core`. Also: 5 differentiation classes, 10 library classes, the optimizers
`BaseOptimizer`, `FROLS`, `WrappedOptimizer`, `SR3`, `SSR`, `STLSQ` and `EnsembleOptimizer`, and,
behind `try/except ImportError`, `ConstrainedSR3`, `MIOSR`, `SINDyPI`, `TrappingSR3`,
`StableLinearSR3` and `SBR`. The optional ones depend on cvxpy, gurobipy or numpyro, so the export
set depends on what is installed. `__all__` lists only 7 names (the two models and 5 subpackages),
so `from pysindy import *` does not export `STLSQ` and the rest, although they are importable as
attributes. `__version__` comes from `importlib.metadata`.

### 1.2 Class structure

- `_BaseSINDy(BaseEstimator, ABC)` (`_core.py:45`) holds the shared `predict` (79), `coefficients`
  (134), `equations` (147), `print` (184), `get_feature_names` (203) and `_fit_shape` (67). It
  declares the class attributes `feature_names` (annotation only) and `n_control_features_ = 0`
  (51), commented "Hacks to remove later".
- `SINDy(_BaseSINDy)` (217): `__init__(optimizer=None, feature_library=None,
  differentiation_method=None)` (317). The defaults are `STLSQ()`, `PolynomialLibrary()` and
  `FiniteDifference(axis=-2)`. They are instantiated in `__init__`, which breaks the sklearn
  convention that `__init__` stores its arguments unmodified. `clone` still works because
  `get_params` returns the instantiated objects.
- `DiscreteSINDy(_BaseSINDy)` (658): `__init__(optimizer=None, feature_library=None)` (783) has no
  differentiation method.
- There is no `differentiate()` method. v1.x `SINDy.differentiate` was removed in v2; users now
  call `model.differentiation_method(x, t)` directly.

### 1.3 Call flow

**`SINDy.fit(x, t, x_dot=None, u=None, feature_names=None)`** (`_core.py:333-411`)
1. `_check_multiple_trajectories(x, x_dot, u)` (1068) checks `isinstance(x, Sequence)`. A list or
   tuple means multiple trajectories; anything else is wrapped by `_adapt_to_multiple_trajectories`
   (1108). That function wraps `t` in a list unless `isinstance(t, np.ScalarType)`.
2. `_comprehend_and_validate_inputs` (1131) runs `AxesArray(arr, comprehend_axes(arr))`, then
   `feature_library.correct_shape` (`feature_library/base.py:54`, which turns 1-D input into
   `(n,1)`), then `validate_no_reshape(arr, t)` (`utils/base.py:65`). It also reshapes or broadcasts
   `u`.
3. If `x_dot is None`: `_process_trajectories` (502) calls
   `feature_library.calc_trajectory(diff_method, xi, ti)` (`feature_library/base.py:69`), which
   returns **(smoothed_x, x_dot)**. **`x` is replaced by `diff_method.smoothed_x_`**, so features
   are built from smoothed data.
4. Control: `validate_control_variables` (`utils/base.py:98`, which only checks `n_time`), then
   `np.concatenate((xi, ui), axis=ax_coord)`. Controls become extra input columns of the library.
5. `self.feature_names = feature_names` (403) is set in `fit`, not `__init__`, and has no
   underscore.
6. `x_dot = concat_sample_axis(x_dot)`, then `feature_library.fit_transform(x)`, then
   `SampleConcatter().fit_transform` (which flattens spatial and time axes and all trajectories into
   one `(n_samples, n_feat)` matrix, `_axes.py:843`).
7. `optimizer.fit(Theta, x_dot)` (`optimizers/base.py:183`): `drop_nan_samples`, `check_X_y`,
   `_preprocess_data`, initial `lstsq`, `_reduce`, `ind_ = |coef| > 1e-14`, optional unbias
   (per-target `LinearRegression` on the support), and finally un-normalization.
8. `_fit_shape()` (67) sets `n_features_in_` and `n_output_features_` from the library, plus the
   default names `x0..`, `u0..`.

**`predict(x, u=None)`** (79-132): the same adapt/validate step (with `t=1` as a dummy), then
concatenate `u`, `feature_library.transform`, `SampleConcatter` per trajectory, and
`optimizer.predict` (sklearn `LinearRegression.predict`, i.e. `Theta @ coef_.T + 0`). Each result
goes through `feature_library.reshape_samples_to_spatial_grid` (`feature_library/base.py:37`). The
return value is an `AxesArray` for a single trajectory and a list for a list input.

**`simulate(x0, t, u=None, integrator="solve_ivp", interpolator=None, integrator_kws={method:LSODA,
rtol:1e-12, atol:1e-12}, interpolator_kws={})`** (541-648): it builds `rhs(t, x) =
self.predict(x[np.newaxis,:])[0]`, so **every RHS evaluation runs the full validation, AxesArray
and library-transform pipeline**. Then
`solve_ivp(rhs, (t[0], t[-1]), x0, t_eval=t, **kws).y.T` or `odeint(rhs, x0, t, tfirst=True)`.

**`score(x, t, x_dot=None, u=None, metric=r2_score, **metric_kws)`** (442-500): `predict` on the
**raw** `x`, then differentiation if `x_dot` is None, then `concat_sample_axis`,
`drop_nan_samples` and `metric(x_dot, x_dot_pred)`.

**`DiscreteSINDy.fit(x, t, x_next=None, u=None, feature_names=None)`** (795-877): `t` is
validated but otherwise unused. If `x_next` is None it uses `x_next = x[1:]`, `x = x[:-1]` and
`u = u[:-1]` per trajectory. `simulate(x0, t:int, u=None, stop_condition=None)` (987-1054) is a
Python loop that calls `predict` on each step.

---

## 2. Capability inventory

| Capability | Public entry point | file:line | Defaults | Notes and limitations |
|---|---|---|---|---|
| Continuous-time SINDy model | `SINDy(optimizer, feature_library, differentiation_method)` | `_core.py:217,317` | `STLSQ()`, `PolynomialLibrary()` (degree 2, bias, interactions), `FiniteDifference(axis=-2)` (order 2, `drop_endpoints=False`) | Defaults are instantiated in `__init__`. `feature_names`, `t_default`, `discrete_time` from v1 were removed. |
| Fit from data | `SINDy.fit(x, t, x_dot=None, u=None, feature_names=None)` | 333 | `t` is **required** (no default) | `t` is a positive Python/NumPy-float64 scalar dt, a 1-D ndarray, or a list of 1-D ndarrays. Returns `self`. |
| Precomputed derivatives | `fit(..., x_dot=...)` | 392 | – | No differentiation and no smoothing when `x_dot` is given. `x_dot` must pass `check_array` (no NaN, see §5). |
| Control inputs (SINDYc) | `fit(..., u=...)` | 395-401 | – | `u` columns are concatenated to `x` **before** the library, so the library spans `[x, u]` jointly (e.g. `x0*u0` terms). `u` may be 1-D (reshaped to `(n,1)`), a scalar or 1-D per trajectory (broadcast to all times, `_core.py:1146-1167`). |
| Feature names | `fit(..., feature_names=[...])` | 403, 67-77 | `x0..x{n-1}`, `u0..` | Length is not validated: a too-short list gives `IndexError` at print time (§5). |
| Multiple trajectories | list or tuple of arrays for `x`, plus `x_dot`, `u`, `t` | 1068-1128 | – | Detected with `isinstance(x, Sequence)`. Ragged lengths are allowed only when `t` is a scalar or a per-trajectory list. One shared `t` array is reused for every trajectory (`_zip_like_sequence`, 1057). |
| Irregular time | `fit(x, t=t_array)` | `utils/base.py:65-96` | – | `t` must be strictly increasing and have length `x.shape[-2]`. Whether it is handled correctly depends on the differentiation method: `FiniteDifference` uses nonuniform stencils, **`SpectralDerivative` silently uses `t[1]-t[0]`** (§5). |
| Spatiotemporal (PDE) data | `x` with shape `(*spatial, n_time, n_coord)` | `_axes.py:820` | – | `comprehend_axes` labels every leading axis as spatial. Used with PDE and weak libraries. |
| Derivative prediction | `predict(x, u=None)` | 79 | – | Returns an `AxesArray` (an ndarray subclass) or a list. `u` is required if the model was fit with controls (`TypeError`); if it was not, `u` is ignored with a warning. |
| Coefficient matrix | `coefficients()` | 134 | – | `optimizer.coef_`, shape `(n_targets, n_library_features)`. The docstring states the shape transposed. |
| Equations as strings | `equations(precision=3)` | 147 | 3 | A term is hidden if `round(c, precision) == 0`, but the model still contains it (and `complexity` counts it). |
| Pretty print | `SINDy.print(lhs=None, precision=3, **print_kws)` | 413 | – | `lhs` overrides the left-hand names. For `SINDyPI` the lhs is the feature name with no prime. `print_kws` go to the builtin `print` (e.g. `file=`). |
| Library feature names | `get_feature_names()` | 203 | – | Delegates to `feature_library.get_feature_names(self.feature_names)`. |
| Model complexity | `SINDy.complexity` (property) | 650 | – | `count_nonzero(coef_) + count_nonzero(intercept_)` (`optimizers/base.py:83`). **Missing on `DiscreteSINDy`** (it is defined on `SINDy`, not on the base class). |
| R² or custom score | `SINDy.score(x, t, x_dot=None, u=None, metric=r2_score, **metric_kws)` | 442 | `r2_score`, multioutput `uniform_average` | Scores the **derivative** fit, not trajectories. Prediction uses raw `x`; the target uses differentiated (possibly smoothed) `x`. Rows that are all-NaN (endpoints) are dropped. |
| ODE simulation | `SINDy.simulate(x0, t, u=None, integrator="solve_ivp", interpolator=None, integrator_kws=..., interpolator_kws={})` | 541 | `solve_ivp` with LSODA, `rtol=atol=1e-12` | `t` must be an array (a scalar raises `ValueError`). A Python list works. `integrator="odeint"` drops the default kws, so odeint runs at its own default tolerance (about 1.5e-8). **The `solve_ivp` status is never checked** (§5). Mutable default dicts. |
| Control in simulation | `simulate(..., u=callable or array)` | 601-637 | `interp1d(t, u, axis=0, kind="cubic", fill_value="extrapolate")` | A callable `u(t)` can return 1-D or 2-D output. For array `u` the **last time point is dropped** (with a warning). A custom `interpolator(t, u, **interpolator_kws)` must return a callable. |
| Discrete-time model | `DiscreteSINDy(optimizer, feature_library)` | 658, 783 | `STLSQ()`, `PolynomialLibrary()` | `x_{k+1} = Θ(x_k, u_k) Ξ`. |
| Discrete fit | `DiscreteSINDy.fit(x, t, x_next=None, u=None, feature_names=None)` | 795 | – | `t` is validated (`t=None` is rejected) but never used. With `x_next=None` the shift-by-one is done per trajectory. |
| Discrete score | `DiscreteSINDy.score(x, t, u=None, x_next=None, metric=r2_score, **kws)` | 932 | – | **The positional order differs from `SINDy.score`**: `u` comes third here, `x_dot` comes third there. |
| Discrete simulation | `DiscreteSINDy.simulate(x0, t:int, u=None, stop_condition=None)` | 987 | – | `t` must be a Python `int` (`np.int64` is rejected). `u` must be an ndarray indexable as `u[i-1, np.newaxis]`; a list fails, against the docstring (§5). `stop_condition(x_i) -> bool` stops early and returns `x[:i+1]`. Output row 0 is `x0`. |
| Discrete print | `DiscreteSINDy.print(precision=3, **kws)`, `equations` | 916, 879 | – | Format `(x0)[k+1] = ... x0[k]`. No `lhs` argument. |
| sklearn params | `get_params`, `set_params`, `clone` | (BaseEstimator) | – | Nested `optimizer__threshold` and similar work on `SINDy`. `BaseOptimizer.set_params` returns `None` (§5). |
| sklearn model selection | `GridSearchCV(SINDy(), grid).fit(x, t_array)` | – | – | Works when `t` is passed as the sklearn `y` (a time array, split along with `x`). `fit(x, t=dt)` makes every score `NaN`, silently (§5). |
| Pipeline | `Pipeline([("s", SINDy())]).fit(x, t)` | – | – | Works only as the final step with `t` in the `y` position. SINDy is not a transformer. |
| Pickle | `pickle.dumps(model)` | – | – | A fitted `SINDy` round-trips (predict and simulate match). A bare `AxesArray` loses its axes on unpickle (§5). There is no dedicated save/load or serialization format. |
| deeptime API | `pysindy.deeptime.SINDyEstimator().fit(x, **kw).fetch_model()`, `has_model` | `deeptime.py:8-91` | – | The resulting `SINDyModel` (92-199) wraps a `Pipeline(features, SampleConcatter, optimizer)` and has a `copy()`. **`SINDyModel.print()` fails** because `feature_names` is never set (§5). |
| Axis-labelled arrays | `AxesArray(arr, {"ax_time":0, ...})`, `.axes`, `.ax_<name>`, `.n_<name>`, string indexing `arr[..., "name"]` | `_axes.py:208` | – | Overrides `np.concatenate`, `reshape`, `transpose`, `einsum`, `tensordot`, `linalg.solve`, `ravel` and `ix_` (433-663). Ufunc reductions remove axes. Other functions return a plain ndarray. |
| Axis inference | `utils.comprehend_axes(x)` | `_axes.py:820` | – | Last axis is coord, second-to-last is time, the rest are spatial. On 1-D input it gives `{"ax_coord":0, "ax_time":-1}` and an `AxesWarning`. |
| Sample flattening | `utils.concat_sample_axis(list)`, `utils.SampleConcatter` | `_axes.py:829-858` | – | Flattens spatial, time and sample axes and concatenates trajectories. |
| Sparse-matrix axes | `utils.wrap_axes(axes, obj)` | `_axes.py:861` | – | Sets the `ax_*` attributes on scipy sparse objects. |
| NaN filtering | `utils.drop_nan_samples(x, y)` | `utils/base.py:128` | – | Drops a sample only if **all** of its entries are NaN in x or in y (the docstring says "either has a nan value") (§5). |
| Input validation | `utils.validate_no_reshape(x, t)`, `utils.validate_input(x, t)` (legacy, unused) | `utils/base.py:65,27` | – | Uses `check_array(allow_nd=True)` (rejects NaN and inf). `t` scalar: `int` or `float` only. `t` array: anything with `.shape`. |
| Control validation | `utils.validate_control_variables(x, u)` | `utils/base.py:98` | – | Checks only the number of time points and the trajectory count. Its annotation says `-> None` but it returns a list. |
| Proximal operators | `utils.get_prox(name)`, `get_regularization(name)` | `utils/base.py:175,255` | – | `l0`, `l1`, `l2` and their `weighted_` variants (the same functions). `l0` threshold is `sqrt(2λ)`, `l2` prox is `x/(1+2λ)`. Used by SR3. |
| Capped simplex projection | `utils.capped_simplex_projection(a, frac)` | `utils/base.py:283` | – | Bisection. Used by SR3 trimming. |
| Constraint reorder | `utils.reorder_constraints(arr, n_features, output_order)` | `utils/base.py:140` | `"feature"` | Always emits a deprecation-style `UserWarning`. |
| Legacy helpers | `utils.flatten_2d_tall`, `utils.supports_multiple_targets` | `utils/base.py:23,299` | – | Dead code (no internal callers). `supports_multiple_targets` relies on `_more_tags`, which sklearn no longer has (HYPOTHESIS: returns False for every non-`MultiOutputMixin` estimator). |
| Benchmark ODE zoo | `utils.linear_damped_SHO, cubic_damped_SHO, linear_3D, van_der_pol(p=[0.5]), duffing(p=[0.2,0.05,1]), lotka(p=[1,10]), cubic_oscillator, rossler(p=[0.2,0.2,5.7]), hopf(mu=-0.05,omega=1,A=1), lorenz(sigma=10,beta=2.66667,rho=28), lorenz_u, lorenz_control(u_fun,...), meanfield(mu=0.01), oscillator(...), mhd(nu,mu,sigma), burgers_galerkin(sigma,nu,U)->(L,Q), enzyme, bacterial, yeast, pendulum_on_cart, kinematic_commonroad(u_fun), double_pendulum` | `utils/odes.py:5-520` | – | `solve_ivp` signature `(t, x)`. Maps: `logistic_map(x, mu)`, `logistic_map_control(x, mu, u)`, `logistic_map_multicontrol`. Defects are listed in §5. |
| Ensembling (formerly `fit` flags) | `EnsembleOptimizer(opt, bagging=False, library_ensemble=False, n_models=20, n_subset=None, n_candidates_to_drop=1, replace=True, ensemble_aggregator=None)` | `optimizers/base.py:277-440` | median aggregation | v1 `fit(ensemble=, library_ensemble=, n_models=, ...)` flags moved here. Requires `bagging` or `library_ensemble`. Uses global `np.random` (no `random_state`). Fitted state accumulates across fits (§5). |
| Wrapping sklearn regressors | `WrappedOptimizer(sklearn_regressor, normalize_columns=False, unbias=True)` | `optimizers/wrapped_optimizer.py:9` | – | Wraps the regressor in `MultiOutputRegressor`. Its `complexity` is a separate property. |
| Fitted attributes | `n_features_in_`, `n_output_features_`, `n_control_features_`, `feature_names`, `optimizer.coef_`, `optimizer.ind_`, `optimizer.history_`, `optimizer.Theta_` | `_core.py:67-77`, `optimizers/base.py:217-263` | – | `Theta_` stores the full feature matrix after preprocessing, so the model's memory footprint grows with the data. |

---

## 3. Data semantics (v2.1.0)

### 3.1 Shapes and axes
- The canonical single-trajectory array is `(n_time, n_coord)`. PDE data is
  `(*n_spatial, n_time, n_coord)`. Time is **always axis -2** and the coordinate is **always
  axis -1** (`_axes.py:820-826`, `utils/_axis_conventions.py`).
- 1-D `x` becomes `(n_time, 1)`, i.e. a single coordinate (`feature_library/base.py:56-58`). The
  intermediate `comprehend_axes` call produces an invalid map (`ax_time=-1`) and an `AxesWarning`.
  This shows up on every `DiscreteSINDy` and 1-D predict call (probe p2, P13h).
- For 3-D-or-more data with the plain base library, `correct_shape` warns that "time axis comes
  first ... other axes continue the time axis" (`feature_library/base.py:59-66`). That contradicts
  `comprehend_axes`, which treats the leading axes as spatial and uses axis -2 as time. The warning
  only fires when `type(self) is BaseFeatureLibrary`, i.e. never for real libraries. In practice 3-D
  input to `PolynomialLibrary` works and behaves like a batch of spatial points sharing `t`
  (probe P12d).
- A `t` column vector `(n,1)` gives `KeyError: 2` from deep inside (probe P7f). Only 1-D `t` is
  accepted.
- Nested Python lists are not accepted for a single trajectory. A list of lists is treated as
  multiple trajectories, and then fails with `AttributeError: 'list' object has no attribute
  'shape'` (P11b). A tuple of arrays is accepted as multiple trajectories (P11).

### 3.2 Time handling (`utils/base.py:80-95`)
| `t` value | Result |
|---|---|
| Python `int`/`float` > 0, or `np.float64` (a subclass of `float`) | dt. Differentiation receives the scalar. |
| `np.float32(dt)`, `np.int64(1)` | **`TypeError: object of type 'numpy.float32' has no len()`** (P6, P7d) |
| `None` | `ValueError` ("t must be a scalar or array-like"), also for `DiscreteSINDy`, which never uses `t` |
| Python list | `ValueError` ("t must be a scalar or array-like"), although the docstring says array-like (P7) |
| 1-D ndarray | Strictly increasing and length `x.shape[-2]` are required. Decreasing time is rejected (P7e). |
| list of 1-D arrays, with `x` a list | One `t` per trajectory, so ragged lengths are allowed (P34c) |
| one 1-D array, with `x` a list | Reused for all trajectories. Ragged lengths fail with "Length of t should match" (P34b). |
| list of arrays, with `x` an array | `ValueError` (P10) |

- **Irregular `t`**: `validate_no_reshape` checks monotonicity only. `FiniteDifference` with
  `is_uniform=False` (the default) solves a Vandermonde system per point (`np.linalg.solve` on
  stacked matrices) whenever `t` is an array, even a uniform one. That path is about 8x slower than
  scalar dt (§6). `SpectralDerivative` replaces `t` by `t[1]-t[0]`
  (`differentiation/spectral_derivative.py:49-50`) **without a warning**. On irregular `t` that
  gives a max error of 2.89 for d/dt sin (FD error: 3.7e-4) (probe p5).
- `simulate`: `t` is the array of output times. `solve_ivp` integrates over `(t[0], t[-1])` with
  `t_eval=t`. Nonuniform `t` is fine. A scalar `t` is rejected.

### 3.3 Multiple trajectories
- Detection is by type (`collections.abc.Sequence`), not by an explicit flag (the v1
  `multiple_trajectories=` flag was removed). Mixing (a list `x` with an ndarray `x_dot`/`u`, or the
  reverse) raises `TypeError`. Mismatched counts raise `ValueError` (`_core.py:1084-1103`). `t` is
  **not** included in the mixing check.
- Each trajectory is differentiated separately, so stencils do not cross trajectory boundaries.
  Endpoint NaNs (when `drop_endpoints=True`, or for methods that produce NaN) are dropped later by
  `drop_nan_samples`. All samples from all trajectories are then concatenated into one regression.
  There is no per-trajectory weighting in v2.1.0; `sample_weight` was added on main (§7).
- `predict` returns a list when given a list, and an `AxesArray` otherwise. `simulate` takes one
  `x0` only (no batched initial conditions).

### 3.4 Control
- Fit and predict: `u` must have the same `n_time` as `x` per trajectory. 1-D `u` becomes one
  column. Per-trajectory scalars or 1-D parameter vectors are broadcast over time (this is how
  `ParameterizedLibrary` gets its parameters, P4i). Errors use the generic message "Could not
  reshape control input to match the input data." (P4g).
- Controls enter the **library input** (`[x | u]`), so feature names include `u0` and the targets
  are only the `n_state` columns. `n_control_features_` records the split.
- Simulate: if `u` is callable, it is called as `u(t)` at each RHS evaluation. The first call
  `u_fun(t[0])` decides whether the output is reshaped to `(1,-1)`. If `u` is an array, a cubic
  `interp1d` with `fill_value="extrapolate"` is built over `t` and **the last output time is
  dropped** (`_core.py:620`). Output then has `len(t)-1` rows (P4: 2499 of 2500). Interpolation does
  not need that drop, because the interpolant covers `[t0, t_end]`. Cubic interpolation of a
  discontinuous (e.g. piecewise-constant) control introduces overshoot. There is no zero-order-hold
  option.
- Discrete simulate: `u[i-1]` is used at step `i`, i.e. `x_{k+1} = f(x_k, u_k)`, and `u` needs at
  least `t-1` rows.

### 3.5 Discrete time
- `x_next` defaults to `x[1:]`, with `x[:-1]` and `u[:-1]` as inputs. Passing `x_next` lets
  arbitrary pairs be used. The `t` argument is required by the signature and validated, but has no
  effect; on main it was removed (§7).
- `score` with `x_next=None` predicts on all of `x` and then trims the last row. It is consistent
  with `fit`.

### 3.6 NaN and inf
- User-supplied `x`, `x_dot` and `u` go through `check_array`, so any NaN or inf raises
  `ValueError: Input contains NaN`. Internally produced NaNs (from differentiation) are filtered
  with "all-NaN" semantics, so a *partially* NaN row reaches `check_X_y` and raises (P1, P1b, P1c).

---

## 4. Complexity and simplification opportunities

1. **`AxesArray` is a large hidden runtime cost and a fragile one** (895 LOC, the biggest file
   after `_core`). Each `__getitem__` rebuilds axis maps through `_AxisMapping`, `remove_axis`
   (`copy.deepcopy`) and `insert_axis`. Profiling 1000 single-sample `predict` calls (probe p7)
   attributes 2.80 s of 3.57 s to `PolynomialLibrary.transform`. Of that, 1.98 s is
   `AxesArray.__getitem__` (20k calls), 0.83 s is `remove_axis` and 0.54 s is `deepcopy`. Axis
   semantics are fixed (`(*spatial, time, coord)`), so a plain ndarray plus documented conventions
   would remove almost all of this. It would also remove the pickle defect (§5.9) and the stray
   `AxesWarning`.
2. **Input normalization is duplicated five times** (`fit`, `score` and `predict` in each model).
   Every time it is `_check_multiple_trajectories`, then `_adapt_to_multiple_trajectories`, then
   `_comprehend_and_validate_inputs`. Each step is permissive in a different way (types, scalar
   detection with `np.ScalarType` vs `isinstance(t,(int,float))`). A single
   `normalize_trajectories(x, t, x_dot, u) -> list[Trajectory]` would be simpler and testable.
3. **`_comprehend_and_validate_inputs` control-reshape logic** (`_core.py:1145-1180`) is a
   try/except cascade (reshape, then broadcast, then a generic error). An explicit rule would be
   clearer: "u is (n_time, n_u), or (n_u,) constant per trajectory".
4. **The predict/simulate coupling**: `simulate` reuses `predict`, so the integrator's RHS pays for
   validation, trajectory detection and library construction on every call (§6). A compiled
   `rhs(t, x)` closure (e.g. `coef @ theta(x)`, or a generated polynomial evaluator) is the obvious
   simplification. Probe p3 shows a hand-written RHS gives **bit-identical** trajectories, so it
   costs no accuracy.
5. **Leaky polymorphism through the library**: `calc_trajectory`, `correct_shape`,
   `reshape_samples_to_spatial_grid` and `get_spatial_grid` live on the feature library so that
   weak and PDE libraries can hijack differentiation. Differentiation, data layout and the weak
   form are all wired into the library. Main (#678) undoes part of this by moving weak SINDy into a
   model class (§7).
6. **Special cases for one optimizer in the model** (`SINDy.print` checks `isinstance(optimizer,
   SINDyPI)` at `_core.py:428-437`, with an import-time `sindy_pi_flag`). The core knows about one
   optimizer's semantics.
7. **Optional exports wrapped in try/except** (`__init__.py:42-65`, `_core.py:24-29`) make the
   public API depend on what is installed.
8. **Dead or legacy public utilities**: `validate_input`, `flatten_2d_tall`,
   `supports_multiple_targets` and the stale commented imports in `utils/__init__.py:42-46`.
   `reorder_constraints` is deprecated but still exported.
9. **Stale documentation**: the `SINDy` docstring example calls `solve_ivp(lorenz, [-8,8,27], t)`
   with an odeint-style lambda, and calls `model.fit(x, u_eval, t=...)`, which raises
   `TypeError: got multiple values for argument 't'` (P17). The "Attributes: model:
   MultiOutputRegressor" entries (`_core.py:242`, `678`, `deeptime.py:41,153`) are obsolete.
   `examples/4_scikit_learn_compatibility.ipynb` still uses `SINDy(t_default=dt)` and
   `discrete_time`, which were removed in v2.
10. **`ParameterizedLibrary` and control use the same channel** (`u`). Parameters and time-varying
    inputs are indistinguishable at the API level.
11. **Mutable default arguments**: `simulate(integrator_kws={...}, interpolator_kws={})`, and on
    main `WeakSINDy(test_fn=UniformEvenBump(4))`.

---

## 5. Potential bugs and numerical issues

CONFIRMED means the finding was reproduced with a probe, or is a direct consequence of code that
was read and then reproduced; the probe output is quoted. HYPOTHESIS means the finding comes from
reasoning only.

### 5.1 CONFIRMED: `simulate` silently returns a truncated trajectory when `solve_ivp` fails
`_core.py:642` returns `solve_ivp(...).y.T` without checking `.success` or `.status`.
```python
# p4.py: model with x0' = x0^2 (blow-up at t=1), others 0
mb.optimizer.coef_[:] = 0; mb.optimizer.coef_[0,4] = 1.0
s = mb.simulate(np.array([1.,0,0]), np.linspace(0,2,101),
                integrator_kws={"method":"RK45","rtol":1e-3,"atol":1e-6})
# -> P3d RK45 returned shape (50, 3) (requested 101) last t-row x0= 50.15
```
There was no exception and no warning. With LSODA the same model instead raised
`ValueError: Input X contains infinity` from `check_array` inside `predict`. With `rtol=1e-12`
the run did not finish within 120 s (the job was killed): there is no step-count or timeout guard.

### 5.2 CONFIRMED: `simulate(integrator="odeint")` returns zero rows on failure, and silently loosens tolerance
```python
s = mb.simulate(np.array([1.,0,0]), np.linspace(0,10,101), integrator="odeint")
# -> shape (101,3), all finite, s[-1] = [0.0, 0.0, 0.0]; only an ODEintWarning "Excess work done"
```
In addition, `_core.py:644-645` replaces the default `integrator_kws` with `{}` when
`method == "LSODA"`, so odeint runs at about 1.5e-8 tolerance instead of 1e-12. On Lorenz over
10 s, odeint and solve_ivp differ by max 5.8e-3 (p3, P25).

### 5.3 CONFIRMED: `FiniteDifference` mutates its own `axis` hyperparameter on first call, and refitting silently gives a wrong model
`differentiation/finite_difference.py:250-252` contains `if self.axis < 0: self.axis =
len(x.shape) + self.axis`.
```python
m = ps.SINDy(feature_library=ps.PolynomialLibrary(degree=1))  # axis=-2
m.fit(x2, t=dt)            # x2: (400,2)   -> axis becomes 0; coefs [[0,0,1],[0,-1,0]] (correct)
m.fit(x3, t=dt)            # x3: (5,400,2) same data broadcast over a spatial axis
# -> coefs [[0,0,0],[0,0,0]]  (differentiated along the spatial axis)
ps.SINDy(...).fit(x3, t=dt)  # fresh instance -> correct coefs
```
This also changes `get_params()` after fit, which breaks sklearn's "fit does not modify
hyperparameters" contract. On main the axis is still mutated (`0` after fit), and the same 3-D
refit now raises `IndexError` instead of returning a wrong answer (m2).

### 5.4 CONFIRMED: `EnsembleOptimizer` accumulates state across fits
`coef_list` is created in `__init__` (`optimizers/base.py:385`) and appended to in `_reduce`.
`n_subset` is overwritten on first fit (393-395).
```python
opt = ps.EnsembleOptimizer(ps.STLSQ(), bagging=True, n_models=5); m = ps.SINDy(optimizer=opt)
m.fit(x, t=dt)        # len(coef_list)=5,  n_subset=2500
m.fit(x[:1000], t=dt) # len(coef_list)=10, n_subset=2500  (on 1000 samples)
```
The second model is the median over 10 models, five of which come from the previous dataset.
Bagging then draws 2500 samples from 1000. The only randomness control is the global
`np.random.seed`.

### 5.5 CONFIRMED: `BaseOptimizer.set_params` returns `None` and skips validation
`optimizers/base.py:168-170` reads `super().set_params(**kwargs); self.__post_init_guard`. The
method is not called, and nothing is returned.
```python
ps.STLSQ().set_params(threshold=0.2)        # -> None
ps.STLSQ().set_params(max_iter=-1)          # no error (constructor raises ValueError)
GridSearchCV(ps.STLSQ(), {"threshold":[...]}).fit(Theta, xdot)
# -> AttributeError: 'NoneType' object has no attribute '__sklearn_tags__'
```
Tuning a SINDy model through nested `optimizer__*` params still works, because the parent ignores
the return value (P2e).

### 5.6 CONFIRMED: `GridSearchCV(SINDy).fit(x, t=dt)` silently yields NaN scores
sklearn calls `score(X_test, y_test)` with `y=None`, so `t=None`, which raises inside the scorer.
GridSearchCV catches it, warns "Scoring failed", sets the scores to NaN, and reports an arbitrary
`best_params_` (P2f). The supported route is `fit(x, t_array)` with `t` in the `y` position. That
works with `TimeSeriesSplit` (P2e), but it requires an array `t` and a single trajectory.

### 5.7 CONFIRMED: partial-NaN handling contradicts the docstring
`drop_nan_samples` (`utils/base.py:128-137`) keeps a row unless *every* entry is NaN, but its
docstring says "where either has a nan value".
```python
drop_nan_samples([[1,nan],[nan,nan],[3,4]], ones) -> [[1,nan],[3,4]]
SINDy().fit(x, t=dt, x_dot=xd_with_one_nan)  -> ValueError: Input contains NaN.
```
In practice, differentiation methods produce whole-row NaNs, so the default pipeline works. Any
user `x_dot` or `x` with missing values is rejected outright; there is no masking.

### 5.8 CONFIRMED: brittle `t` type checks
`np.float32(dt)` and `np.int64(1)` raise `TypeError: ... has no len()`. A Python-list `t` raises
`ValueError`. `t` of shape `(n,1)` raises `KeyError: 2`. `DiscreteSINDy.simulate(t=np.int64(10))`
raises `ValueError: t must be an integer`. See §3.2 for the probes. The cause is
`isinstance(t, (int, float))` at `utils/base.py:84`, and `isinstance(t, int)` at `_core.py:1023`.

### 5.9 CONFIRMED: `AxesArray` does not survive pickling
```python
pickle.loads(pickle.dumps(AxesArray(np.ones((3,2)), {"ax_time":0,"ax_coord":1}))).axes
# -> AttributeError: ... object has no attribute 'axes'
```
`__reduce__` and `__setstate__` are not implemented, so `_ax_map` is lost. `copy.deepcopy` works.
A fitted `SINDy` pickles correctly (P15) because no `AxesArray` is stored on it, so the defect
affects users who pickle intermediate data, or multiprocessing that ships `AxesArray` arguments.
It is still broken on main (m2).

### 5.10 CONFIRMED: deeptime `SINDyModel.print()` fails
`AttributeError: 'SINDyModel' object has no attribute 'feature_names'` (P30). `SINDyModel.__init__`
does not set `feature_names` or pass it through. `predict` works.

### 5.11 CONFIRMED: `feature_names` length is not validated
`fit(x, t=dt, feature_names=["a","b"])` on 3-D state succeeds. `print()` and `equations()` later
raise `IndexError: list index out of range` (P31).

### 5.12 CONFIRMED: `DiscreteSINDy.simulate` rejects a list `u`, contrary to its docstring
The docstring says "A list (with len(u)==t)". Passing one gives
`TypeError: list indices must be integers or slices, not tuple` from `u[i-1, np.newaxis]` (P13d).

### 5.13 CONFIRMED: control-array simulation drops the final time point
The output has `len(t)-1` rows (P4). The behavior is deliberate and comes with a warning, but it
is unnecessary and surprising, and comparing trajectories against `t` needs special-casing.

### 5.14 CONFIRMED: `SpectralDerivative` silently assumes uniform spacing
On irregular `t` the max error is 2.89, against 3.7e-4 for FD (p5). There is no warning or error.
(The differentiation audit should cover this in more detail.)

### 5.15 CONFIRMED (inconsistency, small effect in the test): `score` predicts on raw `x` but its target uses smoothed `x`
`_core.py:491` runs `predict(x)` before `_process_trajectories` at line 494, while `fit` builds
features from `smoothed_x_`. With `SmoothedFiniteDifference` on noisy sinusoids,
`model.score = 0.5906`, against 0.5943 when predicting on smoothed `x` (p8). A more important
methodological point: `score` grades the model against *numerically differentiated noisy data*,
so it measures differentiation noise as much as model error.

### 5.16 HYPOTHESIS: `ind_ = |coef| > 1e-14` is an absolute, scale-dependent support threshold
`optimizers/base.py:248`. It decides which terms are unbiased (refit), so on badly scaled
features tiny coefficients can stay in the support, or legitimate ones can drop out. This is not
probed.

### 5.17 HYPOTHESIS: cubic `interp1d` with linear-in-time extrapolation of `u`
Using `fill_value="extrapolate"` with cubic splines can produce large values when an adaptive
integrator probes slightly beyond `t[-1]`, or when `u` has discontinuities (ringing). The
interpolant also needs at least 4 samples. This is not probed.

### 5.18 Issues in `utils/odes.py` (CONFIRMED by inspection)
- `lorenz` and `lorenz_control` use `beta=2.66667` instead of 8/3, a relative error of 1.25e-6.
  Any "recover 8/3" test therefore has an error floor of about 3e-6 built in.
- `mhd` (`odes.py:120`): the 4th equation reads `-2 * mu * x[4]`. By the pattern of the other
  dissipative terms (`-2nu x0, -5nu x1, -9nu x2`), it should almost certainly be `x[3]`. This
  matters only when `mu != 0` (default 0). HYPOTHESIS on intent; the text itself is confirmed.
- `kinematic_commonroad`: `f_steer` and `f_acc` are stubs that `return 0`, so the "CommonRoad"
  model has a constant steering angle and velocity. It is a placeholder, not the real benchmark.
- `lorenz_u` returns shape `(1,2)` for scalar `t`, and `lorenz_control` indexes `u[0,0]`, so it is
  tied to that one control function's shape.
- The mutable default parameter lists (`p=[...]`) are harmless because they are never mutated.

### 5.19 Other sklearn-convention deviations (CONFIRMED by inspection)
`fit` sets the non-underscore attribute `feature_names`. `__init__` replaces `None` defaults with
instances. `FiniteDifference.axis` is mutated (5.3). `ensemble` state persists (5.4). On main,
`WeakSINDy.fit` replaces `self.feature_library` (§7.4). None of the estimators pass
`sklearn.utils.estimator_checks` by design, because `fit(x, t)` is not `fit(X, y)`.

---

## 6. Performance bottlenecks (measured; p3 and p7, on one CPU core of this machine)

| Measurement | Result |
|---|---|
| `SINDy.predict` on one sample (Lorenz, 10 features) | **1359 µs/call**, against 2.8 µs for a hand-written NumPy RHS (**~490x**) |
| `simulate` Lorenz, 10 s, 5000 outputs, LSODA 1e-12 (6227 RHS evals) | **8.88 s**, against 0.103 s for direct `solve_ivp` (**~86x**). Trajectories are bit-identical (max diff 0.0). |
| Where the `predict` time goes (cProfile, 1000 calls, 3.57 s) | `PolynomialLibrary.transform` 2.80 s, of which `AxesArray.__getitem__` 1.98 s (20 calls per predict), `_AxisMapping.remove_axis` 0.83 s, `deepcopy` 0.54 s, `check_array` 0.37 s |
| `fit` with N=5000 / N=50000 samples (Lorenz, default pipeline) | 19 ms / 109 ms. Library construction: 1.6 / 9.2 ms. FD: 0.5 / 1.9 ms. The remainder goes to optimizer, validation and copies. |
| Many short trajectories: 50 trajectories x 50 samples, against 1 trajectory x 2500 | **155 ms vs 8.9 ms (~17x)** for the same sample count. The overhead is per trajectory (validation, AxesArray, FD per trajectory). |
| `FiniteDifference`, n=20000: scalar dt vs a uniform `t` array | 1.2 ms vs 9.2 ms (~8x), because array `t` always takes the nonuniform Vandermonde-solve path unless `is_uniform=True` |
| main: the same FD call with scalar dt | **8.1 ms**. Main converts scalar dt into an array (§7.3), so every user now pays the nonuniform cost (a ~7x regression). |

Other structural costs (by inspection):
- `optimizer.Theta_` keeps a copy of the full feature matrix.
- `_preprocess_data(copy=True)` and `np.copy(x)` before normalization duplicate the data.
- `PolynomialLibrary.transform` builds columns in a Python loop over the combinations
  (`polynomial_library.py:255-256`).
- `DiscreteSINDy.simulate` calls `predict` per step (the same roughly 1.4 ms overhead per step).
- Nothing batches over initial conditions or parameter sets.

---

## 7. Post-v2.1.0 changes on `main` (111 commits, `v2.1.0..c4421fc`)

`git diff --stat` reports 53 files, +6670/−4686. Three feature streams:
- **BINDy / EvidenceGreedy**: about 60 commits ending at `b7558be`, PR #674.
- **Sample weights**: `3518a9b`, #673.
- **Weak-form refactor**: about 40 commits, PR #678 (`c4421fc`), which also added
  `ParallelImplicitSINDy`.

Minimum Python was bumped to 3.11 (`f10ff1f`), and the code now uses 3.11-only syntax
(`arr[*idx]`). Examples were reorganized (the PDE and weak notebooks were removed in favor of
`examples/howto_PDE`). There is a new ASV benchmark (`asv_bench/benchmarks/{defaults,special}.py`).

### 7.1 New public API
- `pysindy.WeakSINDy(optimizer, feature_library, differentiation_method, n_subdomains=100,
  test_fn=UniformEvenBump(4), spatial_diff_method=FiniteDifference, diff_kwargs=None)`
  (`main:_weak.py:307`) subclasses `SINDy`. Its signature is
  `fit(x, st_grids, x_dot=None, *, H_xt=None, u=None, feature_names=None)`. `st_grids` has the same
  shape as `x`, and its last axis holds the coordinates (spatial first, time last). `H_xt` gives
  the subdomain half-widths (default: 1/20 of the domain). With `x_dot` it supports static problems
  (a length-1 time axis). Libraries are flattened by the distributive law and integrated by parts
  symbolically (`_flatten_libraries`, `_plan_weak_form`, `SemiTerm`), which replaces the dense
  `WeakPDELibrary` integration. `simulate` is allowed only for ODEs (`grid_ndim_ == 1`).
  `WeakPDELibrary` remains but is documented as deprecated.
- `pysindy.ParallelImplicitSINDy(optimizer, feature_library, differentiation_method)`
  (`main:_sindypi.py:38`) is model-level SINDy-PI. It fits one deep-copied optimizer per library
  column of `Θ([x | ẋ])` and provides `print()`, but no `predict`, `simulate` or `score`. The
  `SINDyPI` *optimizer* now emits a `DeprecationWarning`.
- `pysindy.BINDy(sigma_x, optimizer=EvidenceGreedy(...), feature_library, differentiation_method)`
  (`main:_core.py:1152`) is Bayesian evidence-greedy SINDy. It propagates `sigma_x` through linear
  FD (`utils/bindy.py: TemporalNoisePropagation`) into `optimizer._sigma2`. Its `fit` does not
  accept `sample_weight`.
- `optimizers.EvidenceGreedy` (644 LOC) is new.
- `fit(..., sample_weight=...)` is accepted by `SINDy.fit`, `SINDy.score`, `DiscreteSINDy.fit` and
  `.score`, and by `ParallelImplicitSINDy.fit`. Weights are per sample (spatial-time shape),
  concatenated, NaN-filtered alongside the data, and passed to `optimizer.fit(sample_weight=)` and
  to the metric.
- `feature_library.base.EmptyLibrary` is new.

### 7.2 Breaking changes compared with v2.1.0
| Change | Evidence |
|---|---|
| `feature_names` attribute renamed to `feature_names_` | `hasattr(m, "feature_names")` is `False` (m1, M6c) |
| `DiscreteSINDy.fit(x, x_next=None, u=None, feature_names=None, sample_weight=None)` and `.score(x, u, x_next, ...)`: **`t` removed** | `fit(x, t=1)` raises `TypeError: unexpected keyword argument 't'`. Positional `fit(x, 1)` now binds `x_next=1` and gives `AttributeError` (M5, M5c). |
| `predict` output reshaped to the input shape (`np.reshape(pred, input_shape)`). `reshape_samples_to_spatial_grid` is no longer used. | `main:_core.py` predict |
| `BaseFeatureLibrary.correct_shape` removed; replaced by module-level `standardize_shape` and `_validate_inputs` | diff |
| `SampleConcatter` removed from `pysindy.utils`; the deeptime pipeline lost its `shaping` step | diff |
| `BaseOptimizer.fit` no longer calls `drop_nan_samples`; NaN filtering moved into `SINDy.fit`. Calling an optimizer directly on NaN-containing data now behaves differently. | diff `optimizers/base.py` |
| `PDELibrary.__init__` drops `function_library`, `temporal_grid`, `include_bias`, `include_interaction`, `implicit_terms`, `is_uniform` and `periodic`; default `derivative_order` changes 0 → 1. A PDE library now yields **derivative terms only** and must be tensored (`pde_lib * poly_lib`) to get `u*u_x`-type terms. | diff `pde_library.py` |
| `WeakPDELibrary` drops the deprecated `num_pts_per_domain`, `is_uniform` and `periodic` | diff |
| `BaseDifferentiation.__call__(x, t)` now converts scalar dt to `np.arange(0, dt*nt, dt)` and wraps `t` as `(n,1)` `AxesArray` before `_differentiate`; subclasses receive an `AxesArray` `t` | `main:differentiation/base.py:59-74` |
| `_check_multiple_trajectories(x, st_grid, x_dot, u, sample_weight)` gained a `st_grid` slot | `main:_core.py:1391` |

### 7.3 Regressions and bugs on main (CONFIRMED with m1 and m2)
1. **Multiple trajectories with a scalar dt are broken**:
   `SINDy().fit([x1, x2], t=0.002)` raises `TypeError: 'float' object is not iterable`. A single
   shared `t` array gives `ValueError: t must be positive` (M2, M2c). Only a list of per-trajectory
   arrays works. Root cause: the multi-trajectory path never wraps a scalar `t`, then iterates
   `for ti in t`. In addition, `SINDy.fit` calls `_check_multiple_trajectories(x, x_dot, u,
   sample_weight)` (`main:_core.py:391`), which shifts every argument into the wrong slot (`x_dot`
   goes into `st_grid`, `u` into `x_dot`, `sample_weight` into `u`). The main test fixture
   `data_multiple_trajectories` always passes a list of `t`, so the suite does not catch either
   problem.
2. **Scalar dt is turned into a time array with floating-point `np.arange`**
   (`main:_core.py:1490`, `main:differentiation/base.py:69`). `np.arange(0, dt*n, dt)` returns
   `n+1` points for many `n`. For dt=0.1 this happens for 210 of the n in [2, 3000), starting with
   n = 3, 6, 12, 24, 29. For dt=0.002 it happens for 191 of the n in [2, 20000], starting with
   n = 1001, 1003. The result is
   `ValueError: cannot reshape array of size 4 into shape (3,1)` (M1b, M1c), so whether `fit`
   succeeds now depends on the trajectory length. The same construction also forces the slow
   nonuniform FD path (§6, about 7x).
3. **`WeakSINDy` ignores control inputs and mislabels features**: `u` is validated
   (`main:_weak.py:492`) but never concatenated into the features. With
   `fit(x(3 states), st, u=u(1))` the result is `n_control_features_=1` and `n_features_in_=3`,
   while the names `['1','x0','x1','u0','x0^2']` label state `x2` as `u0` (M8b).
4. **`WeakSINDy.set_params` breaks nested params**: `set_params(optimizer__threshold=0.5)` only runs
   `setattr(self, "optimizer__threshold", 0.5)`, and the optimizer threshold stays 0.1 (M8c).
   `GridSearchCV` over optimizer params would therefore silently test one configuration.
5. **`WeakSINDy.fit` mutates `self.feature_library`**: a `PolynomialLibrary` becomes the
   flattened `ConcatLibrary` (M8d). A second `fit`, `clone` or `get_params` sees a different
   estimator. `test_fn=UniformEvenBump(4)` is a shared mutable default.
6. **`ParallelImplicitSINDy` with `u` on a single trajectory fails** with
   `ValueError: u must be a Sequence` (M9). `u` is dropped from `_adapt_to_multiple_trajectories`,
   but then passed raw to `validate_control_variables`. Also, `n_state` would include the control
   columns, and there is no `predict`.
7. **Still present on main**: the `FiniteDifference.axis` mutation (it now raises `IndexError` on a
   3-D refit), `AxesArray` pickling, `simulate`'s unchecked `solve_ivp` status, the dropped final
   point for control arrays, and the odeint tolerance reset.

### 7.4 Assessment of #678 (weak-SINDy promotion)
- **Good**: it treats the weak form as a distinct *model*, where the regression target is
  `∫ φ' x` and the features are `∫ φ Θ(x)` via integration by parts, rather than a library that
  hijacks differentiation. That matches the mathematics. It reuses an analytic test-function
  family (`UniformEvenBump(p)`, Messenger–Bortz with p=q) that has closed-form integrals
  (`phi_int`, `xphi_int`). It handles arbitrary concat/tensor library trees through distributive
  flattening. The design is close to what a new package should do.
- **Costs**: `_weak.py` is 1295 LOC on top of `AxesArray`. Control is unsupported but accepted
  silently (7.3.3), `GeneralizedLibrary` is rejected, and there are sklearn-contract violations
  (7.3.4, 7.3.5). The ODE weak fit on Lorenz with 50 subdomains does recover the exact
  coefficients (M8: `-10 x0 + 10 x1`, `28 x0 - x1 - x0x2`, `-2.667 x2 + x0x1`).

---

## 8. Implications for the new package (brief)

- Make the data contract explicit and type-stable: `x: (n_time, n_state)` or `(*space, n_time,
  n_state)`; `t: float | 1-D array`; per-trajectory lists. Accept every NumPy scalar and
  array-like. Never build a time grid with float `arange`; use `dt * np.arange(n)`.
- Keep hyperparameter objects immutable during `fit`. Hold fitted state only in `*_`
  attributes, and reset all fitted state at the start of every `fit`.
- Have `simulate` use a compiled RHS. Check the integrator status and raise or flag on failure
  (never return truncated or zero-filled arrays silently). Keep tolerances consistent across
  integrators. Do not drop output points.
- Treat `score` on differentiated data as one metric among several, and add trajectory-level
  metrics.
- Use plain ndarrays with fixed axis conventions instead of `AxesArray`. If labels are needed,
  keep them in a lightweight dataclass, outside the hot loop.
