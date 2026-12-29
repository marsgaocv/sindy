# sindy API v2: proposed design

**Superseded (2026-12-29):** the consolidated v2 design is `docs/reviews/M8b_API_V2_FINAL.md`. This
document is kept unchanged below as the record of the first proposal and for its executed "today"
examples.

**Status:** proposal for discussion. Nothing described as "v2" exists yet; the package still has
the v1 API. This document is self-contained. It is derived from the M8b review
(docs/reviews/M8b_API_NAMING_REVIEW.md), but you do not need to read that review or the source
code. Baseline: branch `rsi/continuous` at commit 943038d37. Date: 2026-12-28.

**How to read it:**
- **Section 1** gives the conventions every name follows: shapes, notation and vocabulary.
- **Section 2** walks through 17 everyday tasks, showing today's code beside the proposed code.
- **Section 3** specifies the 24 proposed top-level names and maps all 50 current names onto them.
- **Section 4** sets out the 9 open design questions.

Every "today" example runs on the current package; a script executes all of them
(docs/reviews/M8b/before_examples.py). The "proposed" examples cannot run until the design is
implemented.

---

## 1. Conventions

### 1.1 What a SINDy user works with

SINDy identifies a dynamical system ẋ = f(x, u) from data. It writes f as a sparse combination of
candidate functions:

```
Ẋ = Θ(X, U) Ξ
```

- **X** (T × D): measured states, one row per time sample, one column per state variable.
- **U** (T × m): optional inputs (controls, forcing).
- **Θ** (T × P): the *library*, P candidate functions (*terms*) evaluated on the data.
- **Ξ** (P × D): the *coefficients*. Column j holds the right-hand side of equation j; most entries
  are zero.

The package names follow this notation: `x`, `u`, `t`, `x_dot`, library, terms, coefficients.

### 1.2 Array shapes

| Data | Shape |
|---|---|
| one trajectory | `(T, D)` |
| several trajectories on a common grid | `(B, T, D)` or a list of `(T, D)` arrays |
| trajectories of different lengths or sampling | list of `(T_i, D)` arrays, with one `t` per trajectory |
| PDE field on a 1-D grid | `(T, X)` for one channel, `(T, X, D)` for D channels |
| PDE field on a 2-D grid | `(T, X, Y)` or `(T, X, Y, D)` |
| time `t` | array of sample times, or one number (the uniform step) |

### 1.3 Rules followed by every name

1. Use the literature name when one exists: STLSQ, SR3, Lasso, ensemble/bagging, weak form,
   test function, time delay, zero-order hold, one-standard-error rule.
2. Otherwise use the word a scientist uses for the task: fit, simulate, forecast, derivative,
   library, term, threshold, trajectory, input.
3. Each word has exactly one meaning in the package, and each concept has exactly one word.
4. Things you read that can take options are methods (`equations()`, `coefficients()`,
   `summary()`). Labels and counts are properties (`term_names`, `complexity`).
5. The smallest public surface that keeps every capability. Advanced and experimental tools live
   in a named submodule.
6. No project-internal vocabulary in anything a user reads.

### 1.4 Vocabulary

| Concept | Word used | Words that disappear |
|---|---|---|
| state variables | `x`, `state_names` | `feature_names`, `y`, `context` |
| inputs | `u`, `control_names` | — |
| time | `t` (array or step); `dt=` only as an alias | second-positional `dt` |
| library column | **term** (`term_names`, `keep_terms`, `n_terms_to_drop`) | feature, candidate, column |
| Ξ | `coefficients()` | `coef`, `coef_list` |
| nonzero pattern of Ξ | `support()` | — |
| integrate a model from an initial state | **simulate** | rollout, `model.forecast` |
| predict beyond the end of observed data | **forecast** | context forecast |
| how many time steps | `steps` | `horizon` |
| which derivative (1st, 2nd, ...) | `derivative_order` | `d` |
| finite-difference accuracy | `order` | — |
| polynomial degree | `degree` | Savitzky–Golay `order` |
| number of past samples used | `lags` | `LinearAR(order=)` |
| same terms in every trajectory | `mode="shared_terms"` | `"shared_support"` |
| space between training and validation data | gap | purge |
| final held-out data | test set | sealed tail |
| weak-form rows | test functions (`n_test_functions`), `window_size` | `n_windows`, `window` |
| a simulated or forecast trajectory | `Trajectory` | Forecast, BatchForecast, ContextForecast, BatchContextForecast |

### 1.5 The three verbs

| Verb | Question it answers | Starts from |
|---|---|---|
| `fit` | "What equations generated this data?" | data |
| `simulate` | "Where does the model go from this initial state?" | an initial state x0 (and times t) |
| `forecast` | "Given these observations, what comes next?" | observed data |

**Output conventions:**
- `simulate` output is aligned with the times you pass: row 0 is x0, as in `scipy.integrate.solve_ivp`.
- `forecast` output holds only the future samples, after the last observation.

---

## 2. The 17 use cases

All examples assume:

```python
import numpy as np
import sindy
```

Data names: `X` is a trajectory `(T, D)`; `t` its sample times; `dt` the uniform step; `x0` an
initial state never seen in training.

### U1. Fit, read and simulate a model

*I measured a trajectory. I want the governing equations, the coefficient matrix, and a prediction
from a new initial condition that I can compare with an experiment.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
model = sindy.fit(X, dt=dt,
                  feature_names=["x", "y", "z"])
model.print()
Xi = model.coefficients        # property
pred = model.forecast(x0, steps=250)
pred.states    # 250 rows; x0 is NOT row 0
pred.status.ok
```

</td><td>

```python
model = sindy.fit(X, t,
                  state_names=["x", "y", "z"])
model.equations()
Xi = model.coefficients()      # method
sim = model.simulate(x0, t_new)
sim.x          # sim.x[0] == x0, sim.t == t_new
sim.ok
```

</td></tr></table>

**What changes:**
- `t` (times or a step) is the second argument, as in PySINDy and `solve_ivp`. Today
  `sindy.fit(X, t)` with a time array raises an error.
- `simulate` is the scientist's verb, and its output starts at x0.
- Coefficients are read with a method call, like `equations()`.

### U2. Choose the library, the sparse regression and the differentiation

*I want polynomial terms up to degree 2, STLSQ with a threshold of 0.05, and fourth-order finite
differences.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
model = sindy.SINDy(
    library=sindy.Polynomial(degree=2),
    optimizer=sindy.STLSQ(threshold=0.05),
    differentiation=sindy.FiniteDifference(order=4),
).fit(X, dt=dt)
```

</td><td>

```python
model = sindy.fit(
    X, t,
    library=sindy.Polynomial(2),
    optimizer=sindy.STLSQ(threshold=0.05),
    differentiation=sindy.FiniteDifference(order=4),
)
```

</td></tr></table>

**What changes:** nothing in the building blocks. The one-call form is the one documented first;
the constructor form still works.

### U3. Irregular sampling, noisy data, derivatives on their own

*My samples are not equally spaced. Another data set is noisy and I want to smooth before
differentiating. Sometimes I only want the derivative estimate itself.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
m = sindy.fit(X_irr, t=t_irr)

m = sindy.fit(Xn, dt=dt,
    differentiation=sindy.SmoothedFiniteDifference(
        window_length=11, polyorder=3))

xd = sindy.FiniteDifference(order=2, d=1)(X, dt)
# order = polynomial DEGREE here:
xd = sindy.SavitzkyGolay(left=0.01, right=0.01,
                         order=3)(X, dt)
```

</td><td>

```python
m = sindy.fit(X_irr, t_irr)

m = sindy.fit(Xn, t,
    differentiation=sindy.SmoothedFiniteDifference(
        window_length=11, polyorder=3))

xd = sindy.FiniteDifference(order=2,
        derivative_order=1)(X, t)
xd = sindy.SavitzkyGolay(window=0.02,
        degree=3)(X, t)
```

</td></tr></table>

**What changes:**
- Uniform and irregular sampling use the same call.
- `order` now means only the accuracy order. The derivative is `derivative_order`, and the
  Savitzky–Golay polynomial is `degree`.
- A differentiator takes `t` like everything else; today its argument is called `dt` even when it
  holds an array of times.

### U4. Several experiments

*I ran the same system several times. Depending on the question I want:*
- *one model for all runs;*
- *a separate model per run;*
- *the same terms in every run with run-specific coefficients (for example, a parameter that
  changes between runs);*
- *every run weighted equally regardless of length.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
m = sindy.fit([X1, X2], dt=dt)

m = sindy.fit([X1, X2], dt=dt,
              mode="independent")
m.coefficients[1]
m.equations(trajectory=1)
m.forecast(x0, steps=10, trajectory=1)

m = sindy.fit([X1, X2], dt=dt,
              mode="shared_support")
m = sindy.fit([X1, X2], dt=dt,
              weights="trajectories")
```

</td><td>

```python
m = sindy.fit([X1, X2], t)

m = sindy.fit([X1, X2], t,
              mode="independent")
m[1].coefficients()
m[1].equations()
m[1].simulate(x0, t_new)

m = sindy.fit([X1, X2], t,
              mode="shared_terms")
m = sindy.fit([X1, X2], t,
              balance_trajectories=True)
```

</td></tr></table>

**What changes:**
- `model[i]` is an ordinary model for run i, so no method needs a `trajectory=` argument.
- `"shared_terms"` says in plain words what `"shared_support"` (regression jargon) meant.
- The equal-weighting option is a yes/no flag instead of a second weighting string next to
  `sample_weight`.

### U5. A system driven by an input

*My oscillator is forced by u(t). I want a model with the input as a term, then a simulation under
a new input that is held constant between samples (zero-order hold).*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
m = sindy.SINDy().fit(x, t=t, u=u,
        feature_names=["x", "v"],
        control_names=["u"])
f = m.forecast(x0, t=t_f, u=u_f,
               control="zoh")
# u_f has len(t_f) rows,
# f.states has len(t_f) - 1 rows
```

</td><td>

```python
m = sindy.fit(x, t, u=u,
        state_names=["x", "v"],
        control_names=["u"])
sim = m.simulate(x0, t_f, u=u_f,
                 u_interp="zoh")
# u_f and sim.x both have len(t_f) rows
```

</td></tr></table>

**What changes:**
- Inputs and outputs are aligned with the same time array.
- `u_interp` says how the input is interpolated. `control=` read as if it were the input itself.

### U6. A discrete-time map

*My data is a map x_{k+1} = f(x_k), for example a population from year to year. There is no
continuous time.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
m = sindy.DiscreteSINDy().fit(Xd)
f = m.forecast(Xd[0], 20)
# f.t == 1, 2, ..., 20 (start dropped)
```

</td><td>

```python
m = sindy.DiscreteSINDy().fit(Xd)
sim = m.simulate(Xd[0], 20)
# sim.t == 0, 1, ..., 20; sim.x[0] == Xd[0]
```

</td></tr></table>

**What changes:** the same verb and output convention as continuous models.

### U7. A partially observed system (time-delay model)

*I can only measure one variable of a higher-dimensional system. I want a model that predicts the
next value from the last few measured values (time-delay coordinates).*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
hist = sindy.HistoryModel(lags=2).fit(
    y, dt=dt, feature_names=["x"])
pred = hist.forecast(y[-2:], steps=50)
# exactly 2 rows must be passed
hist.equations()
# ['(x)[k+1] = ... x[k] + ... x[k-1]']
```

</td><td>

```python
m = sindy.DiscreteSINDy(lags=2).fit(
    y, t, state_names=["x"])
sim = m.simulate(y, steps=50)
# any history with >= 2 rows; last 2 used
m.equations()
# ['x[k+1] = 1.990 x[k] - 1.000 x[k-1]']
```

</td></tr></table>

**What changes:**
- "History model" says nothing about the mathematics. The model *is* discrete-time SINDy on
  delayed values, and today's code is built exactly that way. With `lags=1` it is plain
  `DiscreteSINDy`.
- One class instead of two.
- You can pass your whole series instead of slicing exactly the last L rows.

### U8. Forecast from observations

*I have observations up to now. Fit a model to them and tell me the next 64 steps.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
pred = sindy.forecast(X_obs, horizon=64,
                      dt=dt)
pred.states          # ContextForecast
pred.model
pred.latency.total
```

</td><td>

```python
pred = sindy.forecast(X_obs, t, steps=64)
pred.x               # Trajectory
pred.model
pred.timing["total"]
```

</td></tr></table>

**What changes:**
- "Context" (machine-learning vocabulary) disappears.
- `horizon` becomes `steps`, the word used by `simulate`.
- The result is the same `Trajectory` type as every other prediction.

### U9. Let validation choose the settings

*I don't know which threshold, polynomial degree or differentiation to use. Choose them on held-out
data, either for recovering the right equations or for forecasting well.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
m = sindy.fit(X, dt=dt, tune=True,
              objective="discovery",
              n_bootstrap=0, budget=40)
rep = m.selection
rep.chosen               # an index
rep.summary_lines()      # list of str
rep.selection["n_eligible"]
```

</td><td>

```python
m = sindy.fit(X, t, tune="discovery",
              n_bootstrap=0, max_fits=40)

rep = m.selection
rep.chosen_index
print(rep.summary())     # str
rep.decision["n_eligible"]
```

</td></tr></table>

**What changes:**
- One argument says both "tune" and "what for": `tune=True`, `"discovery"` or `"forecasting"`.
- `max_fits` says what it limits; `budget` suggested total cost.
- Report fields have distinct names. Today the report has a field `selection`, so you write
  `model.selection.selection`.

### U10. A PDE

*My data is a field u(t, x) on a periodic grid. I want the PDE, for example u_t = −u_x.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
lib = sindy.PDELibrary(
    sindy.Polynomial(2, include_bias=False),
    derivative_order=2)
m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05)
    ).fit(u[..., None], dt=0.01, grid=g)
m.print()        # (u)' = -1.002 u_x
ux = sindy.pde.derivative_along(
    u[..., None], g, "x", d=1, order=4)
uc = sindy.to_canonical(u_xt, "xt")
# NOTE: sindy.fit(u, dt, grid=g) without
# library= silently fits a meaningless
# pointwise model: (u)' = 0.000
```

</td><td>

```python
m = sindy.fit(u, t, grid=g,
    optimizer=sindy.STLSQ(threshold=0.05))
# grid= implies the default PDELibrary()
m.equations()    # ['u_t = -1.002 u_x']
ux = sindy.pde.derivative(u, g, "x",
                          order=4)
m = sindy.fit(u_xt, t, grid=g, layout="xt")
```

</td></tr></table>

**What changes:**
- Passing a grid means "this is a PDE": the default library becomes a PDE library. Today the
  default silently produces a wrong model.
- Equations use PDE notation, `u_t`.
- A single-channel field needs no trailing axis.
- Array layout is a fit argument instead of a separate conversion function.
- One `derivative` function replaces `derivative_along` and `partial`.

### U11. A PDE in weak form (noisy fields)

*My field is noisy. I want the weak (integral) formulation, which avoids differentiating the
noise.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
lib = sindy.WeakPDELibrary(
    sindy.Polynomial(2, include_bias=False),
    derivative_order=2, n_windows=40)
m = sindy.SINDy(lib, sindy.STLSQ(threshold=0.05)
    ).fit(u[..., None], dt=0.01, grid=g)
```

</td><td>

```python
lib = sindy.WeakPDELibrary(
    sindy.Polynomial(2, include_bias=False),
    derivative_order=2, n_test_functions=40)
m = sindy.fit(u, t, grid=g, library=lib,
    optimizer=sindy.STLSQ(threshold=0.05))
```

</td></tr></table>

**What changes:** the weak-SINDy literature counts *test functions*. "Window" has four other
meanings in today's package.

### U12. Uncertainty from an ensemble (E-SINDy)

*How confident is each term? Fit many models on resampled data and with randomly dropped terms,
and report how often each term is selected.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
ens = sindy.Ensemble(
    sindy.STLSQ(threshold=0.1),
    library_ensemble=True,
    n_candidates_to_drop=2,
    n_models=10, seed=0)
m = sindy.fit(X, dt=dt, optimizer=ens)
m.ensemble["inclusion"]     # dict
m.ensemble["coef_list"]
```

</td><td>

```python
ens = sindy.Ensemble(
    sindy.STLSQ(threshold=0.1),
    library_bagging=True,
    n_terms_to_drop=2,
    n_models=10, seed=0)
m = sindy.fit(X, t, optimizer=ens)
m.ensemble.inclusion_probability
m.ensemble.member_coefficients
```

</td></tr></table>

**What changes:**
- "Library bagging" and "inclusion probability" are the names in the E-SINDy paper (Fasel et al.
  2022).
- "Candidate" was a fourth word for a term.
- The docs already use attribute access, which fails today because the result is a dict.

### U13. Physical constraints, protected terms, SR3

*I know one coefficient from physics (constraint). I never want the linear terms removed. I want
SR3 tuned to behave like a hard threshold of 0.1. I want some terms penalized less.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
opt = sindy.ConstrainedSR3(lam=0.01,
        constraint_lhs=C, constraint_rhs=d)
m.status.solver.constraint_residual

# lists the terms that ARE thresholded:
opt = sindy.STLSQ(threshold=0.1,
        sparse_ind=tuple(range(4, P)))

opt = sindy.SR3(
    lam=sindy.SR3.l0_weight(0.1, nu=1.0),
    nu=1.0)

opt = sindy.SR3(lam=0.1,
        regularizer="weighted_l1", weights=w)
```

</td><td>

```python
opt = sindy.ConstrainedSR3(lam=0.01,
        constraint_lhs=C, constraint_rhs=d)
m.status.solver.constraint_residual

# lists the terms to keep:
opt = sindy.STLSQ(threshold=0.1,
        keep_terms=(0, 1, 2, 3))

opt = sindy.SR3.from_threshold(0.1, nu=1.0)


opt = sindy.SR3(lam=0.1, regularizer="l1",
        penalty_weights=w)
```

</td></tr></table>

**What changes:**
- `keep_terms` names what the scientist means; `sparse_ind` had the opposite meaning.
- `from_threshold` says what it does. `l0_weight` returned λ, not a weight.
- Giving weights is enough to turn weighting on, instead of two switches that must agree.
- `penalty_weights` cannot be mistaken for `sample_weight`.

### U14. Save and reload a model

*I want to store the fitted model and load it later or on another machine.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
sindy.save(model, "lorenz.json")
model = sindy.load("lorenz.json")
```

</td><td>

```python
sindy.save(model, "lorenz.json")
model = sindy.load("lorenz.json")
```

</td></tr></table>

**What changes:**
- **Nothing visible.** Files written today stay readable.
- **Models with user-written library functions:** these functions cannot be stored. Pass the same
  library again: `sindy.load(path, library=lib)`.

### U15. Evaluate on test data

*How well does the model fit derivatives on new data? How far does a simulation from the first
test sample stay from the measured test trajectory?*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
model.score(X_test, dt=dt)
model.rollout_error(X_test, dt=dt)["nrmse"]
```

</td><td>

```python
model.score(X_test, t_test)
model.simulation_error(X_test, t_test).nrmse
```

</td></tr></table>

**What changes:**
- "Rollout" is machine-learning vocabulary.
- The result is a small record (`.rmse`, `.nrmse`, `.ok`, `.t_last_valid`) instead of a dict.
- `score` stays the R² of derivatives, as in scikit-learn and PySINDy.

### U16. Use the building blocks directly

*I want Θ for my own regression, a coefficient fit on arrays, or a custom library made of
polynomial terms plus trigonometric terms in only some variables plus my own function.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
Theta = sindy.Polynomial(2).transform(X)
r = sindy.STLSQ(threshold=0.1).fit(Theta, X_dot)
r.coef

lib = sindy.Polynomial(2) + \
      sindy.Subset(sindy.Fourier(1), (0, 1))
lib = sindy.FunctionLibrary(f,
        column_names=("x y",))
```

</td><td>

```python
Theta = sindy.Polynomial(2).transform(X)
r = sindy.STLSQ(threshold=0.1).fit(Theta, X_dot)
r.coefficients

lib = sindy.Polynomial(2) + \
      sindy.Fourier(1).on([0, 1])
lib = sindy.Custom.from_function(f,
        term_names=["x y"])
```

</td></tr></table>

**What changes:**
- Three library constructors (`Polynomial`, `Fourier`, `Custom`) plus three operations:
  - `+` puts terms side by side;
  - `*` takes all products;
  - `.on([...])` restricts a library to chosen variables.
- `Tensor`, `Subset`, `FunctionLibrary` and `parameterized` leave the top level.

### U17. Coming from PySINDy

*I have PySINDy scripts and want to run them with minimal changes.*

<table><tr><th>Today</th><th>Proposed</th></tr><tr><td>

```python
import sindy.compat.pysindy as ps
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(2),
    optimizer=ps.STLSQ(threshold=0.1))
model.fit(X, t=dt)
model.print()
model.coefficients()   # D x P, PySINDy layout
```

</td><td>

```python
import sindy.compat.pysindy as ps
model = ps.SINDy(
    feature_library=ps.PolynomialLibrary(2),
    optimizer=ps.STLSQ(threshold=0.1))
model.fit(X, t=dt)
model.print()
model.coefficients()   # unchanged
```

</td></tr></table>

**What changes:**
- **Nothing.** The compatibility layer keeps PySINDy 2.1 names and conventions by design.
- **Coefficient orientation:** see open question O-2, which compares the native orientation with
  PySINDy's D × P layout.

---

## 3. The 24 proposed top-level names

| Group | Names |
|---|---|
| Workflow (5) | `fit`, `simulate`, `forecast`, `save`, `load` |
| Models (2) | `SINDy`, `DiscreteSINDy` |
| Libraries (5) | `Polynomial`, `Fourier`, `Custom`, `PDELibrary`, `WeakPDELibrary` |
| Sparse regression (5) | `STLSQ`, `SR3`, `ConstrainedSR3`, `Lasso`, `Ensemble` |
| Derivatives (3) | `FiniteDifference`, `SmoothedFiniteDifference`, `SavitzkyGolay` |
| Space (1) | `Grid` |
| Errors and warnings (2) | `NotFittedError`, `ConvergenceWarning` |
| Submodule (1) | `select` (validation-based tuning, §3.9) |

The submodule `sindy.pde` (spatial derivatives, array layout) is documented and importable, but
is not in the top-level `__all__`.

`sindy.__version__` remains as package metadata.

All numerical defaults below are today's defaults. The redesign changes names, not numbers, except
for the PDE default library (U10).

### 3.1 Workflow

#### `fit`
```python
sindy.fit(x, t=None, *, dt=None, x_dot=None, u=None,
          library=None, optimizer=None, differentiation=None,
          state_names=None, control_names=None, time_unit=None,
          mode="shared", balance_trajectories=False, sample_weight=None,
          grid=None, layout=None,
          tune=False, validation=None, **tune_options) -> SINDy
```
- **Does:** identifies a continuous-time model ẋ = Θ(x, u) Ξ from data.
- **Defaults:**
  - library `Polynomial(2)`, or `PDELibrary()` when `grid` is given;
  - optimizer `STLSQ(threshold=0.1)`;
  - differentiation `FiniteDifference(order=2)`.
- **`t`:** an array of sample times, a number (the uniform step), or one of either per trajectory.
- **`mode`:** `"shared"` (one Ξ), `"independent"` (one Ξ per trajectory) or `"shared_terms"`
  (same nonzero pattern, own values).
- **`tune`:** `False`, `True` (same as `"discovery"`), `"discovery"` or `"forecasting"`. Tuning
  options such as `max_fits=`, `degrees=` and `horizons=` are accepted only when `tune` is set.
- **Returns:** a fitted `SINDy`.
- **Why the name:** the universal verb.

#### `simulate`
```python
sindy.simulate(rhs, x0, t, method="LSODA", rtol=1e-12, atol=1e-12,
               max_abs=1e10, max_steps=1_000_000, **solver_options) -> Trajectory
```
- **Does:** integrates any right-hand side `rhs(t, x)` from `x0` over the times `t`. It reports
  failure (divergence past `max_abs`, solver failure) instead of raising.
- **`method`:** any `scipy.integrate.solve_ivp` method, or `"rk4"`.
- **Returns:** a `Trajectory` (§3.8) with row 0 = `x0`.
- **Relation to the model method:** `model.simulate(x0, t)` gives the same trajectory as
  `sindy.simulate(model.rhs(), x0, t)`.
- **Why the name:** it is what scientists call integrating a model, and it is PySINDy's name for
  the model method.

#### `forecast`
```python
sindy.forecast(x, t=None, *, steps, dt=None, model="continuous", lags=None,
               u=None, u_future=None, tune=False,
               library=None, optimizer=None, differentiation=None, **fit_options) -> Trajectory
```
- **Does:** fits a model to the observed data `x` only, then predicts `steps` samples past its
  last observation. A batch of observation windows `(B, T, D)` gives B independent fits and
  forecasts.
- **`model`:**
  - `"continuous"` fits a `SINDy`;
  - `"discrete"` fits a `DiscreteSINDy`;
  - `"delay"` fits a `DiscreteSINDy(lags=lags)`. With `lags=None` and `tune=` set, the number of
    lags is chosen by validation.
- **Returns:** a `Trajectory` of future samples only, with `.model` (or `.models` for a batch),
  `.selection` (when tuned) and `.timing` (seconds for fit, tuning and prediction).
- **Why the name:** "forecast" means predicting beyond the observed data. Everywhere else the
  package uses `simulate`, so this word now has a single meaning.

#### `save` and `load`
```python
sindy.save(model, path) -> pathlib.Path
sindy.load(path, library=None, differentiation=None) -> SINDy | DiscreteSINDy
```
- **Does:** writes and reads a versioned JSON file holding terms, coefficients and settings.
  Older files stay readable.
- **Models with your own library functions:** Python functions cannot be stored, so pass
  `library=` again when loading.
- **Why the names:** they are plain English.

### 3.2 Models

#### `SINDy`
```python
sindy.SINDy(library=None, optimizer=None, differentiation=None)
```

| Member | Kind | Returns / meaning |
|---|---|---|
| `.fit(x, t=None, *, ...)` | method | `self`; same arguments as `sindy.fit` without `tune` |
| `.equations(precision=3)` | method | list of str, one right-hand side per state, e.g. `'-10.000 x + 10.000 y'` |
| `.print(precision=3)` | method | prints `x' = ...` lines (`u_t = ...` for a PDE) |
| `.coefficients()` | method | Ξ, array `(P, D)`: rows follow `term_names`, columns follow `state_names` |
| `.support()` | method | boolean `(P, D)`, `True` where a term is active |
| `.summary()`, `str(model)` | method | multi-line report: equations, settings, diagnostics, tuning result |
| `.simulate(x0, t=None, *, steps=None, u=None, u_interp="linear", method="LSODA", rtol=1e-12, atol=1e-12, max_abs=1e10, **solver_options)` | method | `Trajectory`, row 0 = x0. `x0` of shape `(D,)` gives one trajectory; `(M, D)` gives M. |
| `.predict_derivative(x, u=None)` | method | Θ(x, u) Ξ, the predicted ẋ |
| `.score(x, t=None, *, x_dot=None, u=None)` | method | R² of predicted against measured derivatives |
| `.simulation_error(x, t=None, *, u=None)` | method | record `.rmse`, `.nrmse`, `.ok`, `.t_last_valid` for a simulation from `x[0]` |
| `.rhs(u=None)` | method | callable `f(t, x)` for use with any integrator |
| `.params()` | method | dict of settings (reproducible configuration) |
| `model[i]` | indexing | trajectory i of an `"independent"` or `"shared_terms"` fit, as an ordinary model |
| `.term_names`, `.state_names`, `.control_names` | property | labels |
| `.terms` | property | machine-readable term descriptions (exponents, derivative indices) |
| `.complexity` | property | number of nonzero coefficients |
| `.status` | property | fit diagnostics: solver state, iterations, numerical rank, conditioning, rows used |
| `.selection` | property | the tuning report after `tune=`, else `None` |
| `.ensemble` | property | ensemble record (`member_coefficients`, `inclusion_probability`) or `None` |
| `.grid`, `.pde_info` | property | the PDE grid and how the PDE was fitted (strong or weak form) |
| `.dt`, `.time_unit`, `.kind` | property | sampling step(s), time-unit label, `"continuous"` |

**Why the name:** it is the method's name in the literature.

#### `DiscreteSINDy`
```python
sindy.DiscreteSINDy(library=None, optimizer=None, lags=1)
```
- **Does:** identifies a map x_{k+1} = Θ(x_k, ..., x_{k−lags+1}, u_k) Ξ.
- **Members:** the same reading members as `SINDy`, plus:
  - `.fit(x, x_next=None, t=None, *, u=None, state_names=None, control_names=None, mode="shared", balance_trajectories=False, sample_weight=None)`;
  - `.simulate(x0, steps, *, u=None, stop=None, max_abs=1e10)`, where `x0` is one state, or any
    history with at least `lags` rows. The input `u` has one row per step: u_k drives x_{k+1}.
    `stop` is an optional predicate that ends a simulation early;
  - `.predict_next(x, u=None)`.
- **`t`:** optional; used only to label output times.
- **Equations:** printed as `x[k+1] = 1.990 x[k] - 1.000 x[k-1]`.
- **Why the name:** it is PySINDy's name. `lags` is the time-series word for the number of past
  values. It replaces `HistoryModel`.

### 3.3 Libraries

Every library supports:
- `lib.transform(x)` → Θ;
- `lib.term_names(variable_names)`;
- `a + b` (terms side by side), `a * b` (all products) and `a.on([i, j])` (only variables i and
  j; inputs u are numbered after the states);
- `.replace(**changes)` and `.params()`.

| Name and signature | Does | Why the name |
|---|---|---|
| `Polynomial(degree=2, include_bias=True, interaction_only=False, include_interaction=True)` | all monomials up to `degree` (1, x, y, x², x y, ...) | standard; arguments as in scikit-learn and PySINDy |
| `Fourier(n_frequencies=1, include_sin=True, include_cos=True)` | sin(k xᵢ), cos(k xᵢ) for k = 1..n | standard |
| `Custom(functions, function_names=None, interaction_only=True, include_bias=False, arities=None)`; `Custom.from_function(f, term_names)` | your own functions applied to the variables (for example exp, 1/x), or one function returning all of Θ | PySINDy's `CustomLibrary`. `function_names` is PySINDy's argument name. `from_function` replaces `FunctionLibrary`. |
| `PDELibrary(function_library=None, derivative_order=2, include_bias=False, include_interaction=True, derivatives=None, method="finite_difference", order=2)` | f(u), spatial derivatives ∂^α u, and their products. `derivatives=["xx", "yy"]` restricts which derivatives. `method` is `"finite_difference"` or `"spectral"`. `order` is the accuracy order. | PySINDy name. `derivatives=` uses the u_xx notation scientists write. |
| `WeakPDELibrary(function_library=None, derivative_order=2, include_bias=False, include_interaction=True, derivatives=None, n_test_functions=100, window_size=None, p=4, seed=0, method="finite_difference", order=2)` | the same terms in weak (integral) form against test functions (1 − s²)^p on randomly placed boxes of `window_size` grid points | PySINDy name; "test functions" and `p` follow the weak-SINDy papers |

### 3.4 Sparse regression

Every optimizer has `.fit(theta, y, sample_weight=None)`, which returns a result record with
`.coefficients`, `.support` and `.status`, plus `.replace(**changes)` and `.params()`.

| Name and signature | Does | Why the name |
|---|---|---|
| `STLSQ(threshold=0.1, alpha=0.05, max_iter=20, normalize_columns=False, unbias=True, initial_guess=None, threshold_units="normalized", keep_terms=None)` | sequentially thresholded least squares: repeatedly fit (ridge strength `alpha`) and remove coefficients below `threshold`. `keep_terms` are never removed. | Brunton, Proctor & Kutz 2016. `threshold` is the paper's λ. `threshold_units` is pending a separate study (Q-08). |
| `SR3(lam=0.005, regularizer="l0", nu=1.0, tol=1e-5, max_iter=30, normalize_columns=False, unbias=False, initial_guess=None, penalty_weights=None)`; `SR3.from_threshold(threshold, nu=1.0)` | sparse relaxed regularized regression. `regularizer` is `"l0"`, `"l1"` or `"l2"`; `penalty_weights` (P, D) penalizes some terms less. `from_threshold` gives the λ whose L0 penalty acts as a hard threshold. | Zheng et al. 2019, Champion et al. 2020; λ (`lam`, since `lambda` is reserved) and ν |
| `ConstrainedSR3(..., constraint_lhs, constraint_rhs, constraint_order="term", enforce_constraints=True)` | SR3 subject to C · vec(Ξ) = d. `constraint_order` says how C's columns are ordered (`"term"` or `"equation"`). `enforce_constraints` returns coefficients that satisfy the constraints to round-off. | literature and PySINDy name |
| `Lasso(alpha=1.0, max_iter=1000, tol=1e-4, normalize_columns=False, unbias=False, initial_guess=None)` | L1-penalized least squares (coordinate descent) | scikit-learn name and scaling |
| `Ensemble(optimizer=None, bagging=True, library_bagging=False, n_models=20, n_samples=None, with_replacement=True, n_terms_to_drop=1, aggregator="median", seed=None)` | E-SINDy: fits `n_models` copies of `optimizer` on resampled rows (`bagging`) and/or with `n_terms_to_drop` random terms removed (`library_bagging`), then aggregates. The model's `.ensemble` reports `member_coefficients` and `inclusion_probability`. | Fasel, Kutz, Brunton & Brunton 2022 |

`alpha` is the ridge strength in STLSQ and the L1 weight in Lasso. Both are the established
meanings, and each docstring says so.

### 3.5 Derivatives

Each differentiator is called as `diff(x, t)` and returns ẋ with the same shape as `x`.

| Name and signature | Does | Why the name |
|---|---|---|
| `FiniteDifference(order=2, derivative_order=1, boundary="one_sided")` | finite differences of accuracy `order` on uniform or irregular grids. `boundary` is `"one_sided"` or `"drop"`. | standard; `order` = accuracy order only |
| `SmoothedFiniteDifference(order=2, derivative_order=1, boundary="one_sided", window_length=11, polyorder=3, regress_on_smoothed=True, smoother=None)` | Savitzky–Golay smoothing (window in samples), then finite differences. `regress_on_smoothed` fits the library on the smoothed states. | PySINDy name; scipy's `window_length` and `polyorder` |
| `SavitzkyGolay(window=1.0, degree=3, window_samples=None)` | derivative of a local polynomial fit of `degree` over a window of `window` time units, or of `window_samples` samples | standard; `degree` replaces the confusing `order`, and `window_samples` the opaque `iwindow` |

### 3.6 Space

#### `Grid`
```python
sindy.Grid(*coords, periodic=False, axis_names=None)
sindy.Grid.uniform(shape, spacing, periodic=False, origin=0.0, axis_names=None)
```
- **Does:** describes a rectilinear spatial grid with one coordinate array per axis, optional
  periodicity per axis, and axis names (default `x`, `y`, `z`).
- **Properties:** `.ndim`, `.shape`, `.spacing`, `.period(axis)`, `.quadrature_weights(axis=None)`.
- **Why the name:** plain English. `axis_names` cannot be mistaken for state names.

### 3.7 Errors and warnings

| Name | Raised when | Why the name |
|---|---|---|
| `NotFittedError` | a model is used before `fit` (subclass of `ValueError` and `AttributeError`) | scikit-learn name |
| `ConvergenceWarning` | a solver stops at `max_iter` or fails; details in `model.status` | scikit-learn name |

### 3.8 The result type (not a top-level name)

`Trajectory` is what `simulate` and `forecast` return. You rarely type its name.

| Member | Meaning |
|---|---|
| `.t` | times, `(K,)` |
| `.x` | states, `(K, D)` for one initial state or `(M, K, D)` for M; NaN after a failure (`.states` is an alias) |
| `.ok`, `.message` | success, and the reason for a failure (for a batch: all ok / first failure) |
| `.status` | per-member detail: `t_last_valid`, `n_valid`, `nfev` (right-hand-side evaluations) |
| `len(traj)`, `traj[i]` | members of a batch |
| `.model` / `.models`, `.selection`, `.timing` | only on results of `sindy.forecast` |

### 3.9 Submodule `sindy.select`

- `sindy.select.tune(x, t=None, *, objective="discovery", validation=None, ...)` is the same as
  `sindy.fit(..., tune=objective)`, with every tuning option visible in one signature.
- **Options:**
  - `max_fits`, `validation_fraction`, `test_fraction`;
  - `split="holdout" | "rolling"`, `n_folds`, `n_validation_blocks`;
  - `candidates`, `n_thresholds`, `thresholds`, `ridge_alphas`, `degrees`, `differentiations`;
  - `criterion` = `"derivative"`, `"one_step"`, `"simulation"`, `"support_stability"`, `"aic"` or
    `"bic"`;
  - `rule` = `"auto"`, `"1se"`, `"tolerance"` or `"min"`, with `tolerance`;
  - `horizons` (validation forecast lengths in steps), `n_origins`, `n_bootstrap`, `seed`, `refit`.
- `sindy.select.SelectionReport`, on `model.selection`, has fields:
  - `objective`, `criterion`, `rule`;
  - `candidates`, `scores`, `chosen_index`, `chosen`, `decision`;
  - `split`, `n_fits`, `wall_time`, `warnings`, `failures`.

  Its methods are `.summary()` and `.choose(criterion=..., rule=..., tolerance=...)`, which
  re-selects among the same candidates without refitting.

### 3.10 Mapping from the current 50 top-level names

**Kept:** same name, possibly with renamed arguments (24 names: the v2 top level).

| Current | v2 |
|---|---|
| `fit` | `fit` (second argument `t`; `tune=` absorbs `objective=`) |
| `simulate` | `simulate` (`left_end` becomes internal) |
| `forecast` | `forecast` (`context` → `x`, `horizon` → `steps`, `kind` → `model`) |
| `save`, `load` | unchanged |
| `SINDy` | `SINDy` (`forecast` → `simulate`, `rollout_error` → `simulation_error`, `coefficients()`, `model[i]`) |
| `DiscreteSINDy` | `DiscreteSINDy` (adds `lags=`) |
| `Polynomial`, `Fourier` | unchanged |
| `Custom` | `Custom` (`names` → `function_names`; adds `from_function`) |
| `PDELibrary` | `PDELibrary` (`multiindices` → `derivatives`) |
| `WeakPDELibrary` | `WeakPDELibrary` (`n_windows` → `n_test_functions`, `window` → `window_size`) |
| `STLSQ` | `STLSQ` (`sparse_ind` → `keep_terms`) |
| `SR3` | `SR3` (`weights` → `penalty_weights`; `weighted_*` regularizer values dropped; `l0_weight` → `from_threshold`) |
| `ConstrainedSR3` | `ConstrainedSR3` (`project_output` → `enforce_constraints`; native `inequality_constraints` removed; `constraint_order` values `"term"`/`"equation"`) |
| `Lasso` | unchanged |
| `Ensemble` | `Ensemble` (`library_ensemble` → `library_bagging`, `n_subset` → `n_samples`, `n_candidates_to_drop` → `n_terms_to_drop`) |
| `FiniteDifference` | `FiniteDifference` (`d` → `derivative_order`) |
| `SmoothedFiniteDifference` | `SmoothedFiniteDifference` (`d` → `derivative_order`) |
| `SavitzkyGolay` | `SavitzkyGolay` (`left`/`right`/`order`/`iwindow` → `window`/`degree`/`window_samples`) |
| `Grid` | `Grid` (`names` → `axis_names`) |
| `NotFittedError`, `ConvergenceWarning` | unchanged |
| `select` (module) | `select` (2 public names instead of 14) |

**Merged into another name (11 names).**

| Current | v2 |
|---|---|
| `HistoryModel` | `DiscreteSINDy(lags=L)` |
| `Forecast`, `BatchForecast`, `ContextForecast`, `BatchContextForecast` | `Trajectory` (returned, not exported) |
| `RolloutStatus` | `Trajectory.status` (class `SimulationStatus`, internal) |
| `FunctionLibrary` | `Custom.from_function` |
| `Tensor` | the `*` operator (class kept in `sindy.libraries`) |
| `Subset` | `.on([...])` (class kept in `sindy.libraries`) |
| `to_canonical` | the `layout=` argument of `fit`; `sindy.pde.reorder` |
| `interpolate_control` | `sindy.controls.interpolate` (one name instead of two) |

**Moved to a submodule (12 names).** They remain importable from the submodule but leave the top
level.

| Current | v2 location |
|---|---|
| `DirectForecaster` | `sindy.forecasting.DirectForecaster` (experimental) |
| `parameterized` | `sindy.libraries.parameterized` (keyword-only arguments) |
| `reorder_constraints` | `sindy.compat.reorder_constraints` (PySINDy migration helper) |
| `finite_difference` | `sindy.differentiation.finite_difference` |
| `ControlRangeError` | `sindy.controls.ControlRangeError` |
| `FitStatus` | `sindy.model.FitStatus` (reached as `model.status`) |
| `SolverStatus` | `sindy.optimizers.SolverStatus` (reached as `model.status.solvers`) |
| `r2_score`, `rmse` | `sindy.metrics` |
| `pde` (module) | `sindy.pde`: documented submodule, not counted among the 24 |
| `baselines`, `forecasting` (modules) | still importable, not in `__all__` |

**Removed from `__all__` (2 names):**
- `ensemble`: the class `Ensemble` remains top level.
- `weak`: the module becomes internal. `WeakPDELibrary` remains top level.

**Metadata:** `__version__` stays.

Total: 24 kept + 11 merged + 12 moved + 2 removed + 1 metadata = **50**. Every current name
appears exactly once.

---

## 4. Open design questions

Each question lists its alternatives with concrete code, the trade-offs and a recommendation. None
is decided.

### O-1. Keep the old names working for a while, or make a clean break?

**Background:**
- **Consumers:** the package is unreleased (version 0.2.0.dev0). Its only consumers are our
  benchmark (sindy-bench, about 30 files that call the native API) and the PySINDy compatibility
  layer.
- **Benchmark evidence:** the frozen M7 benchmark protocol records results produced with the
  current names.

| Option | Example | For | Against |
|---|---|---|---|
| (a) Aliases for one minor version | `HistoryModel(lags=2)` still works, but warns: "HistoryModel is now DiscreteSINDy(lags=2)" | The frozen benchmark adapters keep running unchanged until they are migrated. Each step can be checked separately. | About 60–100 extra lines until the aliases are deleted. Two spellings are visible for a while. |
| (b) Clean break | `HistoryModel` raises `AttributeError`. A migration table in the changelog. | Simplest code immediately; no period with two spellings. | Benchmark, compatibility layer, tests and tutorials must all change in one step, followed by a hard re-freeze of the API snapshot. |

**Either way:** the change is gated on the benchmark reproducing the frozen M7 results bit for bit
(4,540 cases). Renaming must not change any number.

**Recommendation:** (a). The aliases cost little and keep the frozen evidence runnable.

### O-2. Which way round does `coefficients()` return Ξ?

| Option | Example (Lorenz, 10 terms, 3 equations) | For | Against |
|---|---|---|---|
| (a) P × D, terms × equations (native today) | `Xi = model.coefficients()` has shape `(10, 3)`; `Xi[:, 0]` is the x equation | Matches Ẋ = Θ Ξ, so `Theta @ Xi` predicts ẋ. Matches the papers and today's native API. | PySINDy users expect the other way round |
| (b) D × P, equations × terms (PySINDy) | shape `(3, 10)`; `Xi[0]` is the x equation | Familiar to PySINDy users. One row per equation reads naturally. | `Theta @ Xi.T` everywhere. Contradicts the notation in the equations above. |

**Recommendation:** (a), with the orientation stated in the docstring and in the `summary()`
header. The compatibility layer keeps (b) for PySINDy scripts.

### O-3. How are per-trajectory models represented?

With `mode="independent"` or `"shared_terms"`, each trajectory gets its own coefficients.

| Option | Example | For | Against |
|---|---|---|---|
| (a) One model object, indexed | `m = sindy.fit([X1, X2], t, mode="independent")`; `m[1].equations()`; `m.simulate(x0s, t)` simulates all members at once | Batched simulation of all members in one call. Saved as one file. Contracts unchanged. | The model object keeps per-trajectory internals |
| (b) A plain Python list of models | `ms = sindy.fit([X1, X2], t, mode="independent")`; `ms[1].equations()`; `[m.simulate(x0, t) for m in ms]` | No special object; about 70–90 fewer lines | `fit` returns different types depending on `mode`. Batched simulation of members is lost. Three frozen contracts change (coefficient shape, mode semantics, file format). |

**Recommendation:** (a). It keeps one return type for `fit` and the batched simulation that M4
established; `model[i]` already gives the simplicity of (b) when it is wanted.

### O-4. Name of the result type

| Option | Reads as | For | Against |
|---|---|---|---|
| (a) `Trajectory` | "the predicted trajectory" | Fits both simulations and forecasts, and matches how scientists talk about input data ("trajectories") | The same word for input data and output could be confused; both are, however, trajectories |
| (b) `Simulation` | "the simulation result" | Matches the verb `simulate` | Odd for the output of `forecast` |
| (c) `Solution` | like `solve_ivp`'s result object | familiar to SciPy users | suggests an exact solution of the true system |

**Recommendation:** (a) `Trajectory`.

### O-5. How are tuning options passed?

| Option | Example | For | Against |
|---|---|---|---|
| (a) Keyword arguments | `sindy.fit(X, t, tune="forecasting", max_fits=100, degrees=(2, 3))` | Nothing new to learn; one call | `fit` accepts many keywords, but only when `tune` is set |
| (b) An options object | `opts = sindy.select.TuneOptions(max_fits=100, degrees=(2, 3))`; `sindy.fit(X, t, tune="forecasting", tune_options=opts)` | Groups advanced settings; reusable across calls | One more class to learn; two places for tuning settings |

**Recommendation:** (a). The common case is `tune="discovery"` or `tune="forecasting"` with no
options. When an option is given without `tune`, the error says so precisely: "degrees= is a
tuning option; pass tune=True".

### O-6. Reading a single coefficient by name

Today: `model.coefficients[model.term_names.index("x z"), model.feature_names.index("y")]`.

| Option | Example | For | Against |
|---|---|---|---|
| (a) No extra API | `Xi = model.coefficients(); Xi[model.term_names.index("x z"), model.state_names.index("y")]` | No new concept | Index lookups in user code |
| (b) A lookup method | `model.coefficient("x z", equation="y")` → `-1.0` | Reads like the question being asked | One more method; overlaps with `coefficients()` |
| (c) A labelled mapping | `model.coefficients(as_dict=True)["y"]["x z"]` | No new method name | One method with two return types |

**Recommendation:** (a) for now. Revisit if the rewritten tutorials still need index lookups.

### O-7. Where does the PySINDy compatibility layer live?

The compatibility layer is 1,231 lines of the 6,477-line package. The API redesign brings the
native core from about 5,250 to about 4,200–4,400 lines (an estimate, to be measured).

| Option | Example | Package size after v2 | For | Against |
|---|---|---|---|---|
| (a) Inside the package | `import sindy.compat.pysindy as ps` | about 5,400–5,600 lines | One install; nothing to coordinate | Misses a 4,000–5,000 target for the whole package |
| (b) Separate optional package | `pip install sindy-compat`; `import sindy_compat.pysindy as ps` | core about 4,200–4,400; compat separate | Meets the target; the core contains only native code | Two packages to version and test together |

**Recommendation:**
- If 4,000–5,000 is a target for the shipped core package: (b).
- If it is a target for native code only: (a), with compat counted separately.

### O-8. What should `sindy.fit(u, t, grid=g)` do when no library is given?

Today it silently applies `Polynomial(2)` at each grid point. The result is a meaningless model,
`(u)' = 0.000`.

| Option | Example | For | Against |
|---|---|---|---|
| (a) Default to `PDELibrary()` | `sindy.fit(u, t, grid=g)` → `u_t = -1.002 u_x` | The simplest call does the obvious thing | Changes a default (needs a decision record); no stored result depends on the old default |
| (b) Raise an error | "pass library=sindy.PDELibrary() for PDE data" | Explicit | The simplest call fails although the intent is clear |
| (c) Keep today's behaviour | — | No change | Silent nonsense |

**Recommendation:** (a).

### O-9. What does the first implementation step contain?

| Option | Contents | For | Against |
|---|---|---|---|
| (a) Additive fixes first | The defects (PDE default, `+` type check, broken guide examples). Accept `fit(X, t)` with a time array. Add `model.simulate` and `model[i]`. Old names untouched. | Your target example works quickly. Every change is checkable against the frozen benchmark without renaming anything. | The full renaming comes later, in a second step |
| (b) The full v2 at once | everything in this document | One migration | Large change; harder to review and to isolate regressions |

**Recommendation:** (a), followed by v2 in small, separately gated steps:
1. renames behind aliases;
2. merges (result type, HistoryModel, single tuning engine);
3. privatization;
4. alias removal.

---

*Documentation only. No code, defaults or contracts were changed. F1 remains unmerged. Nothing was
pushed.*
