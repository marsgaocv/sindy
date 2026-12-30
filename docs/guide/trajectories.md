# Several trajectories and batches of simulations

Runnable examples: `examples/02_multi_trajectory.py` (one model from 100 trajectories) and
`examples/03_all_pairs.py` (100 models × 20 initial conditions).

The examples on this page share this setup: three runs of the damped oscillator x' = A x,
started from different initial conditions.

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
dt = 0.01
t = np.arange(0, 10, dt)
run = lambda x0: solve_ivp(lambda _, v: A @ v, (0, t[-1]), x0, t_eval=t,
                           rtol=1e-10, atol=1e-10).y.T
xs = [run([2.0, 0.0]), run([0.0, 1.5]), run([1.0, 1.0])]   # three (1000, 2) arrays
```

## Passing several trajectories

For ODEs, a list of (T_i, D) arrays and a stacked (B, T, D) array are equivalent. A list may
hold trajectories of different lengths. Give `t` as one step, or as one time array per
trajectory. Derivatives are computed within each trajectory, never across the joins.

```python
model = sindy.fit(xs, dt)                         # list of trajectories
same = sindy.fit(np.stack(xs), dt)                # (3, 1000, 2) array: the same fit
assert np.allclose(model.coefficients(), same.coefficients())
uneven = sindy.fit([xs[0], xs[1][:500]], [t, t[:500]])   # own time array per trajectory
```

A 3-D array is read as a batch of ODE trajectories unless you pass `grid=` (PDE fields,
`docs/pde.md`).

## The three modes

| `mode=` | result |
|---|---|
| `"shared"` (default) | one model: all trajectories obey the same equations |
| `"independent"` | one coefficient matrix per trajectory, each fitted on its own |
| `"shared_support"` | the same terms for every trajectory, with trajectory-specific coefficients (STLSQ) |

With `"independent"` or `"shared_support"`, `len(model)` is the number of trajectories and
`model[i]` is the model of trajectory i (an ordinary single model). `len()` of a shared model
raises an error.

```python
per_run = sindy.fit(xs, dt, mode="independent")
len(per_run), per_run[0].coefficients().shape    # 3, (6, 2)
per_run.coefficients().shape                     # (3, 6, 2): (trajectory, term, state)
grouped = sindy.fit(xs, dt, mode="shared_support")
```

## Looking up a coefficient

`model.coefficients()` has one row per term (labelled by `model.term_names`) and one column
per state:

```python
C = model.coefficients()
c = C[model.term_names.index("x1"), 0]           # coefficient of x1 in the x0' equation
assert abs(c - 2.0) < 0.02
```

## Simulating with several models: the pairing rule

`simulate`, `forecast` and `model(X)` on a model with M per-trajectory coefficient matrices
pair models and inputs as follows:

| inputs you pass | what runs | `.x` shape (simulate) |
|---|---|---|
| one input, e.g. `x0` of shape (D,) | every model from that input | (M, K, D) |
| exactly M inputs, e.g. (M, D) | input i with model i only (one-to-one) | (M, K, D) |
| any number N of inputs with `all_pairs=True` | every model on every input | (M, N, K, D) |
| another number of inputs without `all_pairs` | error | |

**Caution.** When the number of inputs happens to equal the number of models, the inputs are
paired one-to-one, not crossed, and no warning is given. With 100 models and 100 initial
states you get 100 runs, not 10,000. Pass `all_pairs=True` whenever you want every
combination.

```python
X0 = np.array([[0.5, -1.0], [1.0, 0.0], [0.2, 0.3]])     # 3 inputs, 3 models
paired = per_run.simulate(X0, steps=50)                    # model i from X0[i]
crossed = per_run.simulate(X0, steps=50, all_pairs=True)   # every model from every X0
one = per_run.simulate(X0[0], steps=50)                    # every model from X0[0]
assert paired.x.shape == (3, 51, 2) and crossed.x.shape == (3, 3, 51, 2)
assert one.x.shape == (3, 51, 2)
```

The output layout is always (model, input, time, state), with the input axis dropped when
inputs are paired or when there is a single input. `forecast` follows the same rule for its
data argument (one window per model, or `all_pairs=True`), and `forecast(steps=N)` with no
data continues each model's own training trajectory.

## Large batches: choosing the integrator

The default integrator is LSODA with `rtol = atol = 1e-12`. It is accurate but slow when
there are thousands of runs, because each run is integrated separately. `method="rk4"`
integrates the whole batch in one vectorized fixed-step loop on the sample grid; in our tests
it was about 13× faster for 2,000 runs (100 models × 20 initial conditions, as in
`examples/03_all_pairs.ipynb`). It is fixed-step: the step is the fitted `dt` (or the spacing
of `t`), so check that this step is small enough for your dynamics, for
example by comparing a few runs with the default method.

```python
fast = per_run.simulate(X0, steps=500, all_pairs=True, method="rk4")
ref = per_run.simulate(X0, steps=500, all_pairs=True)
assert np.abs(fast.x - ref.x).max() < 1e-6
```

## Results

`simulate` and `forecast` return a result object, not an array: `.x` holds the states,
`.t` the times, `.ok` and `.status` report failures (a run that diverges is NaN from that
sample on and has `ok=False`; see `docs/guide/forecasting.md`). `np.asarray(result)` returns
`.x`. If the members of a batch have their own time grids (a list of `t`), `simulate`
returns a list with one result per member; use each member's `.x`.

```python
arr = np.asarray(paired)                          # the same as paired.x
assert arr.shape == (3, 51, 2) and paired.ok
```

Tuning (`autotune=True`, `"auto"`) works in `mode="shared"` only. For one tuned model per
trajectory, tune each one: `[sindy.fit(xi, dt, autotune=True) for xi in xs]`.
