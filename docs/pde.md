# PDEs on gridded data (M5b)

`sindy` identifies PDEs u_t = Θ(u, ∂u) Ξ from fields sampled on rectilinear grids, in strong
form (pointwise spatial derivatives) or weak form (integrals against test functions). Runnable
example: `examples/06_burgers_pde.py` (Burgers at 0, 1 and 5 % noise, strong and weak form, and a
method-of-lines check); also `examples/pde_burgers.py`.

```python
import numpy as np
import sindy

n = 64                                                  # heat equation u_t = 0.1 u_xx
x = np.linspace(0, 2 * np.pi, n, endpoint=False)
t = np.arange(0, 2, 0.01)
u = (np.exp(-0.1 * t)[:, None] * np.sin(x) + np.exp(-0.4 * t)[:, None] * np.cos(2 * x))[..., None]

grid = sindy.Grid(x, periodic=True)                     # one coordinate array per spatial axis
model = sindy.fit(u, t, grid=grid, optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
print(model)                                            # u' =  0.100 u_xx
lib = sindy.PDELibrary(sindy.Polynomial(2, include_bias=False), derivative_order=3,
                       include_bias=True)               # or sindy.WeakPDELibrary(..., n_windows=200)
model = sindy.fit(u, 0.01, grid=grid, library=lib,
                  optimizer=sindy.STLSQ(threshold=0.05, alpha=1e-5))
u_t = model(u)                                          # grid-shaped, same layout as u
```

With `grid=` and no `library=`, `sindy.fit` uses `PDELibrary()` (strong form, cubic
polynomial of u, derivatives up to second order). Before API v2 it used a pointwise
`Polynomial(2)`, which fits no spatial derivative (defect D1). `SINDy(...).fit(u, dt, grid=grid)`
still defaults to the pointwise library (DAT-10).

**Set the ridge `alpha` yourself.** The examples set `alpha=1e-5` on purpose. The default STLSQ
ridge (α = 0.05) is not scaled to the magnitude of the library columns, and PDE features
(especially weak-form integrals) are often small. With the default the fit can return an
**empty model**: with a weak library on clean heat data (‖u_t‖ ≈ 0.07) every coefficient is
shrunk below the threshold (M6 review n-10). Worse, it can return a **wrong but plausible
model**: in M8c, the weak form on clean Burgers data (true u_t = −u u_x + 0.1 u_xx) gave
`u' = -1.02 u u_x - 0.96 u^2 u_x + 1.24 u^3 u_x`, with no u_xx term. Choose α small relative to
the column scale of your library (the examples use `alpha=1e-5`) and check that the result does
not change much when α is lowered further. `sindy.fit` warns on PDE fits when α exceeds 1 % of
the squared norm of a ridge-penalized library column that carries at least 1 % of the target
in an unpenalized least-squares fit (the default weak-form fit above triggers it; the examples'
`alpha=1e-5` does not). The warning can also appear when the result is still right; it does
not apply with `normalize_columns=True` or to optimizers wrapped in an ensemble. Tuning (`"auto"`,
`autotune=True`) is not available for PDE fields.

**Noisy data.** The weak form is the robust choice: in M8c (`examples/06_burgers_pde.py`) it
recovered Burgers exactly at 0, 1 and 5 % noise (≤ 0.3 % coefficient error), while the strong
form with finite differences lost the u_xx term as soon as there was noise. If you use the
strong form on a periodic uniform grid, spectral derivatives are more accurate than finite
differences: `sindy.PDELibrary(method="spectral")`.

**Simulating a PDE model.** PDE models cannot yet be simulated, forecast, tuned or saved
(see the table below). As a user-side workaround (method of lines, not a package feature),
evaluate the fitted model on one snapshot and pass it to `scipy.integrate.solve_ivp`. This is
the pattern of `examples/06_burgers_pde.py`; continuing the heat example above:

```python
from scipy.integrate import solve_ivp

rhs = lambda _, v: model(v[None, :, None])[0, :, 0]   # u_t on one snapshot of shape (1, X, 1)
mol = solve_ivp(rhs, (0, t[-1]), u[0, :, 0], t_eval=t, rtol=1e-6, atol=1e-8)
u_sim = mol.y.T                                        # (T, X), compare with u[..., 0]
```

The time derivative of a single snapshot is never needed here: `model(field)` evaluates only
the spatial terms. For periodic grids the spatial derivatives wrap around the period; on
non-periodic grids you must impose boundary conditions yourself.

## Data layout and grid metadata (DAT-09, PR-04)

* One trajectory is a field `u` of shape **(T, *space, D)**: time first, then one axis per
  spatial dimension in grid order, channels last. Several trajectories: a (B, T, *space, D)
  array or a list of (T_i, *space, D) fields (time lengths may differ; the spatial grid is
  shared). A single channel still needs its channel axis (`u[..., None]`).
* Fields are declared by `grid=`. Shape alone never makes data spatial: without a grid a 3-D
  array is a batch of ODE trajectories (B, T, D), exactly as before M5.
* `Grid(*coords, periodic=..., names=...)`: strictly increasing coordinates per axis (uniform or
  not), a periodic flag per axis (a periodic axis must be uniform; its period is n·h, the
  endpoint is not repeated), axis names (default x, y, z; used in term names).
  `Grid.uniform(shape, spacing, periodic, origin)` builds uniform grids. `grid.cell_weights()`
  gives quadrature weights (h per point on periodic axes, trapezoid otherwise).
* Other layouts: `sindy.pde.to_canonical(u, "xtc")` reorders PySINDy's (X, T, D); letters b, t, c
  and x, y, z name the axes. Wrong layouts raise errors that name the expected shape; a field
  whose first axis matches the grid is reported as a likely time/space swap.
* Time sampling: `t` is the time step or the sample times (uniform or irregular; irregular time grids use Fornberg
  weights on the actual times, as for ODEs).

## Spatial derivatives (DIF-08, DIF-10)

`sindy.pde.derivative_along(f, grid, axis, d, method, order)` and `sindy.pde.partial(f, grid,
alpha)` differentiate along any spatial axis:

| method | axes | notes |
|---|---|---|
| `"finite_difference"`, non-periodic axis | any spacing | Fornberg weights; centred interior, one-sided boundary stencils of the same accuracy (the time-axis rules) |
| `"finite_difference"`, periodic axis | uniform | centred stencils wrapped around the period; even `order` only |
| `"spectral"` | periodic, uniform | FFT (i k)^d; the Nyquist mode of odd derivatives is dropped; refuses non-periodic axes |

Mixed derivatives are applied axis by axis (the full order along one axis at once).
Verification (`results/reports/m5b_verification.json`): observed refinement orders match the
nominal order (2, 4, 6 periodic; 2, 4 with boundaries; 2 on stretched grids), spectral error
4e-15 at n = 32, axis permutations reproduce derivatives exactly.

## Strong form: `PDELibrary` (PDE-01..04, PDE-06/07)

`PDELibrary(function_library=Polynomial(3, include_bias=False), derivative_order=2,
include_bias=False, include_interaction=True, multiindices=None, method="finite_difference",
order=2)`. Columns, in PySINDy 2.1.0 order: `[1] + f_j(u) + ∂^α u_c + f_j(u)·∂^α u_c` (α outer,
channel inner; products by (α, channel) then j). Multi-indices default to all α with
1 ≤ |α| ≤ derivative_order in `itertools.product` order; `multiindices=[(2, 0), (0, 2)]`
selects custom ones. Names use the axis names: `u`, `u_x`, `u_xx`, `u_xy`, `u u_x`, `u^2 u_xx`;
terms are `("pde", f, (α, c))`. The function library is any `sindy` library applied pointwise to
the channels. Coefficients are in physical units of the grid coordinates and time (scaling x by
s scales the u_xx coefficient by s²).

## Weak form: `WeakPDELibrary` (PDE-08/09/11, PDE-M1/M2)

Same terms, names and coefficients as `PDELibrary`, plus `n_windows` (windows per trajectory,
PySINDy `K`), `window` (points per window along (t, *space)), `p` (test-function exponent) and
`seed`. For each window Ω_k (an index box inside the trajectory), φ_k = ∏ ψ(s) with
ψ(s) = (1 − s²)^p on the window mapped to [−1, 1]; rows are the target −∫u ∂_t φ_k and the
columns ∫θ_j φ_k, integrated with the composite trapezoid rule on the window's grid points
(tensor product). Derivatives move onto φ by integration by parts:

| term | weak evaluation |
|---|---|
| 1, f_j(u) | ∫ f_j φ |
| ∂^α u_c | (−1)^{abs(α)} ∫ u_c ∂^α φ (derivative-free) |
| u_c^a ∂_k u_c | −1/(a+1) ∫ u_c^{a+1} ∂_k φ (exact conservative form, derivative-free) |
| other f_j ∂^α u_c | β = α // 2 moved onto f φ by the product rule (PySINDy's split); the rest uses pointwise derivatives (`method`, `order`) |

`model.field_info["weak"]` reports, per trajectory, the windows (index ranges), points per
window, physical extent, p, seed, test function, quadrature and the form of every term
("weak", "conservative", "semi-weak"). Windows are formed within each trajectory, so they never
cross trajectory or split boundaries; equally shaped trajectories get the same windows.
`p` must be at least the largest derivative order moved onto φ (1 for the time derivative),
otherwise the boundary terms would not vanish (an error).

Deviations from PySINDy 2.1.0 `WeakPDELibrary` (by design): windows come from an explicit seed at
fit time (not the global RNG in `__init__`, LD-H2) and are sized in grid points (not half-widths
`H_xt`); `p` below the derivative order is an error (upstream silently raises p; p = 0 gives a
zero target, LD-C10); trapezoid quadrature on the window points (upstream O(h²) weights,
LD §4.5); u^a u_x is integrated exactly in conservative form (upstream differentiates u
pointwise). `predict_derivative` of a weak model evaluates the strong form of the same terms
pointwise (upstream `predict` returns weak-form features), and `score` is the pointwise field
R² with the model's time differentiation.

## Trajectory modes, prediction and scoring

`mode="shared" | "independent" | "shared_support"` work on fields as on ODE trajectories: rows
are formed per trajectory (derivatives, weak integrals), then pooled, fitted separately, or
fitted with a common group-thresholded support (STLSQ). `balance_trajectories=True` is available
in shared mode. A non-PDE library given explicitly with `grid=` (DAT-10) applies the library pointwise and pools
every grid point as a sample. `model(u)` (or `predict_derivative(u, grid=None)`) returns (T, *space, D) for one
field, a (B, ...) array for a batch array and a list for a list; the output follows the input
grid (pass `grid=` for a different resolution). `model.grid`, `model.field_info` describe the fit.

## Unsupported combinations (each raises an actionable error unless noted)

| combination | behaviour |
|---|---|
| simulating or forecasting a PDE model: `simulate`, `forecast`, `rhs`, `rollout_error` (method of lines) | `NotImplementedError`; field-derivative predictions only |
| `sindy.save` of a model fitted on fields | `NotImplementedError` |
| inputs `u=` / `control_names=` with fields | `NotImplementedError` |
| `sample_weight=` with fields | `NotImplementedError` |
| `x_dot=` with `WeakPDELibrary` | `ValueError` (the weak target is formed from the field) |
| `PDELibrary` / `WeakPDELibrary` without `grid=`, or in a discrete or delay model | `ValueError` |
| spectral derivative on a non-periodic axis | `ValueError` |
| periodic axis with non-uniform coordinates | `ValueError` |
| odd finite-difference order on a periodic axis | `ValueError` (use an even order) |
| curvilinear or non-rectilinear grids (coordinates not 1-D per axis) | `ValueError` |
| different spatial grids for different trajectories in one fit | `ValueError` (spatial shape must match the grid) |
| missing data, NaN or partial fields | `ValueError` |
| complex fields | `TypeError` |
| weak windows wrapping around a periodic boundary | not supported: windows stay inside the grid (no error) |
| weak `p` below the derivative order moved onto φ, `p = 0` | `ValueError` |
| weak window with fewer than 2p+1 points along an axis (incl. a default on an axis shorter than 2p+1) | `ValueError` (lower `p` or pass more points) |
| `mode="shared_support"` with an optimizer without `fit_group` (SR3, Lasso) | `NotImplementedError` |
| implicit PDE terms (temporal derivatives in the library, SINDy-PI for PDEs) | not provided (no parameter) |
| PySINDy-compatible `PDELibrary`, `WeakPDELibrary`, `SpectralDerivative` in `sindy.compat.pysindy` | supported as thin wrappers (M5 replay 20261227-190323); a PDE or weak library inside a composite library (`GeneralizedLibrary`, PDE-01/PDE-08 with LIB-05) raises `NotImplementedError` |
| controls with fields (compat `ParameterizedLibrary` on fields) | `NotImplementedError` |
| mixed weak terms other than u_c^a ∂_k u_c | supported, but keep pointwise derivatives ("semi-weak"; noise-sensitive) |

**Weak-form accuracy.** Each window is integrated per axis by a composite trapezoid rule with a
least-norm moment correction: the weights integrate Legendre polynomials up to a degree K ≤
min((n-1)//2, 2p+1) exactly against the test-function derivative (`sindy.weak.axis_vector`).
Plain trapezoid (the M5b rule up to the M5 review) breaks the moments ∫ s^k ∂^m ψ = 0 on short
windows, so the constant part of u leaked into derivative columns: with the default windows
(2p+1 = 9 points on axes under about 95 points) a ∂²ψ column had O(1) relative error and clean data
gave spurious terms (review finding M5-R1). With the correction, the exact-equation residual of the
weak rows on clean data is about 1e-7 relative at the default windows and below 1e-10 at 21 points.
Since M6 (second re-review R2-1) ∂^m ψ is evaluated by Rodrigues' formula with Jacobi polynomials
(rounding-level for every p and m; the power basis lost all digits at p = 48), and K is the
largest degree for which the corrected weights' norm stays within 4× trapezoid's (`GROWTH`) and
the Legendre basis on the nodes is well conditioned. With m ≤ 4 the full degree is kept up to
p = 64 on uniform grids (ratio 1.00); the cap engages only for m within about 2 of p at p ≥ 17
and for short windows on irregular grids, where it lowers the worst noise amplification from
up to 1e4× (p = 48) and about 90× (random 23-point windows) to at most 4×. The exact heat
residual at p = 24 and p = 32 is about 1e-14. If no degree satisfies the bound, the rule is plain
trapezoid and `weak_rows` warns (`info["quadrature_degrees"]` reports the degrees used). On
irregular grids with few points per window the corrected rule is still less accurate than on
uniform ones, so prefer windows of 41 points or more there. **Default behaviour change in M6 (irregular grids
only; D-0027):** at the default p = 4 the cap engages on some short irregular windows, which
trades clean accuracy for bounded noise amplification. Measured by the M6 review: on a 101×128
irregular heat problem the exact clean residual went from 6.1e-6 to 1.7e-4; on a separate
problem (12 seeds, irregular t and x, 200 windows, 0.1 % noise) the median coefficient error
went from 0.003 to 0.001 and the mean F1 from 0.72 to 1.00. At p = 4, uniform grids are
unchanged to ≤ 3e-12 relative; at large p (e.g. 24) they change by design (R2-1, 1.3e-6). The weights are cached by window
shape in a byte-bounded LRU (32 MB; R2-2). Windows need at least 2p+1 points per axis (an error below).

## Evidence

`research/m5/M5B_PROTOCOL.md` (preregistration), `results/reports/m5b_pde.md` (Burgers and
λ–ω, strong vs weak at 0/1/5 % noise, three trajectory modes, PySINDy 2.1.0 parity),
`results/reports/m5b_verification.json`, tests `tests/sindy/test_m5b_*.py`.
