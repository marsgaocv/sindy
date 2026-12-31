# Tuning: validation-based selection (`"auto"`, `autotune=True`, `sindy.select`)

A setting given as `"auto"` or as a list of candidates is chosen on validation data; everything
else is fixed. `autotune=True` makes every component you did not pass `"auto"`.

```python
import numpy as np
from scipy.integrate import solve_ivp
import sindy

A = np.array([[-0.1, 2.0], [-2.0, -0.1]])
dt = 0.01
t = np.arange(0, 10, dt)
sim = lambda x0: solve_ivp(lambda _, v: A @ v, (0, t[-1]), x0, t_eval=t,
                           rtol=1e-12, atol=1e-12).y.T
X, X_valid = sim([2.0, 0.0]), sim([0.0, 1.5])

model = sindy.fit(X, dt, autotune=True)                  # threshold, degree, differentiation
model = sindy.fit(X, dt, optimizer=sindy.STLSQ(threshold="auto"))       # one setting
model = sindy.fit(X, dt, optimizer=sindy.STLSQ(threshold=[0.02, 0.05, 0.2]),
                  library=sindy.Polynomial(degree=[1, 2]))              # candidate lists
model = sindy.fit(X, dt, autotune=True, objective="forecasting", validation=X_valid,
                  tuning=sindy.select.Options(n_bootstrap=0))
print(model.summary())            # ends with a "selection:" block
report = model.selection          # SelectionReport; report.as_dict() is JSON-ready
again = sindy.fit(X_valid, dt, **model.settings)          # refit the chosen settings
```

**What the two objectives score.** Both score each candidate by its validation *simulation
error*: the candidate model is simulated from validation states and compared with the observed
validation data (criterion `"rollout"`).
- `objective="discovery"` (the default) uses short horizons, 10, 25 and 50 steps. It asks
  whether the identified equations reproduce the local dynamics.
- `objective="forecasting"` uses long horizons, 100, 250 and 500 steps. Horizons that do not fit
  in the validation data are dropped, with a message (see the diagnostics below).

Earlier versions scored the discovery objective by the error of the fitted derivatives instead. On
noisy data that rule often dropped true terms. In preregistered tests (30 fresh seeds, 6 systems,
noise 0–10 %) simulation error raised the support F1 from 0.51 to 0.74 and exact recovery by 14
points, and the long horizons cut forecasting error by 43–49 % (§9). To reproduce the earlier
behaviour, pass `tuning=sindy.select.Options(criterion="derivative")` or, for forecasting,
`Options(horizons=(10, 25, 50))`. Settings you pass explicitly are always used as given.

### Diagnostics after tuning
After tuning, `model.selection.checks` lists diagnostic messages. They also appear in
`model.summary()`, and `sindy.fit` raises each one as a `UserWarning`. They never change the
selected model.

- **Criteria disagree** (only with `criterion="derivative"`): the simulation-error criterion,
  evaluated on the same candidates, prefers a model with different terms (for candidates with
  different libraries, a different number of terms). Compare with the default criterion.
- **Horizons reduced**: a default forecasting horizon was dropped because the validation data
  cannot hold it with 20 rollout origins (common on one short trajectory); if no long horizon
  fits, 10, 25 and 50 steps are used. Give more validation data, or pass
  `Options(horizons=...)` to choose them yourself; an explicit horizon longer than the
  validation data is dropped too and recorded in `model.selection.warnings`.
- **Long rollout diverges** (delay and discrete models): validation scores only short
  rollouts (10, 25 and 50 steps by default), but the selected model diverges when simulated
  across the whole validation block. Check `forecast(...).ok` before trusting the forecasts,
  and set `tuning=sindy.select.Options(horizons=...)` to the horizon you need.

```python-norun
model = sindy.fit(X, dt, autotune=True)        # each check is also raised as a UserWarning
for message in model.selection.checks:
    print(message)
```

Delay and discrete models are always tuned with the rollout criterion, whatever `objective`
says (§6). That is why their report shows `objective="forecasting"`.

| tunable setting | `"auto"` candidates (default first where it applies) |
|---|---|
| `STLSQ(threshold=)`, `SR3(lam=)`, `ConstrainedSR3(lam=)`, `Lasso(alpha=)` | the data-scaled sparsity grid (§2) |
| `STLSQ(alpha=)` (ridge) | 0.05, 0, 1e-3, 1e-2, 0.1 |
| `Polynomial(degree=)` | 1, 2, 3 (delay models: 1, 2) |
| `SmoothedFiniteDifference(window_length=)` | 11, 7, 15 (windows above a quarter of the shortest trajectory are skipped) |
| `differentiation=` | the default list of §2; a list of differentiators is used as given |
| `library=[lib1, lib2, ...]` | the given libraries (continuous models only) |
| `lags=` | 1, 2, 4, 8 (delay models; never set by `autotune`) |

`autotune=True` sets `threshold`, `degree` and (continuous models) `differentiation` to `"auto"`
for the components you did not pass; `lags` is tuned only if you write `lags="auto"` or a list.
Explicit values are never changed. Without anything to tune, `sindy.fit` is the plain fit, and
`objective=`, `validation=` and `tuning=` raise a `ValueError`. `objective` is `"discovery"`
(default) or `"forecasting"`. Rarely changed settings go in `tuning=sindy.select.Options(...)`:

| `Options` field (default) | meaning (`sindy.select.tune` name) |
|---|---|
| `max_fits` (200) | candidate-fit budget (`budget`) |
| `validation_fraction` (0.25) | share of the data used for validation (`valid_fraction`) |
| `split` ("block") | `"block"` or `"rolling"` for one trajectory (`scheme`) |
| `n_folds` (3), `n_validation_blocks` (1) | rolling folds; validation units in a block split (`n_valid_blocks`) |
| `criterion` (None: simulation error, `"rollout"`), `rule` ("auto"), `tolerance` (0.05) | §3, §4 |
| `horizons` (None: 10, 25, 50 steps for discovery; 100, 250, 500 for forecasting; 10, 25, 50 for delay and discrete models), `n_origins` (20) | simulation-error criterion |
| `n_bootstrap` (8) | stability refits per candidate (0 skips them) |
| `n_thresholds` (10), `seed` (0) | sparsity-grid size; bootstrap seed |
| `refit` (True) | §5 |

`sindy.select.tune(x, dt, ...)` is the underlying function; it also takes `test_fraction`
(held-out test tail), `reference=` (the reference differentiation) and an explicit `pool=`, which
`sindy.fit` does not expose.

### Threshold units (`STLSQ(threshold_units=)`)
This setting matters only with `normalize_columns=True`, where every library column is scaled
to unit norm before the regression.

- `"normalized"` (default, PySINDy semantics): the threshold acts on the coefficients of the
  unit-norm columns. Whether a term survives then depends on how large its column is.
- `"physical"`: the threshold acts on the coefficients in the units of the original columns,
  as without normalization. The ridge `alpha` still acts on the normalized coefficients.

When states have very different scales the two can select different terms:

```python
Xs = X * np.array([100.0, 1.0])                  # first state measured in other units
norm = sindy.fit(Xs, dt, optimizer=sindy.STLSQ(threshold=0.05, normalize_columns=True))
phys = sindy.fit(Xs, dt, optimizer=sindy.STLSQ(threshold=0.05, normalize_columns=True,
                                               threshold_units="physical"))
print(norm)    # keeps x1' = -0.020 x0 (the true term, -2 x0 / 100)
print(phys)    # drops it: |-0.020| < 0.05 in physical units
```

## 1. Splits of the raw observations

The split acts on raw sample indices **before** any smoothing or differentiation
(`sindy.select.split`). Each block is then preprocessed on its own, so no filter can read
across a boundary.

| data | split (`kind`) | validation units |
|---|---|---|
| several trajectories | hold out complete trajectories (`"trajectories"`): the last `round(test_fraction·B)` are held-out test, the `max(1, round(valid_fraction·B))` before them validate, the rest train. The input order decides. | one per held-out trajectory |
| one trajectory | chronological `train | gap | valid [| gap | test]` (`"block"`). `Options(n_validation_blocks=k)` cuts the validation range into k units separated by gaps. | 1, or k |
| one trajectory, `Options(split="rolling")` | `n_folds` rolling origins: fold j trains on `[0, a_j)` and validates on the j-th of `n_folds` equal blocks of the validation range | one per fold |
| `validation=` given | `"explicit"`: all of X trains, every validation trajectory is one unit | one per trajectory |

With `split="rolling"` the purge gap is applied **per fold**. The gap and the validation block of
fold j lie inside the training prefix of fold j+1. Perturbing a "gap" sample can therefore change
later folds' training fits, and so the selection. This is by design. The held-out
test tail is never read by any fold.

`validation=` takes an array or a list of arrays sampled with the training step, or a dict
`{"x": ..., "dt" | "t": ..., "u": ...}`. With controls the dict and its `"u"` are required.
The internal-split options do not apply to explicit validation data: `validation=` together with
a non-default `test_fraction`, `split` (`scheme`) or `n_validation_blocks` raises a `ValueError` naming them,
and the report's `settings` records the split options (`valid_fraction`, `test_fraction`,
`scheme`, `n_folds`, `n_valid_blocks`) as `null` for an explicit split.

**Held-out test tail.** `test_fraction` (default 0; `sindy.select.tune` only) reserves the end of the data (or the last
trajectories). Fitting, selection and the refit never read it. It is preceded by a purge gap.

**Purge.** The gap is `max over the pool and the reference of reach(differentiation) + 1`,
plus `L - 1` for a history length L (delay models, §6). `reach` counts the samples a
differentiation reads on either side of an output row:

| differentiation | reach (samples) |
|---|---|
| `FiniteDifference(order, d)` | max(interior half-width, `d + order - 1` with one-sided boundaries) |
| `SmoothedFiniteDifference` | `window_length - 1` (the Savitzky–Golay boundary fit reads a whole window) + the FD stencil |
| `SavitzkyGolay` | its window, in samples (`iwindow=True`) or `ceil(window / smallest step) + 1` |
| anything else | its `reach` attribute (int or callable(h_min)); otherwise 10 samples and a warning |

The `+ 1` is the reach of the next-state (one-step) target. Splitting first already prevents
filters from crossing boundaries. The gap also keeps the training block's last rows and the
validation block's first rows from being near-duplicates.

**Fallback.** The split is unreliable if a training block has fewer than `max(20, 2P)` samples
(P = base library size) or a validation unit has fewer than `max(10, 2·reach(reference) + 3)`.
In that case nothing is selected: the base configuration is fitted on all non-test data, and
the report carries `fallback=True` and a warning that starts with "frozen-default fallback"
(the defaults are used unchanged).

## 2. Candidate pool (training data only)

`sindy.select.candidate_pool` returns plain config dicts
`{"differentiation", "library", "optimizer": params dict, "sparsity": float}`. Entry 0 is the
base configuration (the given or default components, i.e. the *default* arm). Each axis
combination then gets its own threshold grid:

- **differentiation** (`differentiation="auto"`): the base `FiniteDifference()`,
  `FiniteDifference(order=4)`, `SmoothedFiniteDifference` with windows 7 and 15 (only windows ≤ a
  quarter of the training block). A list replaces this pool. `SavitzkyGolay` can be listed; it is
  not a default because it is slower.
- **library**: `Polynomial(degree="auto")` varies the degree (1, 2, 3), a list of degrees uses
  those; `library=[...]` compares whole libraries. Other libraries stay fixed.
- **ridge alpha** (STLSQ): `STLSQ(alpha="auto")` or a list; by default the given alpha only.
- **threshold** (data-scaled): `n_thresholds` (default 10) values (`"auto"`; a list gives the values), log-spaced between
  `max(5th percentile, 1e-4·max)` and `max` of |ξ_LS|. ξ_LS is the unregularized least-squares
  solution of that (differentiation, library) on the training rows. STLSQ uses the values as
  thresholds. SR3 maps them to `lam = thr²/(2ν)` (l0) or `thr/ν` (l1). Lasso instead uses
  `alpha_max · geomspace(1e-4, 1, n)` with `alpha_max = max|Θᵀẏ|/N`.
- **history length L**: an axis of delay models only (`lags="auto"` or a list), selected by the
  map path of §6, not part of this pool.

A pool built for one objective serves every criterion: criteria are compared on equal pools
(`select(report, criterion)`). `pool=` passes an explicit pool. Entries may hold component
objects instead of params dicts when a component cannot be serialized.

**Budget.** The budget (`Options(max_fits=)`) counts candidate training fits (configs × folds), default 200. A larger
pool is thinned deterministically: the base is kept and evenly spaced entries of the rest are
taken. The report gives the truncation and the actual `n_fits`, which includes bootstrap refits
and the final refit. The budget therefore does **not** bound the total cost: with the default
`n_bootstrap=8` every candidate also gets 8 stability refits, so a 121-candidate pool costs
about 1,090 fits, whatever the objective. Pass `tuning=sindy.select.Options(n_bootstrap=0)` when the stability column is not needed.

## 3. Criteria (validation data only, unless stated)

Every candidate is fitted on each fold's training block exactly as `sindy.fit` would fit it.
Its scores are then means over the validation units. Denominators come from the training scale:
s_x,j is the std of training state j, and s_d,j is the std of the reference derivative of
output j on the training block. Both are floored at `1e-6·max + 1e-12`.

| criterion | definition |
|---|---|
| `derivative` | mean over rows and outputs of ((Θ(x̃)ξ − ẋ_ref)/s_d,j)². ẋ_ref and x̃ come from the **fixed reference differentiation** applied to the validation segment alone. The default is `SavitzkyGolay(left=4, right=4, order=3, iwindow=True)`, a local cubic over 9 samples. It is the same target for every candidate whatever its own differentiation (§7.2: no candidate gets cleaner validation derivatives). It is O(h⁴) on clean data and has about 20× less noise variance than a central difference. `reference=` replaces it. |
| `one_step` | one RK4 step of the candidate from every validation sample to the next (controls linear at the half step). Score: mean of ((x̂_{k+1} − x_{k+1})/s_x,j)². |
| `rollout` | up to `n_origins=20` evenly spaced origins per unit, vectorized RK4 on the sample grid with the observed controls. At each prespecified horizon h (steps; default 10, 25, 50 for discovery and 100, 250, 500 for forecasting; see §4 for horizons that do not fit): e_h = sqrt(mean_{k≤h} mean_j ((x̂_k − x_k)/s_x,j)²), capped at `MAX_ERROR = 10`. A rollout that becomes non-finite or leaves `1e3·max|x_train|` is charged `MAX_ERROR`. Score: mean over horizons of the mean over origins. `rollout_by_horizon` and `rollout_failures` are kept. |
| `stability` | training data only: `n_bootstrap=8` block-bootstrap resamples (10 contiguous row blocks, seed 0) of the training rows, refitted with the candidate's optimizer. Score: the fraction that reproduce the support exactly (`jaccard` gives the mean Jaccard index). Alone it is degenerate (the empty model is perfectly stable). It is a diagnostic or a secondary criterion. |
| `pareto` | flag for the sparsity–accuracy frontier: not dominated in (n_terms, derivative). |
| `aic`, `bic` (`aicc`) | Gaussian i.i.d. likelihood per output on the validation derivative residuals: AIC = Σ_j n ln(RSS_j/n) + 2k_j, BIC = Σ_j n ln(RSS_j/n) + k_j ln n (k_j = active terms of output j). Applicability rule: residuals are thinned with stride 2·reach(reference) + 1, so that under i.i.d. measurement noise no two kept residuals share a sample. AIC/BIC are reported only if the thinned residuals' lag-1 autocorrelation satisfies \|ρ₁\| ≤ 0.3 (max over outputs, averaged over units). Otherwise the value is `NaN` / `null` with `ic_applicable=False`, which is "not applicable". In practice wrong models (structured, smooth residuals) are rejected by this check, and on clean data AIC/BIC are always n/a. |

## 4. Selection rules (predeclared, recorded)

Both objectives use the criterion `rollout` (simulation error): `objective="discovery"` over
10, 25 and 50 steps, `objective="forecasting"` over 100, 250 and 500 steps. When a long forecasting
horizon h does not satisfy h ≤ (validation length) − 1 − `n_origins` in a validation unit it is
dropped, and if none is left the short horizons are used, so a candidate is never scored on a single rollout. `Options(criterion=)` overrides it, and `Options(rule=)` (`"auto"`, `"1se"`, `"tolerance"`,
`"min"`) sets the rule.

Let L_i be the criterion loss (stability: 1 − stability) and best = argmin L over candidates
that did not fail.

- `"1se"` (auto when the best candidate has ≥ 2 independent validation units: held-out
  trajectories, validation blocks or rolling folds): eligible if
  L_i ≤ L_best + max(SE, 1e-8), with SE = std(unit losses of best, ddof = 1)/√n_units.
- `"tolerance"` (auto otherwise; fixed `TOLERANCE = 0.05`): eligible if
  L_i ≤ L_best + max(0.05·|L_best|, 1e-8).
- `"min"` (auto for AIC/BIC): eligible if L_i ≤ L_best.
- Among eligible candidates take the fewest active (term, equation) pairs, then the largest
  sparsity parameter (threshold / lam / alpha), then the pool order.

The absolute floor 1e-8 treats numerically indistinguishable losses (clean data) as ties. It
is a safeguard added to the standard rule.

`sindy.select.select(report_or_table, criterion, rule, tolerance)` applies any rule to a
saved pool. This lets selectors be compared on equal pools and matched budgets.

**Noise floor caveat.** On noisy data every derivative loss includes the reference's noise
floor. A relative tolerance then allows proportionally more model error, so weak terms whose
contribution falls below about 5 % of the floor are dropped. With independent units, the 1-SE
rule scales with the actual sampling variability instead.

## 5. Refit (predeclared)

`Options(refit=True)` (default): the chosen configuration is refitted on train + validation. For one
trajectory this means two segments, with the gap excluded. Otherwise it means the training
plus validation trajectories (`validation=` data included). `refit=False` keeps the training
block (last fold). The report's `refit` gives the data used.

`refit="all"` refits on every non-test sample of each trajectory as one contiguous
segment, gap included. `sindy.forecasting.forecast(..., tune=True)` uses this mode.

The two context-forecasting paths therefore differ by default:
`sindy.fit(context, dt, autotune=True, objective="forecasting")` refits on train + validation
(gap left out), while `sindy.forecasting.forecast(context, ..., tune=True)` refits on the whole
context. Pass `tuning=sindy.select.Options(refit="all")` to the first to reproduce the second
(tutorial 03 checks this to 1e-12).

The report records whether the refit changed the selected support
(`model.selection.refit["support_changed"]`, with a warning). Selection compares the candidates'
training-block fits; the returned model is the refit, and a coefficient near the threshold can
switch on or off when data are added. In our tests on simulated systems this happened in up to
80 % of the noisy Lorenz cases and never on clean data.

## 6. Discrete and delay models; context forecasting

`sindy.fit(x, discrete=True, ...)` and `sindy.fit(y, t, lags=..., ...)` tune on **one
trajectory** with the map path (`sindy.select._tune_map`):

- a chronological `train | gap | valid` split (valid fraction 0.25);
- the simulation (rollout) criterion: the model's own iteration from validation windows, with the
  known inputs; one validation unit, so the 5 % tolerance rule;
- a refit on the whole trajectory.

| model | pool axes | purge |
|---|---|---|
| map (`discrete=True`) | degree 1–3 if `"auto"`, sparsity grid (LS on next-state targets) | 2 |
| delay (`lags=`) | L ∈ (1, 2, 4, 8) for `lags="auto"` (or the given list, or the given L); degree 1–2 if `"auto"`; sparsity grid. A (L, library) pair needs ≥ 2P training windows. | max L + 1 |

Derivative, stability and AIC/BIC are not defined for maps and are reported as `NaN`. If the
trajectory is too short (training block < max(20, 2P) or validation block < max(10, L + 11)),
the defaults are fitted on the whole trajectory, with `fallback=True` and a message. The report
records the L values in the pool (`settings["lags"]`) and the chosen one
(`settings["lags_chosen"]`); `model.lags` is the chosen L. Of the `Options`, only `horizons`
applies; `validation=`, `x_next` and library lists are not supported here.

**Context forecasting.** `sindy.fit(context, t, autotune=True, objective="forecasting")`
tunes on the context alone (with the internal split of §1), and `.forecast(steps=H)` continues
it. The v1 function `sindy.forecasting.forecast(context, horizon, ..., tune=True)` keeps its v1
selection: `sindy.select.tune_context` (chronological split inside the context, rollout
criterion over the short horizons 10, 25 and 50, refit on the whole context, `refit="all"`);
E1 did not change it.

## 7. Report (`model.selection`)

`SelectionReport` fields: `objective`, `criterion`, `rule`, `pool` (configs), `table` (one row
per candidate: every criterion, the per-unit values `*_units`, `n_terms`, `sparsity`,
`solver_state`, `failed`), `chosen`, `chosen_config`, `selection` (best index, bound, SE or
tolerance, number of eligible candidates, pool truncation), `split` (kind, index ranges of
every train / valid / gap / test segment, purge, description), `n_fits`, `wall_time`,
`failures`, `warnings`, `settings`, `refit`, `fallback`. `as_dict()` is JSON-serializable
(non-finite numbers become `null`). `coefficients[i][f]` holds candidate i's training
coefficients in fold f. It is kept for inspection and is not serialized. A refit drops a stale report. The report is not saved by `sindy.save`.

## 8. What is not done

- **No ground truth.** No argument accepts true equations or supports; selection uses only the
  training and validation data.
- PDE fields (`grid=`) and weak libraries are refused when anything is tuned
  (`NotImplementedError`), and so are `mode` other than `"shared"`, `sample_weight`,
  `balance_trajectories=True` and supplied `x_dot`. For one model per trajectory, tune each
  trajectory: `[sindy.fit(xi, t, autotune=True) for xi in trajectories]`.
- Discrete and delay tuning uses one trajectory (§6).
- Rollout scoring uses fixed-step RK4 on the sample grid. It is not the adaptive integrator
  of `simulate()`, so it can differ for stiff candidates.

## 9. Measured limitations

These come from our tests on simulated systems: 10 seeds, 4 ODE systems plus 2 partially
observed views, one sample size per system, noise 0/1/5 %, one validation trajectory. They are
observations, not general guarantees.

- **Discovery at high noise (earlier derivative criterion).** With one validation unit, the
  former discovery rule (derivative criterion, 5 % tolerance, fewest-terms tie-break) underfit
  clearly at 5 % noise: on average
  2.0, 1.8 and 2.2 of 4 true terms on the oscillator, Van der Pol and Duffing. At 1 % it underfit
  only on the oscillator. In these tests, the forecasting objective had the higher support F1 on
  average. With noisy data, compare both objectives, inspect `model.selection.table`, and prefer
  several validation units so that the 1-SE rule applies (several validation trajectories, or the
  internal split with `Options(n_validation_blocks=k)`).
- **Simulation error for discovery.** On fresh seeds through `sindy.fit(..., autotune=True)`
  (single trajectory, internal split, 720 cases) the simulation-error criterion raised the
  support F1 from 0.511 to 0.743 (95 % CI of the gain [0.217, 0.245]) and exact recovery by 14
  points.
- **Long horizons for forecasting.** With horizons 100/250/500 the tuned forecasting error
  fell by 49 % on chaotic and 43 % on non-chaotic systems, at about 9.5 s extra per fit. For
  delay models (`lags="auto"`) long horizons helped on chaotic data but were 5–7 % worse on two
  noisy non-chaotic systems, so they stay opt-in there: `tuning=Options(horizons=(100, 250, 500))`.
- **Selection can be worse than the defaults (earlier short forecasting horizons).** Under 5 % noise, forecasting selection forecast
  worse than the default configuration on the oscillator (score 0.147 vs 0.108) and on Lorenz
  (1.19 vs 0.63); at 1 % it was better on every system. On Lorenz (dt = 0.002) the default rollout
  horizons (10/25/50 steps) are far shorter than the forecast horizon of interest. Set
  `Options(horizons=...)` to the horizon you care about.
- **History models.** Tuned delay models with long lags can be unstable. On clean Lorenz observed
  in x only, the tuned history model diverged in 67 % of the test forecasts. Check
  `forecast(...).status`.
- **Cost.** The default pool is 121 candidates and 1,090 fits including the bootstrap stability
  refits. Single-threaded tuning took 3–5 s with 1,000–2,000 training samples and 9–16 s with
  5,000. Use `tuning=sindy.select.Options(n_bootstrap=0)` when the stability column is not
  needed (122 fits). With the rollout criterion (the default for both objectives) the chosen
  candidate does not change. Tuning of maps runs no stability refits.
