# M8c — End-to-end usability evaluation

Baseline: `rsi/continuous` at ade298b43 (API v2, D-0039). Decision: D-0040. Evaluation only, so
nothing in the package changed. M9 has not started.

## Method
- **Evaluators.** Three independent agents acted as first-time users. They could read only
  `README.md`, `docs/guide`, `docs/tutorials`, `docs/pde.md`, `MIGRATION_v2.md`,
  `EXCLUSIONS.md`, the existing examples, and runtime help, warnings and errors. They had no
  access to `src/` or `tests/`. Their brief is in `results/m8c/BRIEF.md`.
- **Environment.** The package was installed with `pip install .` into a fresh venv, plus
  matplotlib; data is synthetic, generated from fixed seeds.
- **Checks.** Each script prints its equations and quantitative errors against the truth,
  then asserts loose thresholds that were set honestly. Results that turned out bad are
  reported here rather than hidden by loosened asserts.
- **Diagnosis.** The lead then traced each finding to its cause in the source.
- **Verification.** The lead re-ran all seven scripts with `-W error::FutureWarning`: every
  one exits 0. The logs are in `results/m8c/run_logs/` and each evaluator's detailed notes in
  `results/m8c/notes/NN.md`.
- **LOC rule.** SINDy LOC counts the non-blank, non-comment lines between the
  `# [sindy]` and `# [/sindy]` markers. Data generation, metrics and plotting are excluded.

## Workflows

| # | Script | SINDy LOC | Runtime | Result |
|---|---|---|---|---|
| 1 | `01_lorenz.py` | 4 | 2.5 s | Exact support, max relative coefficient error 1.5e-3. A simulation from x(0) stays within 0.2 attractor std for 7.1 time units (6.4 Lyapunov times). `forecast(steps=)` continues the data for 3.9 time units. |
| 2 | `02_multi_trajectory.py` | 7 | 4.4 s | 100 short noisy trajectories fit jointly give the exact support, error 5.4e-3. One trajectory alone gives error 3.5e-2 and a spurious constant term; only 6 of 20 single-trajectory fits find the right support. |
| 3 | `03_all_pairs.py` | 2 | 21 s | 100 independent oscillator models × 20 new initial conditions give an output of shape (100, 20, 501, 2). It matches per-model loops to 1e-10; relative RMSE against the truth is 3.2e-4 or less. |
| 4 | `04_partial_lorenz.py` | 11 | 5.8 s | `lags="auto"` picks L = 8, but forecasts stay useful for only 0.21 Lyapunov times, the same as linear AR(8) (0.19). A cubic variant found by hand lasts 1.13 Lyapunov times, an optimistic figure because it was chosen on the test stretch. |
| 5 | `05_autotune_noisy.py` | 21 (1 per fit) | 32 s | Lorenz with 2 % noise; results by configuration in the table below. |
| 6 | `06_burgers_pde.py` | 10 | 6.7 s | The weak form is exact at 0 %, 1 % and 5 % noise (≤ 0.3 % error). The strong form is exact only on clean data; with noise it loses u_xx. Both require hand-set `alpha=1e-5`. |
| 7 | `07_save_load_forecast.py` | 8 | 3.1 s | Equations, coefficients and both kinds of forecast are bitwise identical after reload, including in a fresh subprocess. |

Example 5 in detail:

| Configuration | True terms found | Spurious | Coefficient error | Valid forecast time |
|---|---|---|---|---|
| default | 7/7 | 1 | 0.008 | 1.94 Λ |
| `autotune=True` | 6/7 | 0 | 0.085 | 0.48 Λ |
| `objective="forecasting"` | 7/7 | 0 | 0.003 | 3.47 Λ |
| `threshold="auto"` | 7/7 | 0 | 0.007 | 1.70 Λ |

**What works well:**
- The core workflow (fit, print, simulate, forecast) takes 2–4 lines, and joint fitting and
  `all_pairs` take one line each.
- Error messages are good enough to teach the API. The `all_pairs` semantics were learned
  from one.
- Save and load are exact.
- The weak form is robust to noise.

## Findings (prioritized by user impact; cause verified in source unless marked)

### P0: blocks users or misleads them silently
- **U1. Discovery autotune drops true terms on noisy data, with no warning (ex. 5).**
  - **What happens:** the true −y term is lost, ρ comes out as 25.5, and adding several
    validation blocks (the documented remedy) changes nothing.
  - **Cause:** the discovery rule breaks ties within 5 % by fewest terms, across libraries
    and smoothers (`select.py:842`, key at `select.py:879`). A degree-3 library with
    smoothing therefore wins with 6 terms.
  - **Related evidence:** this is the M6.5 finding behind E1, which is deferred.
    `objective="forecasting"` recovers everything.
- **U2. Weak form with default settings: a wrong but plausible model on clean Burgers data (ex. 6).**
  - **What happens:** the fit gives `-1.02 u u_x - 0.96 u²u_x + 1.24 u³u_x` with no u_xx term.
  - **Cause:** the default STLSQ ridge α = 0.05 is not scaled to the magnitude of the weak
    features.
  - **Docs gap:** `docs/pde.md:31-34` warns only that this case can return an *empty* model.
- **U3. Tuned delay models can diverge silently (ex. 4).**
  - **What happens:** with a cubic library and `lags="auto"`, all 34 held-out forecasts
    diverged, and the fit raised no warning.
  - **Cause:** delay tuning scores rollouts only at `DEFAULT_HORIZONS = (10, 25, 50)` steps
    (`select.py:49`, `:1224`), and nothing checks long rollouts or reports them in `summary()`.
  - **Related evidence:** E1's longer validation horizons address this.
- **U4. `all_pairs` and the pairing rule are undocumented (ex. 3).**
  - **What is missing:** the `simulate`/`forecast` docstrings (`model.py:1016`) and the
    guides omit it. When the number of initial states M equals the number of models, inputs
    are paired one to one rather than crossed (`_pairs`, `model.py:194`).
  - **Silent case:** a 100-model × 100-state call therefore pairs one to one where the user
    may have meant to cross, with no warning.

### P1: significant friction
- **U5. Forecast results are not arrays.** `Forecast` and `BatchForecast` (`simulate.py:31`,
  `:177`) have no `__array__`. `np.asarray(pred)` returns a 0-d object array, arithmetic
  raises a `TypeError`, and users must know to use `.x`.
- **U6. Delay-model forecast times are relative to the input window.** A 100-sample window
  starts at t = 1.00, while a 4-sample window of the same data starts at 0.04. `t=` is
  undocumented.
- **U7. Simulating large batches is slow by default.** The default is LSODA with
  rtol = atol = 1e-12 (`model.py:1014`); 2,000 runs took 14 s, against 1 s with
  `method="rk4"`. No doc mentions this.
- **U8. PDE models cannot be simulated, tuned or saved.**
  - **Workaround:** the user wrote a method-of-lines integrator by hand, which relied on
    undocumented single-snapshot calls.
  - **Strong form under noise:** no remedy is documented, and the spectral derivative is
    not recommended for periodic grids.
- **U9. Save and load are thin.**
  - **Docs:** neither function has a docstring.
  - **Library check:** `load(library=)` checks term *names* only (`io.py:135`), so a Custom
    library with different functions under the same names loads silently and changes the
    predictions. Confirmed.
  - **Custom-library failures:** saving a model with a Custom library succeeds, and the
    failure appears only at load time.
  - **Delay models:** they cannot be saved, and the error names the internal class
    `HistoryModel` (`io.py:49`).
- **U10. Delay models are limited.**
  - **Delay spacing:** there is no option for it, so 8 lags at dt = 0.01 span only 0.08
    time units.
  - **Search space:** the `"auto"` degree search covers only degrees 1–2, and its threshold
    grid cannot reach the configuration that worked.
- **U11. The selection report is hard to read.**
  - **Table:** it has no configuration columns.
  - **Delay path:** the report says `objective="forecasting"` (hard-coded,
    `select.py:1231`), and support changes at refit go unchecked there.
  - **Undocumented:** `threshold_units` has no explanation.
  - **Stale docs:** the `sindy.select` module docstring still shows the v1 call
    `tune=True, dt=` (`select.py:4`).
- **U12. No multi-trajectory guide.** The three modes appear only in `help(fit)`, whose
  "(B, T, D) array (PDE fields with grid=)" wording leaves unclear whether stacked ODE arrays
  work. They do.
- **U13. No coefficient lookup by equation and term.** Every comparison against known
  physics repeats the same index boilerplate.

### P2: polish
- **U14. Equation formatting.** Equations print as `+ -0.999 y`, and the constant term as
  `0.770 1` (`model.py:862-864`).
- **U15. README and guide content.** The README opens with research-repository status, and
  `docs/guide/variants.md` is mostly review history.
- **U16. Version mismatch.** `pyproject.toml` says 0.1.0.dev0, but `sindy.__version__` is
  0.3.0.dev0.
- **U17. Undeclared example dependency.** The examples need matplotlib, but no extra
  declares it.

## Recommended order
1. **Docs only, no behaviour change:**
   - U4 (`all_pairs` and the pairing rule);
   - the U2 warning text;
   - a U1 caution in the README and selection guide;
   - U6, U7 and the U9 docstrings;
   - a multi-trajectory section (U12);
   - U15–U17.
2. **Small code changes that keep the frozen benchmark outputs identical:**
   - `__array__` on forecast results (U5);
   - formatting (U14);
   - a function-level check in `load(library=)` (U9);
   - report labels and columns (U11);
   - a warning when a tuned model's long validation rollouts diverge (U3);
   - absolute times for delay forecasts (U6, which changes output times, so it needs a
     migration note).
3. **Scientific decisions for the user:**
   - E1 (U1, U3);
   - ridge scaling for the weak form (U2);
   - the delay search space and delay spacing (U10);
   - PDE simulation (U8).

These change results or scope, so each needs evidence first.

## Cost and limits
- **Tokens and time:** the evaluator agents used 292,314 tokens in total (92,742 + 95,762 +
  103,810); about 25 minutes elapsed. No money was spent and no GPU was used.
- **Limits:**
  - Each workflow had one evaluator and one system. U3 and U4's silent case rest on single
    observations or code reading.
  - The example 4 cubic variant was chosen on test data.
  - Runtimes are single measurements on a shared host.
