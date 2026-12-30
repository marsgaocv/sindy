# M8b implementation report: API v2

Status: implemented and verified (independent review, round 4, at 184ea701a; post-verification
nit commit d05c72684). Local commits on `rsi/continuous`; nothing pushed. Decision D-0039; review
record research/upstream/reviews/M8b-impl.md; migration guide docs/MIGRATION_v2.md; contracts
v0.6 (docs/contracts/CONTRACTS-v0.md); snapshot docs/contracts/API_v2.json.

## 1. Final API

Top level (20 names + 3 submodules): `fit, save, load, SINDy, Polynomial, Fourier, Custom,
PDELibrary, WeakPDELibrary, STLSQ, SR3, ConstrainedSR3, Lasso, Ensemble, FiniteDifference,
SmoothedFiniteDifference, SavitzkyGolay, Grid, NotFittedError, ConvergenceWarning`; `sindy.select`,
`sindy.forecasting`, `sindy.pde`. The other 30 v1 names still import, with a FutureWarning naming
the new home.

```python
model = sindy.fit(X, t)                  # t: a step or the sample times; list of trajectories ok
print(model)                             # x0' = -0.250 x0 + 2.000 x1 ...
model.coefficients(); model.support(); model.term_names; model.summary()
model(X)                                 # learned right-hand side (dx/dt, or x[k+1])
model.simulate(x0, t)                    # from initial state(s); row 0 is x0
model.forecast(steps=100)                # continue the fitted trajectories (raw last row)
model.forecast(X_new, steps=100, t=...)  # continue new observations; no refit

sindy.fit(X, discrete=True)              # x[k+1] = f(x[k])
sindy.fit(y, t, lags=4)                  # delay model from partial observations
sindy.fit(X, t, optimizer=sindy.STLSQ(threshold="auto"))       # tune one setting
sindy.fit(X, t, library=sindy.Polynomial(degree=[1, 2, 3]))     # or from a list
sindy.fit(X, t, autotune=True, objective="forecasting")         # tune what you did not set
m = sindy.fit(Xs, t, mode="independent"); m[i]; len(m)
m.simulate(x0s, t, all_pairs=True)       # every member on every initial state: (B, M, K, D)
sindy.fit(X2, t2, **model.settings)      # refit the same configuration
```

## 2. Before / after

| Task | v1 | v2 |
|---|---|---|
| Fit | `sindy.fit(X, dt=0.01, feature_names=["x","y"])` | `sindy.fit(X, 0.01, state_names=["x","y"])` |
| Equations | `model.print()` → `(x0)' = …` | `print(model)` → `x0' = …` |
| Coefficients | `model.coefficients` | `model.coefficients()` |
| Evaluate f | `model.predict_derivative(X)` | `model(X)` |
| From x0 | `model.forecast(x0, steps=N)` (N future rows) | `model.simulate(x0, steps=N)` (N + 1 rows, row 0 = x0) |
| Continue data | `sindy.forecast(context, horizon=H, dt=dt)` | `sindy.fit(context, dt).forecast(steps=H)` |
| Discrete | `sindy.DiscreteSINDy().fit(X)` | `sindy.fit(X, discrete=True)` |
| Delays | `sindy.HistoryModel(4).fit(y, dt=dt)` | `sindy.fit(y, dt, lags=4)` |
| Tune | `sindy.fit(X, dt=dt, tune=True)` | `sindy.fit(X, dt, autotune=True)` or `STLSQ(threshold="auto")` |
| Member i | `model.forecast(x0, trajectory=[i])` | `model[i].simulate(x0, t)` |
| All pairs | not available | `model.simulate(x0s, t, all_pairs=True)` |

## 3. Functionality and defects

- Implemented: unified `fit` (continuous, discrete, delay; `t` as step or times; ragged
  trajectories); `model(x)`; `simulate`; `forecast` (fitted or new data, controls with steps + 1
  rows); `"auto"`/lists for STLSQ threshold/alpha, SR3/ConstrainedSR3 lam, Lasso alpha,
  Polynomial degree, SFD window, differentiation, lags, library; `autotune=True`;
  `sindy.select.Options`; broadcasting and `all_pairs` for the three trajectory modes; `model[i]`;
  `settings`; trajectory ends saved by `sindy.save`.
- Defects: D1 (grid → PDELibrary), D2 (`+` type check), D3–D5 (variants guide), D6 (`sindy.simulate`
  is the module), D7–D9 (dead code), D10 (exclusions text), D11 (`SolverStatus.duality_gap`), D12
  (README), D13 (messages): all fixed.
- Docs: README, 4 guides, PDE page, exclusions (regenerated from fixed sources), 10 tutorials, 2
  examples, migration guide. Every README/guide block runs (tests/docs/test_doc_blocks.py); all
  tutorials and examples run with `-W error::FutureWarning`.
- Numerical algorithms and defaults unchanged; E1 not applied.

## 4. Correctness

- Identity gate: v2 adapter copies on the frozen M7 v2 cases, 4540/4540 bitwise identical
  (25,680 arrays; only timing keys differ inside one JSON blob, ignored by design), at 184ea701a.
- Reviewer differential checks: untuned and tuned fits bitwise equal to `checkpoint/m7-frozen` on
  19 keys; context forecasts bitwise (discrete, delay); `Options(refit="all")` reproduces v1 tuned
  context forecasts to 2.5e-12.
- Full suite 1157 passed, 1 skipped (sklearn not installed); CI PASS (validate 0 problems,
  quick 1081 passed); negative controls M4 14/14 oracles, M5 28/28 defects, M6 all detected.
- tests/sindy/test_api_v2.py: 39 tests; 25 of 26 reviewer mutations killed (one equivalent).
- Review: 4 rounds (R1: 2 majors; R2: 1 major; R3: 2 majors; R4: verified, 2 nits fixed after).

## 5. SLOC and complexity (sindy-bench/tools/complexity_report.py)

| | M7 | M8b |
|---|---|---|
| core SLOC | 5,243 | 6,002 (+759) |
| compat SLOC | 1,231 | 1,231 |
| core functions | 439 | 502 |
| core cc mean / max | 5.24 / 82 | 5.45 / 82 |
| core functions cc > 10 | 51 | 65 |
| core exact duplication | 2.37 % | 2.06 % |

Growth: model.py +367 (v2 methods, broadcasting, `fit`), _auto.py +209 (tuning translation),
forecasting.py +100, _tunable.py +30, __init__ +23; _validate −23. The minimal-change scope keeps
the v1 engine, so this is above the 4,000–5,000 design target (not required in this round).

## 6. Performance (m8a_paired_perf.py, 5 paired rounds, core 70)

- vs M7 (checkpoint/m7-frozen): no case slower; 10 of 27 significantly faster (derivative 0.295,
  library build 0.83, predict 0.80, fit 0.90, tuning grid 0.85, systems B4/B16 0.89/0.88).
  These gains come from M8a A5, already in the parent.
- vs parent (dd1cd203b): 26 of 27 cases neutral (medians 0.96–1.06). pde_grid_X64 flagged slower
  (median 1.075); a focused 15-round follow-up gave ratios 0.73–1.45, median 1.045, not slower:
  the same per-process bimodality seen for pde_grid_X128 in M8a (exploratory, not preregistered).
- Peak RSS ≈ 82 MB; per-case deltas within −3.6 / +1.8 MB.

## 7. Cost and time

- Elapsed: 14:31 → 18:25 (≈ 3 h 55 min), including about 1 h of benchmark reruns caused by F-0025,
  F-0026 and superseded commits.
- Subagent tokens: docs 157,026; tutorials 106,335; reviewer per-round reports 151,431 / 192,946 /
  211,956 / 224,886 (781,219 if additive; ~225k if cumulative). Lead session tokens: not visible
  here (`/usage`). Money: $0; local CPU only; no GPU.

## 8. Remaining limitations

- Tuning: `mode="shared"` only; discrete/delay tuning on one trajectory; no PDE tuning; autotune
  does not tune `lags` unless `lags="auto"`.
- DirectForecaster keeps its v1 signature (`fit(dt=, feature_names=)`, dict `coefficients`).
- `model.forecast(X0)` with an (M, D) batch of initial states is now read as one trajectory
  (documented; cannot be detected).
- v2 `forecast` differs from v1 `sindy.forecast` by ~1e-12 (LSODA on the absolute time grid).
- Delay models, DirectForecaster, baselines, PDE models and `model.selection` are not serialized.
- The v2 adapter registry entries are not committed (harness/adapters.yaml is frozen); the patch
  is kept in results/m8b/identity/final/.
- Core SLOC 6,002, above the design's 4,000–5,000 (deferred by the revised scope).
- Process failures F-0025 and F-0026 recorded; F1 still unmerged; E1 still open.
