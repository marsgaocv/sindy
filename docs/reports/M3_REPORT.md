# End-of-M3 report (2026-12-27)

M3 is **verified** (independent review research/upstream/reviews/M3.md; D-0012). Branch `work/m0-m2`,
tag `checkpoint/m3-verified`. Nothing pushed. M4 not started.

## 1. Production architecture and public API
NumPy/SciPy only (`numpy>=2.0`, `scipy>=1.11`), float64, one implementation per operation, no backend layer.

| Module | Role |
|---|---|
| `_validate.py` | shapes (T, D), finiteness, dt/t (uniform grid only; irregular → DAT-03 error) |
| `differentiation.py` | Fornberg FD weights, `finite_difference`, `FiniteDifference`, `SmoothedFiniteDifference` |
| `libraries.py` | `Polynomial`, `Fourier`, `Custom`, `FunctionLibrary`, `+` concatenation; canonical terms |
| `optimizers.py` | `STLSQ` (cached Gram + certified Cholesky / SVD fallback), `SR3` (l0/l1/l2), `Lasso` (Gram-form CD); `SolverStatus` |
| `simulate.py` | guarded `solve_ivp` stepping loop + `rk4`; `Forecast`, `RolloutStatus` (NaN padding, never truncation) |
| `model.py` | `SINDy`, `fit()`, `FitStatus`, equations/print/summary, score, forecast, `ConvergenceWarning` |
| `io.py` | versioned JSON save/load (no silent substitution of unrestorable parts) |
| `compat/pysindy.py` | PySINDy-v2.1.0-shaped layer (D×P coefficients, upstream names/print/simulate semantics) |

```python
import sindy
model = sindy.SINDy(sindy.Polynomial(2), sindy.STLSQ(threshold=0.05),
                    sindy.FiniteDifference(order=4)).fit(x, dt=0.01, feature_names=["x", "y"])
model.print(); model.coefficients; model.summary()
f = model.forecast([0.5, -1.0], steps=500)          # f.states, f.status.ok, f.status.t_last_valid
sindy.save(model, "m.json"); sindy.load("m.json")
from sindy.compat import pysindy as ps                # legacy code: ps.SINDy().fit(x, t=dt).print()
```

## 2. Evidence summary
- Tests: 333 package tests; `./h ci` green; 63/63 M3 matrix targets have cap-marked tests.
- Clean install (results/install_gate/20261227T113158Z, commit 230bf97): wheel into a venv with only
  numpy+scipy; no other package loaded; quickstart OK; upstream `tutorial_1` stdout byte-identical to PySINDy 2.1.0.
- Upstream replay (results/replay/20261227-033204): 671 tests; 98 unchanged passes (from 28 at first run),
  0 collection errors; "only M3/compat" subset 158: 90 pass, 59 fail (13 LIB-04 tensoring → M4; ~40 sklearn
  class identity → Q-04; 2 upstream internals). Negative control: ×1.01 coefficient scaling is not detected by
  the upstream suite.
- `examples/1_feature_overview` cell replay: 27 identical, 7 differ (6 guarded by optional cvxpy/Gurobi absent
  in the candidate env; 1 verbose printing → OPT-11 warning), 25 explicit NotImplementedError naming the capability
  or cascades of them.

## 3. Differential comparison (matched algorithms, LSODA 1e-10, float64)
Final run R20261227-033152-…-57de vs reference R20261227-023628-…-70d4, 252 cases (9 systems × 7 presets ×
2 noise × 2 seeds): supports identical in all; coefficients within 1e-6 rel / 1e-9 abs in all; 207 agree; 45
differ only in forecasts and were adjudicated (each side vs DOP853 1e-13): all within 2× the integrators' own
error → numerical ambiguity, not implementation difference. Accuracy (recovery, coefficient error, forecast NRMSE)
is identical per system and preset. Median fit speedup 4.6× (STLSQ 4.3–6.1×, SR3 2.5×, Lasso 1.35×).
See results/reports/m3_per_system.md.

Class 1 (implementation): Gram caching in STLSQ, Gram-form Lasso CD, guarded integration, validation.
Class 2 (numerical method): SVD/certified-Cholesky instead of sklearn Cholesky ridge (equal at α=0.05;
SVD up to 1e5× more accurate at small α — results/reports/m3_numerics_class2.json); Fornberg FD weights
(≤10 eps vs upstream Vandermonde up to 3450 eps at order 12).

## 4. Complexity (matched functionality, same counting rules)
Upstream v2.1.0 matched code 1703 SLOC, cc_sum 424 (+613 SLOC AxesArray infrastructure). sindy core 1329 SLOC,
cc_sum 532, cc_max 16; compat 383 SLOC. Our core also contains functionality upstream delegates: Lasso CD
(sklearn), the guarded integrator (solve_ivp), JSON io (pickle), diagnostics.

## 5. Upstream defects
Registry research/upstream/bugs: 86 entries (79 confirmed, 1 disputed, 5 hypotheses, 1 not reproduced); 49
independently re-verified (29 verified, 19 with corrections, 1 disputed). All 34 confirmed M3-scope entries have
a package regression test (29) or a stated n/a reason (5). Our own package initially shared three defect classes
(BUG-0023, 0026, 0043) — fixed.

## 6. Decisions requested from the user
- D-0011: CONTRACTS v0.3 clarification of C5 (certified-well-conditioned Gram/Cholesky blocks admitted).
- M4 authorization and scope.
- Q-02..Q-14 (recommendations unchanged from FEATURE_MATRIX §17, with M3 evidence noted in the chat report).
