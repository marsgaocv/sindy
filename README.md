# sindy (research repository)

Status: **M3** — first production package `sindy` (NumPy/SciPy, float64; ODE path). M4+ not started.
Governing plan: `MASTER_PLAN.md`. Agent rules: `AGENTS.md`. Milestone ledger: `research/PROGRESS.md`.

## Package quick start
Install: `pip install .` (dependencies: numpy>=2.0, scipy>=1.11 only). Full example:
`examples/quickstart.py`.

```python
import sindy
model = sindy.SINDy(library=sindy.Polynomial(degree=2),
                    optimizer=sindy.STLSQ(threshold=0.05),
                    differentiation=sindy.FiniteDifference(order=4)).fit(x, dt=0.01, feature_names=["x", "y"])
model.print()                 # (x)' = -0.100 x +  2.000 y ...
model.coefficients            # (P, D) array; model.terms / model.term_names label the rows
print(model.summary())        # solver state, rank/cond per target, rows dropped, smoothing
f = model.forecast([0.5, -1.0], steps=500)   # Forecast(t, states, status); failure → NaN rows + status
sindy.save(model, "m.json"); m2 = sindy.load("m.json")
```
Other building blocks: `Fourier`, `Custom`, `lib1 + lib2`; `SR3` (l0/l1/l2), `Lasso`;
`SmoothedFiniteDifference`; `simulate(rhs, x0, t, method=...)`. Unsupported features raise an error
naming their FEATURE_MATRIX capability ID. A PySINDy-v2.1.0-shaped layer is in `sindy.compat.pysindy`.

## Runner (plan §3 runner contract → actual commands)
`./h` runs `python -m harness` inside the `sindy-dev` conda env.

| Plan command | Actual |
|---|---|
| `python -m harness doctor` | `./h doctor [--write-locks]` — env probes with module provenance, lock drift, GPUs, sandbox, journal validation |
| `python -m harness status` | `./h status` — ledger, runs (flags `stale`/`interrupted`), NEXT.md |
| `python -m harness test --suite quick` | `./h test --suite quick\|standard\|full` |
| `python -m harness bench --protocol P --adapter A` | `./h bench --protocol experiments/X.yaml --adapter A` (adapters: `harness/adapters.yaml`) |
| `python -m harness compare --base B --candidate C` | `./h compare --base B --candidate C` |
| `python -m harness resume --run R` | `./h resume --run R`; unresumable runs: `./h abandon --run R --reason ...` |
| `python -m harness report --run R` | `./h report --run R` |
| (CI) | `./h ci` = `./h validate` + quick tests |

Exit codes for `bench`/`resume`: 0 all cases completed, 1 some failed, 2 rejected config, 3 interrupted.
See `docs/reproducibility.md` for environments and recovery.
