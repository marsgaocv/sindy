# M8f report: usability features and tuning/PDE evaluations

Branch `rsi/continuous`, local only (not pushed). Decision record D-0045. No scientific default was
changed and no benchmark output was re-frozen.

## 1. Phase A: implemented features

| Feature | Usage |
|---|---|
| Coefficient lookup by name | `model.coefficient("y", "x z")`, `model.coefficients(as_dict=True)` → `{equation: {term: value}}` |
| Delay spacing | `sindy.fit(x, dt, lags=4, lag_step=5)` uses y_k, y_{k-5}, y_{k-10}, y_{k-15}; `model.window_rows` = 16 |
| PDE simulation | `model.simulate(u0, t)` or `simulate(u0, steps=200)` on a periodic grid (method of lines); weak-form models integrate the identified strong-form equation |
| Saving delay and PDE models | `sindy.save(model, path)` / `sindy.load(path)` (format 3); ordinary models still write format 2 |
| Readable tuning table | `print(model.summary())` shows the chosen and the best candidate with one column per varying setting |

- Defaults unchanged: `lag_step=1` and ODE simulation are bitwise identical to the previous package.
- Unknown names raise a ValueError that lists the valid ones; PDE simulation reports integrator
  failure through the same status as ODE models.
- Docs updated: README, forecasting, saving and PDE guides; the Burgers tutorial now uses
  `model.simulate` (same printed numbers); limitation notes in tutorials 04 and 07.
- Not done: PDE forecasting and tuning, non-periodic PDE boundaries, saving `DirectForecaster`,
  baselines and `model.selection`.

## 2. Verification

| Check | Result |
|---|---|
| Frozen M7 benchmark identity (default / selected / history) | 2180 / 2180 / 180 cases bitwise identical (at 48579307db; `src/` unchanged since) |
| Full suite (5ffc0b6bd1) | 1246 passed, 1 skipped (sklearn not installed) |
| Doc tests (README and guides) | 19 passed |
| M6 negative controls | 18 / 18 detected, specificity OK |
| Independent review | Round 1 not verified (1 major); round 2 verified |
| Timing vs previous head and vs M7 | No slowdown flagged (§5) |

Problems found and fixed during verification:
- **Unjustified cross-platform tolerance (review M-1).** The new `lag_step` reference test failed
  under other BLAS kernels. Replaced by a measured criterion (worst case 5.4e-10 of channel scale,
  bound 1e-8) with a negative control; recorded in research/m8d/CI_NUMERICS_DIAGNOSIS.md.
- **A negative control lost its anchor.** `lag_step` rewrote the delay-window line, so the M6
  control `delay-window-lag-order` no longer applied. Re-anchored to the same defect; the same 5
  oracles detect it.
- **The RSI dry run broke.** My M-1 fix made a Quick-suite test import `tests/bench`, which RSI
  trial trees do not ship. The import is now lazy, inside the Standard-suite tests only.
- **Disk full (F-0027).** Verification was interrupted and redone from clean commits.

## 3. Phase B: tuning improvements (preregistered m8f-B-v1, 1,620 cases, seeds 6301–6330)

| Proposal | Result | Recommendation |
|---|---|---|
| Rollout (simulation-error) criterion for discovery tuning | Support F1 0.511 → 0.743 (+0.232, 95 % CI [0.217, 0.245], p 7e-4); exact recovery +0.14; all guards pass | Adopt (this is E1) |
| Horizons (100, 250, 500) for continuous forecasting tuning | Forecast error −49 % chaotic, −43 % non-chaotic; about +9.5 s per fit | Adopt |
| Same horizons for delay `lags="auto"` | −48 % chaotic, divergence −9 pp; but +5.3 % (oscillator) and +7.4 % (Van der Pol) worse on noisy data | Adopt only with a guard, or keep opt-in |
| Wider delay search | +6 % / +7 % worse (not significant) at 2–3× the time | Do not adopt |
| Tuning report | The long-rollout warning fired in 12.9 % of fits and predicted poor forecasts | Add objective and horizon labels and a versioned schema at the re-freeze |

- Also found: on x-only views, today's delay autotune (relative error 0.98) is worse than a linear
  AR(8) baseline (0.36).

## 4. Phase C: weak-form ridge scaling (preregistered, 2,400 cases, seeds 6401–6430)

| Arm | Exact recovery | vs default |
|---|---|---|
| Default α = 0.05 | 58.6 % | — |
| α relative to column scale | 38.5 % | −20.2 pp |
| Column normalization | 17.1 % | −41.5 pp |
| α chosen on a held-out time block | 65.3 % | +6.7 pp |
| α = 1e-5 | 69.6 % | +11.0 pp |
| α = 0 | 78.9 % | +20.3 pp, but −17.3 pp on the heat equation (guard fails) |

- Caveat: every arm thresholds at half the smallest true coefficient (truth-based), so these
  numbers measure the ridge effect, not a usable end-to-end default.
- Recommendation: keep α = 0.05; offer held-out α as an opt-in (`alpha="auto"`); no relative α;
  study α = 0 with a units-free threshold before changing anything.

## 5. Code size and timing

| | Before M8f (af9649b317) | After (5ffc0b6bd1) |
|---|---|---|
| Shipped SLOC (core + compat) | 7,411 | 7,679 (+268) |
| Functions | 650 | 668 |
| Functions with cyclomatic complexity > 10 | 81 | 87 |
| Max cyclomatic complexity | 84 | 84 |

Timing (`m8a_paired_perf.py`, 5 paired rounds, timed process pinned to core 70; host load 10.7 at
start, 4.3 at end; results/m8f/perf/):
- **vs the previous head (af9649b317):** no case is flagged slower by the preregistered rule; 26 of
  27 medians lie within 0.88–1.05. `library_build` has median 1.17, but its rounds range from 0.94
  to 1.80 with no consistent direction (busy host at the start); M8f did not change that code path.
  Peak memory changes are under 5 MB.
- **vs frozen M7 (a089e5cd):** no case slower; derivative 0.38 (2.6× faster), library build 0.81,
  solve 0.68, most fits 0.88–0.93, the speedups from M8a's A5. `pde_grid_X64` has median 1.38, but
  only rounds 1–3 were slow (1.38) and rounds 4–5 were faster (0.89): the per-process speed modes
  diagnosed in the M8a follow-up, not a code effect.

## 6. Cost

| Work | Tokens | Local compute |
|---|---|---|
| Phase A agent | 311k | — |
| Phase B agent | 225k | 7.0 CPU-h (27 min wall) |
| Phase C agent | 191k | 2.7 CPU-h |
| Review + re-review | 138k + 96k | — |
| Lead verification | — | identity gate ~1 h, Full suite 2 × 19 min, timing 40 min |

No money spent, no GPU, no sealed data, no RSI-I trials. My own session's usage is visible with
`/usage`.

## 7. Recommendations for scientific defaults (decisions for the user)
1. **E1 bundle, one versioned re-freeze of the "selected" and history baselines:** rollout
   criterion for discovery tuning; horizons (100, 250, 500) for continuous forecasting tuning;
   tuning report labels and a versioned schema. Recommend approving.
2. **Delay `lags="auto"` horizons:** gain on chaotic data, small loss on noisy non-chaotic data.
   Recommend a guard (fall back to the short horizon when long rollouts are unstable on validation)
   evaluated in the same re-freeze, or keep it opt-in.
3. **Weak-form α:** keep 0.05 now; add `alpha="auto"` as an opt-in; authorize a units-free
   threshold study before considering α = 0.
4. **Wider delay search:** reject.
