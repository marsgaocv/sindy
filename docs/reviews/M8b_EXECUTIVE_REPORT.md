# M8b executive report: API v2 design

**Date:** 2026-12-29. **Status:** design only; nothing implemented, nothing pushed.
**Full design:** `docs/reviews/M8b_API_V2_FINAL.md` (API reference, 14 workflows, review record,
v1 mapping, architecture, line-count budget, verification gates, phase plan).

## What v2 looks like

```python
import sindy
model = sindy.fit(X, t)                          # continuous; discrete=True or lags=4 for maps / delay models
print(model)                                     # x0' = -10.000 x0 + 10.000 x1 ...
model.coefficients()                             # Ξ, (terms × equations)
model(X)                                         # evaluate the learned dynamics
model.simulate(x0, t)                            # from an initial condition, row 0 = x0
model.forecast(steps=100)                        # continue the training trajectories
model.forecast(X_new, steps=100)                 # continue new observations, no refit
sindy.fit(X, t, optimizer=sindy.STLSQ(threshold="auto"))       # tune one setting
sindy.fit(X, t, autotune=True, objective="forecasting")        # tune what you did not set
```

## Important changes

1. **One model type, one fitting function, one result type.** `SINDy`, `sindy.fit` and `Trajectory`
   replace three model classes (`SINDy`, `DiscreteSINDy`, `HistoryModel`), five result classes and
   four fit signatures. Top level: 50 → 20 names.
2. **Clear verbs.** `model(x)` evaluates, `simulate` runs from an initial condition, `forecast`
   continues observations from their last raw sample (the M6c protocol). Context forecasting is
   `sindy.fit(context, t).forecast(steps)`; `sindy.forecast` is gone.
3. **Tuning lives on the setting.** Any tunable setting is a value, `"auto"` or a list of
   candidates. `autotune=True` tunes every tunable setting of the components you did not pass;
   anything you pass is never changed. The search spaces and their order reproduce v1's pool, so
   frozen results stay reproducible.
4. **Multi-trajectory.** The three modes stay. A single input broadcasts over per-trajectory models,
   and `all_pairs=True` gives every model × every input. Note: `all_pairs` is new; it did not exist
   in v1.
5. **No silent behaviour.** Inapplicable settings raise, failures are per-member status, a
   discrete model refuses data at a different step, and the PDE default library bug (D1) is fixed.
6. **Architecture.**
   - Model kinds are three small functions, not subclasses; one input layer; one tuning pipeline.
   - No import cycles (v1 has four).
   - No function above complexity 25 (v1 maximum: 82).
   - Every numerical safeguard is kept.

## Line count

The native core goes from 5,246 to about **4,600–5,100 SLOC** (central ≈ 4,850). The independent
estimate is 4,600–5,000. PySINDy compatibility (≈ 1,150–1,300) is counted separately. The target is
met at the central estimate but without much margin. Phase 3 ends with a measured gate at 5,000,
with named fallback reductions that never touch the safeguards. Nothing is dropped: every v1
capability is mapped. The one exception is v1's per-member model index array, which is replaced by
`all_pairs` and `model[i]`.

## How the design was checked

- **Walk-throughs:** I worked through 14 end-to-end workflows as a first-time scientist, a
  dynamical-systems researcher, a forecasting researcher and a package maintainer.
- **Independent review:** two reviewers checked the draft against the code (≈ 287k tokens, $0).
- **Their findings:** two blockers. Per-trajectory tuning could produce members with different term
  sets, and the first `"auto"` definition could not reproduce the frozen benchmark pool. They also
  found several major issues: the input alignment in `forecast`, ambiguous shapes, a misdescribed
  validation split, and unlisted v1 losses (cubic interpolation, the fast `rhs`, `stop=`).
- **Status:** all findings are resolved in the final design (§5.5 lists each one).

## Decisions I made (routine)

Naming, signatures, module layout, search spaces, shape rules, broadcasting, tuning precedence, and
where compatibility lives (in-tree, counted separately). All 16 are listed in §11.1. Two differ
from the reviewers' preference and are flagged there: `coefficients()` stays a method, as in your
M8b example, and default state names stay `x0, x1, …`.

## Decisions for you

1. **E1: evidence-based tuning defaults.** Discovery tuning would use the simulation-error
   criterion, and forecasting / `lags="auto"` would use horizons 100/250/500 (M6.5: +0.138 F1,
   p = 0.0004; the v1 discovery rule is worse than no tuning under noise). It needs a small
   versioned re-freeze of the "selected" and history baselines. **Recommend: approve**; the
   history-horizon part depends on a small non-chaotic check.
2. **E2: replace the frozen v1 API with a versioned v2 freeze.** v1 names keep working with
   warnings for one release. Two changes cannot be aliased: `model.forecast(x0, steps)` now
   continues observations (use `simulate`), and `coefficients`/`support` become methods.
   **Recommend: approve.**
3. **E3: authorization to implement** phases 0–3 (plus 3b if over budget, and 4 if E1 is approved).
   Each ends with an identity gate and independent review; local commits only. **Recommend:
   approve.**
