# M8f proposal: remaining usability and scientific-default work

Status: proposal only; nothing is implemented. The items are open findings from the first-time-user
evaluation (`docs/reviews/M8c_USABILITY_REPORT.md`) and the deferred E1 decision. Line counts are
estimates. "Re-freeze" means a versioned re-freeze of the affected frozen development baselines
(validation-selected and history). Benchmark outputs that are not affected must stay bit-identical,
and the re-run itself is local CPU only.

## Summary

| # | Item | User impact | Cost | Changes defaults or frozen outputs? |
|---|---|---|---|---|
| 1 | Coefficient lookup by equation and term | High (every comparison with known physics) | Small, ~40 lines | No |
| 2 | Save/load for delay and PDE models | Medium–high | Small–medium, ~120 lines | No (new file fields only) |
| 3 | Delay spacing `lag_step=` | Medium | Small, ~40 lines | No (default 1 = today) |
| 4 | PDE simulation (method of lines) | High for PDE users | Medium, ~200 lines | No (new method) |
| 5 | Tuning-default bundle (E1 and related) | High (autotune on noisy data) | Small code, medium verification | **Yes, needs a re-freeze** |
| 6 | Weak-form ridge scaling | High for weak-form users | Medium, plus a comparison study | **Yes, needs evidence first** |
| 7 | PDE tuning | Medium | Medium–high, ~250 lines | No (new capability) |

## 1. Coefficient lookup
- **Problem:** comparing with known equations repeats index boilerplate, such as finding the row
  of "x y" in `coefficients()`.
- **Proposal:** `model.coefficient("y", "x z")` returns one value, and
  `model.coefficients(as_dict=True)` returns `{equation: {term: value}}` with zeros omitted.
  Term names are those `equations()` prints. Unknown names raise an error that lists the valid
  ones.
- **Risk:** low; the API is additive.

## 2. Saving delay and PDE models
- **Problem:** `sindy.save` refuses delay models (fitted with `lags=`) and PDE models.
- **Proposal:**
  - for delay models, store `lags`, the window convention, and any `lag_step`;
  - for PDE models, store the grid, derivative settings and library parameters.
  - Reuse the existing library probe check on load.
- **Risk:** low. Old files keep loading; new files get a format-version bump.

## 3. Delay spacing
- **Problem:** 8 lags at dt = 0.01 cover only 0.08 time units, which is too short to embed slow
  dynamics.
- **Proposal:** `lag_step=k` uses samples t, t−kΔt, …. `lags="auto"` keeps searching the lag count
  only. Searching the spacing joins item 5, because it changes the search space.
- **Risk:** low with the default `lag_step=1`.

## 4. PDE simulation
- **Problem:** PDE models cannot be simulated, and users wrote their own method-of-lines code.
- **Proposal:** `model.simulate(u0, t)` for models fitted on a grid. It evaluates the library on
  each snapshot with the same derivative settings used for fitting (spectral on periodic grids)
  and integrates with SciPy's `solve_ivp`. Integrator failure is reported as for ODE models.
  Non-periodic boundaries raise a clear error rather than guessing.
- **Risk:** medium. This needs manufactured-solution and refinement tests, for example Burgers
  and heat against known solutions.

## 5. Tuning-default bundle (needs your decision)
One re-freeze covers all of these:
- **(a) E1, discovery criterion:** switch from derivative error to simulation error. Existing
  evidence: +0.138 support F1 (p = 0.0004). Today's rule does worse than no tuning on noisy data
  (finding U1), and `objective="forecasting"` already recovers the terms.
- **(b) Validation horizons:** (100, 250, 500) for forecasting tuning and `lags="auto"`, so tuned
  delay models are checked over longer rollouts (finding U3). This is conditional on the small
  check on a non-chaotic system that was proposed with E1.
- **(c) Delay search space:** library degrees 1–3, a threshold grid that reaches small thresholds,
  and optionally the lag spacing from item 3.
- **(d) Tuning report:** add configuration columns, label the objective correctly on the delay
  path, and check support changes at the final refit. These change the serialized report, which
  frozen adapters record.
- **Cost:** about 60 lines of code. The work is mostly verification: regenerate the selected and
  history baselines, confirm every other benchmark output is bit-identical, and review.
- **Risk:** this changes published behaviour, so it is versioned and documented. The current rule
  stays available as `criterion="derivative"`.

## 6. Weak-form ridge scaling (needs evidence first)
- **Problem:** with default settings, the weak form gives a wrong but plausible Burgers model
  (finding U2). The fixed ridge penalty α = 0.05 is not scaled to the size of the weak features.
  A warning exists today.
- **Proposal:** make α relative to the column norms for weak and PDE fits, as already happens with
  `normalize_columns`, or choose α by validation. Decide only after a preregistered comparison on
  development PDE cases. Default against relative α, measuring term recovery and coefficient error.
- **Risk:** medium; it changes PDE results. This needs your authorization for the comparison.

## 7. PDE tuning
- **Proposal:** `threshold="auto"` and `alpha="auto"` for PDE fits, using a held-out time block of
  the field. Splitting happens before differentiation, with no leakage across the boundary.
  Discovery scoring is by simulated field error once item 4 exists.
- **Cost:** about 250 lines. It depends on item 4 and benefits from item 6.

## Recommended order
1. **Phase A:** items 1–4. They add capability without changing defaults or frozen outputs.
   Verification: Full suite, negative controls, examples and tutorials, bitwise benchmark identity
   against M7, and independent review.
2. **Phase B:** item 5, the re-freeze bundle, after your decision on E1 and the small horizon
   check.
3. **Phase C:** item 6, if authorized, then item 7.

## Decisions needed from you
- **Phases:** may Phase A start once these tutorials are reviewed?
- **E1 bundle:** approve item 5 and the horizon check on a non-chaotic system that it needs?
- **Ridge comparison:** authorize the preregistered weak-form ridge comparison (item 6) on
  development data only?
