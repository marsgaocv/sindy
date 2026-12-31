# M8f Phase A — independent review record

Reviewer: fresh general-purpose agent (claude-opus-5-5), read-only, at merge 5dd4b4a4cc. Round 1 text recovered verbatim from the reviewer transcript after the disk-full incident (F-0027); it had not been written to this file before.

## Round 1 (at 5dd4b4a4cc)

## Verdict: not verified (one major finding; the features themselves work)

The four features and the tuning table behave as claimed. Defaults are bitwise unchanged on the reference host. The one problem is the test's cross-platform branch, described next.

## Major

**M-1. `tests/sindy/test_m8f_lag_step.py:41-59` (`test_default_reproduces_the_previous_package`): the off-reference branch fails on non-reference BLAS kernels, and its tolerance has no basis.**
- **Evidence.** I ran the test with `OPENBLAS_CORETYPE=Haswell` and with `Sandybridge`. `is_reference()` is False in both, so the cross-platform branch runs, and both runs fail on `delay_forecast`:
  - Haswell: 12/400 elements outside tolerance, max relative 1.97e-8, max absolute 5.9e-11.
  - Sandybridge: 10/400 elements, max relative 1.42e-8.
- **Other keys are near or over the bound too.**
  - `auto_forecast`: relative up to 6e-8.
  - `auto_report`: rollout scores sit at the noise floor (about 3e-12 to 8e-12) and differ by 3–20 % relative. The absolute difference is 1.6e-12 on Sandybridge, which is above the `abs=1e-12` floor at line 35.
- **Why the criterion is wrong.**
  - An elementwise relative tolerance breaks near zero crossings of the forecasts.
  - A relative comparison is meaningless for noise-floor scores.
  - The comment "not chaotic, so ulp-level differences stay many orders below" was never measured. 200-step delay rollouts amplify coefficient differences of about 1e-13 to about 6e-11.
  - It does not match `research/m8d/CI_NUMERICS_DIAGNOSIS.md`. That document uses a channel-scale criterion of 1e-12 with measured platform differences, and uses a 1+1e-9 scaling as the negative control that must be rejected. Here 1e-9 is the pass bound.
- **Mitigation.** CI runs `./h ci --suite quick`, and this test is marked `standard`, so GitHub Actions is not affected. It does break the standard suite on any non-reference machine, and the user's M8d rule requires every cross-platform tolerance to be justified and reviewed.
- **Fix.**
  - Compare arrays with `numerics.assert_close_to_scale` at a measured, documented rtol. The emulated maximum is about 1e-10 of channel scale, so for example 1e-9 to scale.
  - Compare report fields as follows: discrete fields (chosen index, lags, pool, n_terms) exactly; thresholds and grids to scale; rollout and one-step scores with an absolute floor tied to the data scale (for example 1e-10).
  - Record the measured Haswell and Sandybridge differences in the diagnosis document, with a negative control (perturbed reference fails).
  - A glibc-2.43 measurement is still needed; the libm differences could not be emulated here.

## Minor
- **m-1.** A pool built with `lags="auto", lag_step=s` contains L=1 candidates labelled `"1 (step s)"` in the table and in `_short`, and those configurations record `lag_step`. Yet `fit(lags=1, lag_step=2)` is refused. This is cosmetic and slightly inconsistent; suggest leaving `lag_step` off L=1 candidates, or at least out of their labels.
- **m-2.** `src/sindy/io.py:26` writes format version 3 for every model, including plain ODE models. Their content is version 2 plus `"pde": null`. ODE files saved now cannot be read by the previous package release. Acceptable, but either document it in `saving.md` or write version 2 when there is no delay or PDE content.
- **m-3.** The PDE probe evaluates `library.strong`. A `WeakPDELibrary` that differs only in weak-form settings (`n_windows`, window size) is therefore accepted by `load(library=)`. Predictions and simulation are identical, so this is harmless, but it is not stated.
- **m-4.** The PDE default `atol=1e-8` is absolute. Fields of very small magnitude are then integrated loosely. Worth one sentence in `docs/pde.md`.
- **m-5. Duplication.**
  - `select.py:1339` has a `span` lambda that duplicates `forecasting._window_rows`.
  - `io.py` repeats `hasattr(lib, "transform_field") or hasattr(lib, "weak_rows")` three times instead of calling `pde._is_pde_library`.
  - `fit()` re-implements the positive-integer check that `_positive_int` already does.
  - All small.
- **m-6.** The `docs/EXCLUSIONS.md` rows contain "M8f:". That is internal wording, though the file is developer-facing. User-facing docs, docstrings and notebooks are clean.

## Checked and OK
- **Reference file provenance.** I exported the af9649b317 `src` with `git archive` and ran `m8f_reference_gen.py` against it. All 14 arrays and both JSON reports are identical to the committed `m8f_reference.npz`.
- **ODE defaults.** The None sentinels resolve to LSODA, 1e-12, 1e-12. `ode_simulate`, `ode_simulate_rk45` and `ode_forecast` are bitwise equal, including under both forced BLAS kernels. No internal caller depends on the old literal defaults.
- **Selection report.** `as_dict()`, warnings and checks are unchanged (the reports in the reference test match exactly). The candidate table only changes `summary_lines()`, and no sindy-bench code reads summary text.
- **Coefficient lookup.**
  - `coefficient` accepts a state name or the printed left-hand side (`y'`, `x0[k+1]`); spacing in term names is normalized.
  - Errors: unknown or duplicate names raise a ValueError listing the valid names; a non-string name raises TypeError; per-trajectory models say to use `model[i]`.
  - `coefficients(as_dict=True)` returns the nonzero coefficients; delay and PDE models are covered.
- **lag_step.**
  - Windows, `window_rows`, `_inputs_of`, rollout buffer shifting, the pairing of controls with windows, forecast times (including absolute times and discrete time), tuning purge and horizons, and `_long_rollout_check` all use `window_rows` consistently.
  - With `lag_step=1` every code path reduces to the old one.
  - Settings, repr and summary are unchanged for s=1.
- **Saving delay models.** Round trips are bitwise for forecast, simulate, `__call__`, summary, equations, repr and settings. Covered: lag_step, controls, several trajectories, discrete time, and tuned models. A document with a tampered lag_step is refused. `selection` is None after loading, as documented.
- **Saving PDE models.** Round trips are bitwise for a strong-form model, a weak-form model and a 2-D grid. Version 2 files written by the old source load and forecast bitwise. A document from the new code differs from the old one only by the `pde` key. The probe refuses a library with a different derivative method, and the term check refuses a different derivative order.
- **PDE simulation.**
  - Results match the exact solutions: 1-D heat error 5.7e-5 at the defaults, 2-D error 2.5e-6.
  - `steps=` reproduces `t`, and a single-channel (X,) initial field is accepted.
  - A non-periodic grid is refused, except for a library without spatial derivatives (pointwise).
  - Divergence is reported in the status with NaN rows. An unfitted model raises NotFittedError.
  - Weak-form models are simulated through their strong form, and the test asserts equality with that strong form.
- **PDE defaults.** RK45, 1e-6, 1e-8 are sensible for the method of lines: LSODA at 1e-12 builds dense Jacobians and is slow. They are documented in the docstring, `docs/pde.md`, the forecasting guide and contract C5.
- **New tests.** Their claims hold and the negative controls work: a wrong diffusion coefficient is detected, consecutive lags cannot reproduce the y[k-4] recurrence, a wrongly scaled coefficient is detected, and the probe refusals fire. The other 39 m8f tests also pass under the Sandybridge kernel.
- **Rewritten old tests** (`test_api_v2`, `test_m5b_model`, `test_m6_review_fixes`, `test_m8d_usability`). Only assertions about refusals that no longer exist were replaced, each with an assertion on the new behaviour (shape check, round trip, DirectForecaster still refused). Nothing was weakened beyond that.
- **Test run on the reference host.** The targeted tests (the m8f tests plus the four rewritten files) give 126 passed.
- **Docs, contracts and tutorials.** Contracts are amended with a v0.8 section and a changelog entry. API_v2.json is updated. The guides, `docs/pde.md`, the README and the tutorials 04, 06 and 07 match the behaviour, and the Burgers example now asserts `sim.ok`.
- **FEATURE_MATRIX.** No row says PDE simulate/save or delay saving is unsupported. PDE-07, PR-09 and PR-17 still describe correctly what they cover, and the M5 status note does not contradict the new features. Nothing misstates capabilities.

## Files
- /home/mars/sindy/tests/sindy/test_m8f_lag_step.py (M-1)
- /home/mars/sindy/src/sindy/select.py, /home/mars/sindy/src/sindy/io.py (m-1, m-2, m-5)
- /home/mars/sindy/docs/pde.md (m-4)
- My probe scripts are in /tmp/claude-1038/s/872701439633/scratchpad/ (p1–p5, cmp.py; the reference rebuilt from the old source is ref_old.npz). No repository files were changed.

## Lead response

- M-1 fixed in 7868819129: channel-scale criterion CROSS_RTOL = 1e-8 (measured Haswell 3.3e-10, Sandybridge 5.4e-10), report floats within 1e-8·|ref| + 1e-10, discrete fields exact, negative control with a 1e-7 perturbation. In 5ffc0b6bd1 the module loads tests/bench/_numerics.py lazily and the negative control is marked standard (with the test it guards), because RSI trial trees ship tests/sindy without tests/bench and the dry-run kept tests failed at collection.
- m-1, m-2, m-4, m-6 fixed in 7868819129; m-5 fixed for io only (the `span` lambda in select.py and the positive-integer check in model.fit still repeat forecasting helpers; left as is to keep src identical to the gated commit); m-3 noted (weak-library probe evaluates the strong form).
- Full-suite run at 48579307db also found the M6 negative control delay-window-lag-order anchor no longer matching (lag_step changed the line); re-anchored in 5ffc0b6bd1 to the same defect (oldest-first window order), detected by 5 oracles, specificity OK, 18/18.

## Round 2 (same brief, fresh reviewer, at 5ffc0b6bd1): verified
- M-1: measured maxima reproduced (Haswell 3.29e-10, Sandybridge 5.35e-10 of channel scale); 19
  passed under reference, Haswell and Sandybridge; the 1e-7 negative control fails at the tolerance
  branch; the module collects without tests/bench (5 passed, 2 deselected under the trial marker).
- m-2: plain continuous, controlled, multi-trajectory and discrete documents are identical to the
  pre-M8f code (version 2, no `pde` key) and load in it; delay and PDE files are version 3, refused
  cleanly by the old code, and round-trip.
- Re-anchored `delay-window-lag-order`: at step 1 it reduces exactly to the original mutation;
  detected by the same 5 oracles as the recorded report at af9649b317.
- Minor 1 (measurements not in the diagnosis document): fixed, M8f addendum in
  research/m8d/CI_NUMERICS_DIAGNOSIS.md.
- Minor 2 (C8 wording uncommitted; discrete models also stay v2; inverted sentence; docs silent on
  the written version): fixed in the contract and docs/guide/saving.md, committed with D-0045. The
  io.py docstring is left unchanged so src stays identical to the gated commit.
- Minor 3 (m-5 only partly fixed): the lead response above is corrected.
- Nits (`tuned_coef` all zeros; Standard tests' error without tests/bench): noted in the addendum;
  no change.
Reviewer cost: 96k tokens, 30 tool calls, 4 min.
