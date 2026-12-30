# M8b implementation (API v2): independent review record

Reviewer: one independent read-only subagent (same reviewer in all rounds), scripts kept in the
session scratchpad (review/: diff_fit.py, sem.py, sem2.py, fc.py, ap.py, mutate*.py, off.py,
band.py, r3probe.py, v1file.py, tl.py). Lead summaries of the reviewer's reports; findings and
verdicts are the reviewer's.

## Round 1: dd1cd203b..111c16c78. NOT VERIFIED (0 blockers, 2 majors)

Confirmed working: bitwise-identical coefficients against `checkpoint/m7-frozen` on 16
differential cases (untuned, multi-trajectory, modes, smoothing, SR3, controls, discrete, lags,
v1 `tune=True`, `autotune=True` for both objectives); discrete/delay context forecasts bitwise
equal to v1; `Options(refit="all")` reproduces v1 tuned context forecasts to 2.5e-12; forecast
starts from the last raw row; times continue from t_last; pairing rules; discrete control
alignment; dt mismatch refused; explicit components survive autotune; D1–D13 fixed.

- M1: `sindy.save` did not write the trajectory ends (design: it should), and the error claimed
  the file predated API v2. Fixed: optional `ends` key (format version unchanged).
- M2: weak negative controls: 6 of 18 mutations survived the tests (forecast from the smoothed
  state, transposed all_pairs order, autotune overriding an explicit optimizer/differentiation,
  discrete controls shifted, stored end times ignoring t0, autotune not tuning the degree).
  Fixed: 9 tests; all 18 mutations killed.
- m1 discrete `simulate(t)` ignored the spacing of t; m2 v1-style `forecast(x0)` misleading;
  m3 2.5e-12 LSODA difference on the absolute grid (accepted); nits (settings docstring, dead
  check). m1, m2 and nits fixed.

## Round 2: 111c16c78..d5fcbc89e. NOT VERIFIED (1 new major)

All round-1 fixes confirmed (5 extra mutations on the fixes killed); oracle edits and the
re-anchored M6 control confirmed mechanical and independent (7 forecasting defects detected,
same oracle lists as M7).

- N1 (major, present since 111c16c78): time arrays of different lengths per trajectory crashed
  (`np.ndim` on a ragged list). Fixed with `_is_step`.
- Minors: delay `simulate(t)` and discrete `forecast(x, t=irregular)` without a fitted dt fell
  back to step 1 silently. Fixed.

## Round 3: d5fcbc89e..41640ad6e. NOT VERIFIED (2 majors)

- R3-1: the stricter step check compared every difference at rtol 1e-9, while `fit` calls t
  uniform at UNIFORM_RTOL = 1e-8; at offsets ~1e5 forecast refused time arrays fit accepted.
  Fixed: one tolerance everywhere (`_same_step`, steps per array from `sample_times`), also on
  the delay path (which already had the problem).
- R3-2: `_uniform_step` used exact float equality on per-trajectory steps. Fixed.
- R3-3 (minor): two messages gave v1 advice `forecast(x0, t=...)`. Fixed (`simulate`).

## Round 4: 41640ad6e..64a7566d0 (184ea701a only untracks lock files). VERIFIED

R3-1..R3-3 confirmed at offsets 3e4–3e5 and jitter up to 1e-9; nothing accepted in d5fcbc89e is
rejected; intended refusals fire; 38 v2 tests pass; all 23 earlier mutations killed; default and
tuned fits bitwise equal to v1 on all 19 differential keys. Nits: (1) the message "got t with
step None" for an irregular t on a discrete model with a fitted dt; (2) each half of the R3-1
fix can be reverted alone without failing a test (the large-offset test needs both reverted).

## After verification: nits (lead, commit after 184ea701a)

- Nit 1 fixed: an irregular t on a discrete model with a fitted dt now reports "got t not
  uniformly spaced".
- Nit 2: test_jitter_below_the_uniformity_tolerance_is_accepted_and_irregular_t_is_named added
  (step jitter 4e-9 relative; a uniform t whose step is within 1e-8 of dt). Of the reviewer's
  mutate4b.py partial reverts, "same_step 1e-9" and "array_steps raw diffs" are now killed on
  their own. "delay step 1e-9 diffs" still survives: under the UNIFORM_RTOL comparison, checking
  each difference against the fitted step accepts essentially the same arrays as the per-array
  step, so the lead treats it as an equivalent mutant.
- Only an error message changed in src/sindy; the identity gate, Full suite and CI evidence is
  for 184ea701a. Quick tiers of tests/sindy and tests/docs on the nit commit: 777 passed, 1 skipped.
