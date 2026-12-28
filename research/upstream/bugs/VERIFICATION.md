# Independent verification of the upstream bug registry

Verifier: `independent-verifier-1`, who did not write the registry. Date: 2026-12-27.
Per-entry records are in `verification.jsonl`, and my own checks are in `verify/V-BUG-NNNN.py`.
No registry file (`BUGS.md`, `registry.jsonl`, `meta/`, `repro/`, `results.jsonl`) was edited.
The `verified_by` field and any severity changes are left to the registry owner.

## Method

1. **Scope.**
   - Every entry with `status == confirmed` and `m3_scope == true`, 34 in all. The brief said
     "about 37"; the registry has 34.
   - A random sample of 15 of the remaining 48 entries (non-M3, the hypothesis BUG-0038 and the
     not-reproduced BUG-0078 are in the pool). Sampling code:
     `random.seed(20261227); random.sample(sorted(other_ids), 15)` with Python's `random`.
   - Sampled: BUG-0037, 0039, 0040, 0048, 0049, 0050, 0051, 0053, 0057, 0059, 0060, 0071, 0075,
     0079, 0080.
   - Total examined: **49**.
2. **Source reading.** For each entry I read the cited lines in
   `/home/mars/sindy_upstream/pysindy-v2.1.0`, and in the read-only main clone
   (`/home/mars/sindy_upstream/pysindy`, c4421fc) where the entry concerns main. I then judged
   whether the stated mechanism is real.
3. **Reproducer critique.** For each reproducer I asked three questions:
   - Is the "independent check" actually independent of PySINDy, and is it mathematically right?
   - Is the REPRODUCED criterion fair, rather than tautological or tuned to the chosen inputs?
   - Is the observed behaviour actually correct, a documented convention, or an environment
     artefact?
4. **Own check.** One new script per entry, written from scratch. None imports the registry's
   `_common.py` or reuses its scripts. The references are analytic solutions, hand-written
   NumPy/SciPy computations, exact `Fraction` arithmetic, or a contract (sklearn clone/get_params,
   the pickle protocol, the docstring).
   - Each script prints `VERDICT-CHECK: CONFIRMS | REFUTES | PARTIAL | NOT_APPLICABLE`.
   - All 49 were run on v2.1.0 with the `sindy-ref` interpreter, with `PYTHONPATH` unset,
     `PYTHONDONTWRITEBYTECODE=1` and one BLAS thread.
   - They were also run on main@c4421fc (`PYTHONPATH=` the clone) wherever the registry claims a
     difference between the two versions, and in most other cases as well.
   - A final rerun of all 49 on v2.1.0 exited 0 for every script. Two lines are expected not to
     confirm: BUG-0019 prints REFUTES and BUG-0048 prints NOT_APPLICABLE, because both bugs exist
     only on main. Both are confirmed on main.
5. **Severity.** Each entry's severity and scientific-impact sentence is rated overstated, fair
   or understated.

Execution note: the checks were written by five parallel worker forks of this verifier, each
given a disjoint subset of the entries. The lead verifier re-ran every script. The lead also
re-read the source and output for the disputed entry (BUG-0031) and for the BUG-0026 main claim.

## Counts

| verdict | M3 confirmed (34) | random sample (15) | total |
|---|---|---|---|
| verified | 21 | 8 | 29 |
| verified-with-corrections | 12 | 7 | 19 |
| disputed | 1 | 0 | 1 |
| not-verified | 0 | 0 | 0 |

- **Mechanisms.** Every examined mechanism except one is real in the upstream source and
  reproduces under an independent check. The exception is BUG-0031, whose stated mechanism
  ("transposed") is wrong.
- **Corrections.** Most corrections concern scope, wording or severity, not existence.
- **Severity direction.**
  - Overstated: 8 entries (0003, 0007, 0014, 0031, 0037, 0053, 0071; and 0005 in part).
  - Understated: 4 entries (0034, 0048, 0079, 0080).
  - Four of these carry new findings not in the registry (see the last section).

## Disputed entry

- **BUG-0031** (`SINDy.coefficients()` docstring "states the shape transposed").
  - The claim is not supported. In PySINDy's own `_core.py` terms, `n_input_features` is the
    width of x, that is the number of state variables (fit/predict docstrings;
    `n_features_in_ == 2` in the check). `n_output_features` is the library size
    (`n_output_features_ == 3`).
  - The docstring shape `(n_input_features, n_output_features)` is therefore exactly the returned
    `(n_states, n_terms)` array, and "Xi^T" is consistent with it. The registry's reading
    `n_input_features = library terms` is the error.
  - A smaller, different defect does exist. With control input u, `n_features_in_` counts x and u
    (3), but the array has `n_states` (2) rows, so the docstring over-counts the rows. That is an
    over-count, not a transpose.
  - Recommendation: retitle to that defect, rate it as a minor doc issue, and drop the impact
    sentence about users transposing and misattributing coefficients.

## Corrected entries

### M3 scope

- **BUG-0001.** Verified, with a scope note: silent truncation needs a non-default `solve_ivp`
  method (RK45/DOP853), as the reproducer uses.
  - With the default integrator_kws (LSODA, 1e-12), the blow-up case raises a sklearn ValueError
    (inf input) or stalls. It does not truncate silently.
- **BUG-0002.** The impact sentence still says "zero-filled rows look like a decay to the origin".
  - The entry's own observed field, and my check, show arbitrary finite values in those rows
    (0, about 1, denormals, plausible magnitudes).
  - SciPy's ODEintWarning is emitted, so the failure is not fully silent.
- **BUG-0003.** Severity is overstated. pysindy-odeint's error, 3.1e-8, equals raw odeint at its
  own defaults, and explicit rtol/atol are honoured.
  - The 1e-12 is "advertised" only by a signature default written for solve_ivp. That default
    contains `method='LSODA'`, which odeint rejects, hence the reset. The docstring says `{}`.
  - Suggest robustness or misleading-doc rather than silent-wrong-result.
- **BUG-0005.** The default `axis=0` is documented in FiniteDifference, so this is better
  classified as a *convention mismatch* with SINDy's axis=-2 than as a reference bug.
  - On v2.1.0 the silent wrong fit occurs with scalar dt or a square grid. A t array with
    n_t != n_x crashes instead.
- **BUG-0006.** "Achieves only order-1 accuracy" reads as first order. The measured rate is 2,
  which is one order below the requested 3. Reword the title.
- **BUG-0007.** Severity is overstated. `is_uniform=True` is a documented user assertion, so the
  defect is missing validation (robustness). Mechanism and numbers are correct.
- **BUG-0014.** The mechanism is real. Score on raw x gives 0.846795, against 0.852001 had the
  smoothed x been used. The effect is small.
  - Scoring predictions on the measured x is a defensible, if undocumented, choice for a metric.
  - Severity should be robustness or numerical ambiguity, not silent-wrong-result.
- **BUG-0016.** On v2.1.0 the outcome depends on the form of t. Scalar dt gives silently wrong
  coefficients; an array t raises IndexError, as main does in both forms. The observed field
  should say so.
- **BUG-0024.** Slightly understated. A too-long `feature_names` list is accepted silently and the
  extra names are dropped, so misaligned names can mislabel equations without any error.
- **BUG-0026.** The meta text "On main PDELibrary is fixed (9f7963b)" is wrong.
  - On main@c4421fc PDELibrary stores its parameters, but `clone` still raises RuntimeError
    because `__init__` converts `spatial_grid` to an AxesArray.
  - The registry's own main log lists PDELibrary among the failures. All four libraries fail on
    main.
- **BUG-0034.** The registry's mechanism is right, but two corrections apply.
  1. `unbias=True` is the documented BaseOptimizer default for every optimizer. Only the
     WrappedOptimizer docstring omits it, so "silently" is too strong.
  2. New, and more serious: `WrappedOptimizer.predict` delegates to the wrapped Lasso, which holds
     the biased coefficients, while `coef_`, `coefficients()` and `equations()` hold the unbiased
     ones.
     - As a result, `SINDy.predict` and `simulate` disagree with the printed model, by up to 0.105
       in my check.
     - That is an internal inconsistency in one fitted model, and severity is understated.
- **BUG-0082.** "Main rejects 1-D x" holds only with a scalar dt. With an array t, main accepts
  1-D x, fits it correctly ([0, -1]) and emits no warning.
  - Main is therefore inconsistent depending on the type of t, likely on the same scalar-dt path
    as BUG-0019.

### Random sample

- **BUG-0037.** Severity is overstated. Data generated by `utils.lorenz` really is the
  beta=2.66667 system, and recovering that value is correct. It is a numerical-ambiguity /
  documentation issue with a test utility.
  - The impact sentence should add the larger effect: about 2e-2 trajectory divergence by t=10
    against a true 8/3 reference, from chaotic amplification of the 1.25e-6 relative error.
- **BUG-0048.** Understated. On main, `ParallelImplicitSINDy` cannot be fitted with u from plain
  arrays at all.
  - The single-trajectory form raises ValueError, as the registry says.
  - The list form also fails, with `AttributeError n_time`, because u is never standardized.
- **BUG-0053.** The impact sentence is wrong as written. `SINDy.print` and
  `SINDy.get_feature_names` give correct names on v2.1.0, because SINDy always supplies the input
  names.
  - Only a direct `GeneralizedLibrary/ParameterizedLibrary.get_feature_names()` call without
    `input_features` shows `x{k}`.
  - On main the literal string is unreachable dead code.
- **BUG-0059.** Narrow the claim. Supplying only library_functions works when `function_names` is
  given and crashes only with the default None. Supplying only x_dot functions always crashes.
  The class is deprecated in v2.1.0.
- **BUG-0071.** The behaviour follows the documented formulation: the docstring states
  "subject to Cw = d" on w, and `coef_` is documented as the regularized u.
  - Classify it as a convention mismatch or documentation defect.
  - The violation needs the prox to change a constrained coefficient. With L0 that means a
    constrained value below threshold, and the reproducer's 0.05 was chosen that way. With L1 it
    happens always.
  - With the default L0 and constrained terms above threshold, the constraints hold to 2e-14.
    The impact sentence should state this condition.
- **BUG-0079.** Understated. The stale `model_subset` makes a refit on a larger library silently
  return all-zero models for the new features. In the check those rows have residuals 18.8 and
  12.9, against 1e-14 from lstsq.
  - That is a silent wrong result, not only stdout noise.
- **BUG-0080.** All three sub-claims hold when tested separately; the reproducer ORs them
  together. Those claims are: trimming fails, Hurwitz is enforced instead of negative
  definiteness, and eigs_history holds singular values.
  - New: for an unstable truth, `coef_` (u, which prediction and `SINDy.coefficients()` use) is
    not projected and keeps eigenvalue +0.50. Only `coef_full_` is stabilized, so the docstring's
    "guaranteed to be stable" fails for the returned model.
  - The phrase "energy-decay guarantee" overstates what the docstring promises.
  - Suggest raising the severity or filing the unstable coef_ as a separate entry, analogous to
    BUG-0071.

Smaller notes that do not change a verdict:
- BUG-0010 also affects SSR.
- BUG-0012 is also visible through `SINDy.complexity`.
- BUG-0028 propagates end to end through `SINDy.fit`: the intercept is 0.311 against 0.031.
- BUG-0049's exact median depends on the RNG, but the mechanism holds either way.

## New findings to consider as registry entries

1. WrappedOptimizer: `predict`/`simulate` use the biased Lasso coefficients while `coefficients()`
   and `equations()` report the unbiased ones (from BUG-0034).
2. StableLinearSR3: the returned `coef_` is not stabilized for unstable data (from BUG-0080).
3. SINDyPI: a refit after `model_subset` mutation silently returns zero models (from BUG-0079;
   possibly a severity raise rather than a new entry).
4. `coefficients()` docstring row count is wrong with control input (replaces BUG-0031's claim).

## Addendum (M6.5c, 2026-12-28): BUG-0083, written by the M6.5c agent, not by verifier-1

BUG-0083 was a `hypothesis` entry: it had been reproduced once, by `verify/V-BUG-0034.py`.
M6.5c promotes it with two additions:
- a dedicated reproducer, `repro/BUG-0083.py`: a linear system with Θ(x) = x, compared with
  the hand-computed x·coefᵀ; REPRODUCED on v2.1.0 and main@c4421fc;
- a second check, `verify/V-BUG-0083.py`, which re-runs the M6 review probe p15 in sindy-ref
  and against the compat layer.

The record is the last line of `verification.jsonl`, with verifier
`m6-review-probe-p15 (run by the M6.5c agent)`. The probe was written independently of the
reproducer, but the agent that ran it also wrote the reproducer. This is therefore not a
review by verifier-1.
