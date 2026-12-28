# Upstream bug registry (PySINDy)

Registry of correctness and robustness defects in PySINDy, one minimal reproducer each.
BUGS.md and registry.jsonl are **generated** by `build_registry.py` from `meta/BUG-*.json`
(hand-written fields) and `results.jsonl` (written by `run_all.sh`). `status` and
`affected_versions` are never typed by hand, so the two files always agree with the runs.

## Method

- **Sources.** CONFIRMED findings in `docs/reference/FINDINGS.md` (REF-*) and
  `docs/reference/audit/{core_api,libraries_differentiation,optimizers,tests_examples_history}.md`
  (CA-*, LD-*, OP-*, TH), plus the `issues` column of `research/upstream/capability_rows.jsonl`.
  Every reproducer is new and minimal; earlier probe scripts were used only for ideas.
- **Independent check.** PySINDy is not ground truth. Each script computes the expected answer
  another way: an analytic solution, a hand-written NumPy/SciPy computation, exact rational
  arithmetic, or the stated contract (sklearn estimator rules, the docstring, the pickle
  protocol). The pass criterion comes from the finding's own claim.
- **Result line.** Each script prints its environment (python, pysindy version and path,
  numpy, scipy, sklearn), details, and one final line `RESULT: REPRODUCED | NOT_REPRODUCED |
  NOT_APPLICABLE` (API absent in that version). It exits 0 in all three cases. A nonzero
  exit means the script itself crashed; `run_all.sh` records that as `untested`.
- **Status.** `confirmed` = REPRODUCED on v2.1.0 or main. `not-reproduced` = did not
  reproduce on any tested version (kept, not deleted). `hypothesis` = the reproducer confirms
  what the code computes, but the claim is about intent (BUG-0038).
- **Fields.** `classification` uses the plan §6.4 vocabulary (reference bug / convention
  mismatch / numerical ambiguity / documentation defect / unresolved). `severity` is one of
  silent-wrong-result / crash / misleading-warning-or-doc / robustness. `regression_test` is
  `pending` (the package team fills it in). `verified_by` lists `registry-agent`; a separate
  verifier adds a second entry.
- **Upstream issues.** `research/upstream/github_issues.jsonl` holds titles only, with no
  bodies. Links marked "possibly related (title match only)" are title matches the registry
  agent did not read. They are leads, not attributions.

## Versions tested

| label | how | notes |
|---|---|---|
| v2.1.0 | `/home/mars/anaconda3/envs/sindy-ref/bin/python` (site-packages pysindy 2.1.0, cvxpy 1.7.5, numpy 2.4.6, scipy 1.17.1, sklearn 1.9.1) | pinned reference |
| main@c4421fc | same interpreter, `PYTHONPATH=/home/mars/sindy_upstream/pysindy PYTHONDONTWRITEBYTECODE=1` | read-only clone; `__version__` still reports 2.1.0, so each log prints `pysindy.__file__` (inside the clone) |
| v2.0.0 | wheel from `pip download pysindy==2.0.0 --no-deps`, unpacked to `/tmp/claude-1038/pysindy200/src`, on `PYTHONPATH` | **partially testable only.** v2.0.0 calls sklearn's private `_preprocess_data` with the pre-1.6 return arity, so every optimizer fit fails in this environment (upstream #667 reports the same error). `_common.call` detects that error and exits 3, recorded as `untested`. Results for v2.0.0 cover only code paths that do not fit an optimizer, plus scripts whose API check returns NOT_APPLICABLE. |

Rerun: `./run_all.sh` (all) or `./run_all.sh BUG-0001 BUG-0002` (subset, merged into
results.jsonl), then `python build_registry.py`. Logs: `logs/<id>__<version>.log`.

## Summary counts (generated)

86 entries: confirmed 80, disputed 1, hypothesis 4, not-reproduced 1.

| status | silent-wrong-result | crash | misleading-warning-or-doc | robustness | total |
|---|---|---|---|---|---|
| confirmed | 35 | 26 | 12 | 7 | 80 |
| disputed | 0 | 0 | 1 | 0 | 1 |
| hypothesis | 3 | 0 | 1 | 0 | 4 |
| not-reproduced | 0 | 1 | 0 | 0 | 1 |

| version | REPRODUCED | NOT_REPRODUCED | NOT_APPLICABLE | untested |
|---|---|---|---|---|
| v2.1.0 | 76 | 3 | 4 | 3 |
| main@c4421fc | 77 | 5 | 1 | 3 |
| v2.0.0 | 35 | 0 | 7 | 44 |

## Registry table (generated)

M3 = touches a capability that the M3 package implements (SINDy fit/predict/score/simulate including the odeint path, equations, complexity; FiniteDifference; SmoothedFiniteDifference; Polynomial/Fourier/Custom/Concat libraries; STLSQ; SR3; normalize_columns; unbias; prox operators; WrappedOptimizer/Lasso). Version columns: R = REPRODUCED, NR = NOT_REPRODUCED, NA = NOT_APPLICABLE (API absent), u = untested.

| id | M3 | title | severity | classification | v2.1.0 | main | v2.0.0 | status |
|---|---|---|---|---|---|---|---|---|
| [BUG-0001](#bug-0001) | yes | SINDy.simulate silently returns a truncated trajectory when solve_ivp fails | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0002](#bug-0002) | yes | simulate(integrator='odeint') returns finite non-solution rows after an integration failure | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0003](#bug-0003) | yes | simulate(integrator='odeint') silently drops the advertised rtol=atol=1e-12 | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0004](#bug-0004) | yes | SR3 (and subclasses using SR3._objective) raise ZeroDivisionError for max_iter < 10 | crash | reference bug | R | R | u | confirmed |
| [BUG-0005](#bug-0005) | yes | An explicit FiniteDifference() defaults to axis=0, unlike SINDy's implicit default axis=-2 | silent-wrong-result | convention mismatch | R | R | u | confirmed |
| [BUG-0006](#bug-0006) | yes | FiniteDifference with even d and odd order achieves only order-1 accuracy | misleading-warning-or-doc | numerical ambiguity | R | R | R | confirmed |
| [BUG-0007](#bug-0007) | yes | FiniteDifference(is_uniform=True) does not check that the t array is uniform | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0008](#bug-0008) | yes | SmoothedFiniteDifference always smooths along axis 0, whatever its differentiation axis | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0009](#bug-0009) | yes | SmoothedFiniteDifference shares one mutable default smoother_kws and mutates user dicts | robustness | reference bug | R | R | R | confirmed |
| [BUG-0010](#bug-0010) | yes | normalize_columns=True with an all-zero library column fails (no zero-norm guard) | crash | reference bug | R | R | u | confirmed |
| [BUG-0011](#bug-0011) | yes | NumPy scalar time steps (np.float32, np.int64) are rejected with TypeError | crash | reference bug | R | NR | u | confirmed |
| [BUG-0012](#bug-0012) | yes | STLSQ.complexity counts one extra term when threshold=0 | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0013](#bug-0013) | yes | drop_nan_samples keeps partially-NaN rows, contradicting its docstring | misleading-warning-or-doc | documentation defect | R | R | R | confirmed |
| [BUG-0014](#bug-0014) | yes | SINDy.score predicts on raw x but its target derivative comes from smoothed x | silent-wrong-result | convention mismatch | R | R | u | confirmed |
| [BUG-0015](#bug-0015) | yes | CustomLibrary infers arity from __code__.co_argcount: ufuncs crash, defaulted arguments count | crash | reference bug | R | R | R | confirmed |
| [BUG-0016](#bug-0016) | yes | FiniteDifference rewrites a negative axis on first call, so a refit on different-rank data is wrong | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0017](#bug-0017) |  | cvxpy-based L1 solutions are never exactly sparse (no post-solve support extraction) | silent-wrong-result | numerical ambiguity | R | R | u | confirmed |
| [BUG-0018](#bug-0018) |  | main: multiple trajectories with scalar dt (or one shared t array) fail | crash | reference bug | NR | R | u | confirmed |
| [BUG-0019](#bug-0019) | yes | main: scalar dt is expanded with float np.arange, so fit fails for some trajectory lengths | crash | reference bug | NR | R | u | confirmed |
| [BUG-0020](#bug-0020) | yes | STLSQ silences sklearn's ill-conditioning LinAlgWarning; its fallback branch is dead | misleading-warning-or-doc | reference bug | R | R | u | confirmed |
| [BUG-0021](#bug-0021) | yes | STLSQ ConvergenceWarning prints a literal '{self.max_iter}' | misleading-warning-or-doc | documentation defect | R | R | u | confirmed |
| [BUG-0022](#bug-0022) | yes | BaseOptimizer.set_params returns None and skips constructor validation | crash | reference bug | R | R | R | confirmed |
| [BUG-0023](#bug-0023) | yes | initial_guess is interpreted in normalized units when normalize_columns=True | silent-wrong-result | convention mismatch | R | R | u | confirmed |
| [BUG-0024](#bug-0024) | yes | SINDy.fit does not validate the length of feature_names | crash | reference bug | R | R | u | confirmed |
| [BUG-0025](#bug-0025) | yes | Prox/regularization guard rejects NumPy scalar weights (np.float32, np.int64) | crash | reference bug | R | R | R | confirmed |
| [BUG-0026](#bug-0026) | yes | sklearn clone/get_params fail for CustomLibrary, PDELibrary, ParameterizedLibrary and SINDyPILibrary | crash | reference bug | R | R | R | confirmed |
| [BUG-0027](#bug-0027) |  | Refitting a TensoredLibrary on data with more inputs silently drops the new inputs | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0028](#bug-0028) | yes | Integer input gives integer (truncated) output from FiniteDifference and CustomLibrary | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0029](#bug-0029) | yes | FiniteDifference docs: drop_endpoints docstring inverted and the d/order error message reversed | misleading-warning-or-doc | documentation defect | R | R | R | confirmed |
| [BUG-0030](#bug-0030) | yes | FiniteDifference non-uniform-path weights carry hundreds of eps of error (unscaled Vandermonde solve) | robustness | numerical ambiguity | R | R | R | confirmed |
| [BUG-0031](#bug-0031) | yes | SINDy.coefficients() docstring states the shape transposed | misleading-warning-or-doc | documentation defect | R | R | u | disputed |
| [BUG-0032](#bug-0032) | yes | SR3.objective_history does not hold the SR3 objective F(w, u) | misleading-warning-or-doc | reference bug | R | R | u | confirmed |
| [BUG-0033](#bug-0033) | yes | Optimizer fit reads y.ndim before converting, so a list y raises AttributeError | crash | reference bug | R | NR | R | confirmed |
| [BUG-0034](#bug-0034) | yes | WrappedOptimizer defaults to unbias=True and silently replaces a Lasso solution by OLS on its support | silent-wrong-result | convention mismatch | R | R | u | confirmed |
| [BUG-0035](#bug-0035) | yes | GridSearchCV(SINDy).fit(x, t=dt) yields all-NaN scores and an arbitrary best_params_ | robustness | reference bug | R | R | u | confirmed |
| [BUG-0036](#bug-0036) |  | SpectralDerivative silently assumes uniform spacing for a non-uniform t array | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0037](#bug-0037) |  | utils.lorenz uses beta=2.66667 instead of 8/3 | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0038](#bug-0038) |  | utils.mhd: the 4th equation damps x4 where the pattern of the other terms implies x3 (intent unverified) | silent-wrong-result | unresolved | R | R | R | hypothesis |
| [BUG-0039](#bug-0039) |  | AxesArray loses its axis metadata through pickle | crash | reference bug | R | R | R | confirmed |
| [BUG-0040](#bug-0040) |  | deeptime SINDyModel.print() fails: feature_names is never set | crash | reference bug | R | R | u | confirmed |
| [BUG-0041](#bug-0041) |  | DiscreteSINDy.simulate rejects a list u although the docstring allows it | crash | documentation defect | R | R | NA | confirmed |
| [BUG-0042](#bug-0042) |  | DiscreteSINDy.simulate rejects a NumPy integer number of steps | crash | reference bug | R | R | NA | confirmed |
| [BUG-0043](#bug-0043) | yes | A single trajectory given as a nested Python list fails with AttributeError | crash | reference bug | R | R | u | confirmed |
| [BUG-0044](#bug-0044) |  | Shipped example notebooks call constructors with keyword arguments the installed API rejects | misleading-warning-or-doc | documentation defect | R | R | NA | confirmed |
| [BUG-0045](#bug-0045) |  | main: WeakSINDy.fit validates u but never uses it, and labels a state column as u0 | silent-wrong-result | reference bug | NA | R | NA | confirmed |
| [BUG-0046](#bug-0046) |  | main: WeakSINDy.set_params(optimizer__threshold=...) does not reach the optimizer | silent-wrong-result | reference bug | NA | R | NA | confirmed |
| [BUG-0047](#bug-0047) |  | main: WeakSINDy.fit replaces self.feature_library by its flattened form | robustness | reference bug | NA | R | NA | confirmed |
| [BUG-0048](#bug-0048) |  | main: ParallelImplicitSINDy.fit with u on a single trajectory raises | crash | reference bug | NA | R | NA | confirmed |
| [BUG-0049](#bug-0049) |  | EnsembleOptimizer keeps coef_list across fits and writes n_subset back | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0050](#bug-0050) |  | EnsembleOptimizer accepts n_candidates_to_drop == n_features and then crashes | crash | reference bug | R | R | u | confirmed |
| [BUG-0051](#bug-0051) |  | SpectralDerivative discards the imaginary part of complex input and truncates integer input | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0052](#bug-0052) |  | FiniteDifference(periodic=True) fails for odd order (crash for order=1, NaN for order=3) | crash | reference bug | R | R | R | confirmed |
| [BUG-0053](#bug-0053) |  | GeneralizedLibrary tensored feature names are the literal string 'x{k}' | misleading-warning-or-doc | reference bug | R | NR | R | confirmed |
| [BUG-0054](#bug-0054) |  | GeneralizedLibrary ignores exclude_libraries in n_output_features_; weak/strong mixing guard is dead | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0055](#bug-0055) |  | PDELibrary(implicit_terms=True) names every derivative axis 't' | misleading-warning-or-doc | reference bug | R | NA | R | confirmed |
| [BUG-0056](#bug-0056) |  | WeakPDELibrary crashes with user multiindices, with set_params, and with sklearn clone | crash | reference bug | R | R | R | confirmed |
| [BUG-0057](#bug-0057) |  | WeakPDELibrary subdomain resampling raises ValueError on numpy>=2 for coarse grids | crash | reference bug | R | R | R | confirmed |
| [BUG-0058](#bug-0058) |  | SINDyPILibrary pairs x_dot function names in reverse order | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0059](#bug-0059) |  | SINDyPILibrary crashes when only one function family is given | crash | reference bug | R | R | R | confirmed |
| [BUG-0060](#bug-0060) |  | WeakPDELibrary(p=0) silently gives an all-zero weak time-derivative target | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0061](#bug-0061) |  | SINDyDerivative inside PDELibrary ignores the derivative order d | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0062](#bug-0062) |  | SINDyDerivative() without kind raises KeyError; set_params(save_smooth=...) raises KeyError('kwargs') | crash | reference bug | R | R | R | confirmed |
| [BUG-0063](#bug-0063) |  | WeakPDELibrary transforms trajectories whose length differs from spatiotemporal_grid without error | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0064](#bug-0064) |  | Weak test-function integrals lose accuracy for large p (binomial-expansion cancellation) | robustness | numerical ambiguity | R | R | R | confirmed |
| [BUG-0065](#bug-0065) |  | FROLS model-selection loss cumulates over targets, not over selection steps | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0066](#bug-0066) |  | FROLS never returns the full selected model and drops the last selected term | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0067](#bug-0067) |  | SSR forces the same number of terms in every equation | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0068](#bug-0068) |  | STLSQ sparse_ind crashes with the default unbias=True or an ndarray value | crash | reference bug | R | R | u | confirmed |
| [BUG-0069](#bug-0069) |  | SR3 transposes an array reg_weight_lam in __init__, breaking get_params/clone | crash | reference bug | R | R | u | confirmed |
| [BUG-0070](#bug-0070) |  | clone() silently drops **kwargs hyperparameters of TrappingSR3 and SBR | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0071](#bug-0071) |  | ConstrainedSR3 returns coef_ = prox(w) that violates the equality constraints | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0072](#bug-0072) |  | ConstrainedSR3 enforces constraints in normalized units when normalize_columns=True | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0073](#bug-0073) |  | ConstrainedSR3 inequality path returns violating or infeasible solutions without error | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0074](#bug-0074) |  | TrappingSR3 construction resets the global NumPy RNG (np.random.seed(1)) | silent-wrong-result | reference bug | R | R | R | confirmed |
| [BUG-0075](#bug-0075) |  | TrappingSR3(constraint_separation_index=...) raises TypeError | crash | reference bug | R | R | R | confirmed |
| [BUG-0076](#bug-0076) |  | MIOSR ignores Gurobi status: a timed-out solve returns all-zero coefficients silently | silent-wrong-result | reference bug | R | R | u | confirmed |
| [BUG-0077](#bug-0077) |  | TrappingSR3 local objective counts the quadratic-energy term twice and omits the cubic term | misleading-warning-or-doc | reference bug | R | R | u | confirmed |
| [BUG-0078](#bug-0078) |  | cvxpy-based optimizers crash with GurobiError when cvxpy auto-selects Gurobi | crash | unresolved | NR | NR | u | not-reproduced |
| [BUG-0079](#bug-0079) |  | SINDyPI prints to stdout for every model and mutates model_subset during fit | robustness | reference bug | R | R | u | confirmed |
| [BUG-0080](#bug-0080) |  | StableLinearSR3: trimming unusable, Hurwitz enforced instead of documented negative definiteness, eigs_history holds singular values | robustness | documentation defect | R | R | u | confirmed |
| [BUG-0081](#bug-0081) |  | Optimizer docstring/default mismatches: TrappingSR3 alpha_m, ConstrainedSR3 'Cw <= d' | misleading-warning-or-doc | documentation defect | R | R | u | confirmed |
| [BUG-0082](#bug-0082) | yes | 1-D input triggers a spurious AxesWarning from an invalid intermediate axis map | misleading-warning-or-doc | reference bug | R | NR | u | confirmed |
| [BUG-0083](#bug-0083) | yes | WrappedOptimizer.predict uses the inner regressor (before unbiasing, in normalized coordinates) while coefficients()/equations()/simulate() report the final coefficients | silent-wrong-result | found during independent verification | R | R | u | confirmed |
| [BUG-0084](#bug-0084) |  | StableLinearSR3 coef_ (used by predict and coefficients()) is not the stabilized iterate; keeps a +0.50 eigenvalue on unstable data | silent-wrong-result | found during independent verification | u | u | u | hypothesis |
| [BUG-0085](#bug-0085) |  | SINDyPI refit on a larger library reuses a stale model_subset and silently returns all-zero models for the new features | silent-wrong-result | found during independent verification | u | u | u | hypothesis |
| [BUG-0086](#bug-0086) |  | coefficients() docstring over-counts rows when control inputs u are used | misleading-warning-or-doc | found during independent verification | u | u | u | hypothesis |

## Entries (generated from meta/ and results.jsonl)

### BUG-0001

**SINDy.simulate silently returns a truncated trajectory when solve_ivp fails**

- **status**: confirmed
- **capability_ids**: SIM-01
- **source_finding**: CA-5.1
- **upstream_location**: pysindy/_core.py:642 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0001.py`
- **expected_independent**: Model x' = x^2, x(0)=1 has the analytic solution 1/(1-t), which blows up at t=1; SciPy's own solve_ivp on a hand-written RHS returns success=False, status=-1 on [0,2].
- **observed**: simulate(..., integrator_kws RK45 rtol=1e-3) returns shape (50, 1) for 101 requested times, with no exception and no warning (v2.1.0 and main).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: A diverging or stiff identified model yields a shorter array that downstream code may silently align against the first rows of t, so trajectory errors and stability conclusions are computed on the wrong time base.
- **upstream_issue**: possibly related (title match only): #96 NaN, infinity for dtype float64 when using model.simulate()
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0001_no_silent_truncation
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0002

**simulate(integrator='odeint') returns finite non-solution rows after an integration failure**

- **status**: confirmed
- **capability_ids**: SIM-02
- **source_finding**: CA-5.2
- **upstream_location**: pysindy/_core.py:643-646 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0002.py`
- **expected_independent**: x' = x^2, x(0)=1 diverges at t=1 (analytic); since x' >= 0 the solution is nondecreasing, so no finite value and certainly not 0 is a correct output for t > 1.
- **observed**: Returns shape (101, 1) with all 90 rows for t > 1 finite, no exception; the only signal is scipy's ODEintWarning 'Excess work done'. The content of the unfilled rows varies between runs (exactly 0.0 in the audit and in an early run here: 37 of 85 rows; values near 1.0 such as [1.063, 1.0, 1.042, 1.085] in later runs), so the criterion is 'finite output where no solution exists', not 'zeros'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Zero-filled rows look like a decay to the origin, so a blown-up model can be mistaken for a stable one when trajectories are compared or plotted.
- **upstream_issue**: possibly related (title match only): #285 Failing to simulate and ending up with a straight line instead of the discovered model
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0002_0003_compat_odeint_is_explicit
- **verified_by**: registry-agent, independent-verifier-1
- **notes**: Criterion revised after the first full run: the zero-filled rows of the audit are not deterministic (odeint leaves unfilled output rows with arbitrary values). Revised before recording results.

### BUG-0003

**simulate(integrator='odeint') silently drops the advertised rtol=atol=1e-12**

- **status**: confirmed
- **capability_ids**: SIM-02
- **source_finding**: CA-5.2
- **upstream_location**: pysindy/_core.py:644-645 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0003.py`
- **expected_independent**: For x' = -x the exact solution exp(-t) is known; at the advertised 1e-12 tolerances the max error on [0,10] should be ~1e-12 (solve_ivp default path: 1.3e-12).
- **observed**: The odeint path replaces the default integrator_kws by {} when method=='LSODA', so odeint runs at its own ~1.5e-8 default: max error 2.8e-8, about 2e4 times worse than advertised.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Comparisons between integrators, or accuracy studies that rely on the documented tolerance, are contaminated by a hidden 1e-8 error floor.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0002_0003_compat_odeint_is_explicit
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0004

**SR3 (and subclasses using SR3._objective) raise ZeroDivisionError for max_iter < 10**

- **status**: confirmed
- **capability_ids**: OPT-12, OPT-11
- **source_finding**: OP-B-1
- **upstream_location**: pysindy/optimizers/sr3.py:243 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0004.py`
- **expected_independent**: A hand-written SR3 (L0) iteration in NumPy runs 5 iterations without difficulty (u = [1.53, 0, -2.02, 0, 0]); max_iter=5 is a valid positive integer.
- **observed**: SR3(max_iter=5).fit raises ZeroDivisionError: float modulo on the second iteration (q % (max_iter // 10.0) = q % 0.0), even with verbose=False. Exits cleanly only if it converges at iteration 0.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Small iteration budgets (used for warm starts, convergence studies or unit tests) crash; whether they crash depends on whether the data happen to converge at the first iteration.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0004_sr3_small_max_iter
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0005

**An explicit FiniteDifference() defaults to axis=0, unlike SINDy's implicit default axis=-2**

- **status**: confirmed
- **capability_ids**: DIF-03, DIF-06, MOD-01
- **source_finding**: REF-0001
- **upstream_location**: pysindy/differentiation/finite_difference.py:68,83 (v2.1.0); pysindy/_core.py:330 (implicit default)
- **classification**: convention mismatch
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0005.py`
- **expected_independent**: u(x,t) = (1+x^2) exp(-t) satisfies u_t = -u analytically (coefficient -1).
- **observed**: v2.1.0: with the implicit differentiator the coefficient is -1.0000; passing FiniteDifference(order=2) for (n_x, n_t, 1) data differentiates along space and gives +8.41, with no warning. main: the same explicit configuration raises IndexError (index 20 out of bounds for axis 0 with size 20), i.e. the inconsistent default now crashes instead of fitting a wrong model.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Configuring the differentiator explicitly for PDE or gridded data silently fits a model of the spatial derivative; REF-0001 (Burgers) produced a completely wrong PDE.
- **upstream_issue**: possibly related (title match only): #556 [BUG] FiniteDifference is not working in case of PDE
- **regression_test**: n/a: no per-operator axis: time is always axis 0 of (T, D); other ranks raise (C1)
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0006

**FiniteDifference with even d and odd order achieves only order-1 accuracy**

- **status**: confirmed
- **capability_ids**: DIF-03
- **source_finding**: LD-C18
- **upstream_location**: pysindy/differentiation/finite_difference.py:86-87 (v2.1.0)
- **classification**: numerical ambiguity
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0006.py`
- **expected_independent**: Interior errors against the analytic -9 sin(3t) for N=65 and N=513 (public call with a uniform t array) give the observed convergence rate.
- **observed**: FiniteDifference(d=2, order=3) converges at rate 2.00 (6.6e-3 -> 1.0e-4), not 3; the 4-point stencil is off-centred and second order.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Users choosing an odd order for second derivatives get less accuracy than requested; error budgets derived from the order argument are wrong by one order.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0006_even_d_odd_order_refused
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0007

**FiniteDifference(is_uniform=True) does not check that the t array is uniform**

- **status**: confirmed
- **capability_ids**: DIF-05
- **source_finding**: LD 4.1 (DIF-05)
- **upstream_location**: pysindy/differentiation/finite_difference.py:255-258 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0007.py`
- **expected_independent**: For sin(t) on a stretched grid t = 2 s^2 (spacing ratio 511), the analytic derivative is cos(t); the non-uniform path gives max error 3.3e-5.
- **observed**: is_uniform=True uses t[1]-t[0] for all points: max error 231.6, no warning.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: A flag meant as a speed hint silently produces wrong derivatives when the grid is not exactly uniform (e.g. jittered timestamps), and the wrong derivatives propagate into the identified model.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0007_non_uniform_t_never_assumed_uniform
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0008

**SmoothedFiniteDifference always smooths along axis 0, whatever its differentiation axis**

- **status**: confirmed
- **capability_ids**: DIF-09
- **source_finding**: LD-C11
- **upstream_location**: pysindy/differentiation/smoothed_finite_difference.py:61 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0008.py`
- **expected_independent**: u = sin(8x) t^3 on (41, 101, 1); a Savitzky-Golay(11,3) filter along time is exact for a cubic in t, then 2nd-order FD in time (np.gradient, edge_order=2) gives interior error 1.0e-4 against the analytic 3 t^2 sin(8x). The pysindy call uses the public __call__ with the t array.
- **observed**: SmoothedFiniteDifference(axis=1).smoother_kws = {'window_length': 11, 'polyorder': 3, 'axis': 0}: it smooths along space, interior error 1.2e-2 (120x larger).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: For PDE / gridded data the smoothing distorts the spatial profile while differentiating in time, and with save_smooth=True the distorted field also replaces x in the regression.
- **upstream_issue**: none found
- **regression_test**: n/a: same: smoothing is along the time axis by construction
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0009

**SmoothedFiniteDifference shares one mutable default smoother_kws and mutates user dicts**

- **status**: confirmed
- **capability_ids**: DIF-09
- **source_finding**: LD-C11
- **upstream_location**: pysindy/differentiation/smoothed_finite_difference.py:49-61 (v2.1.0)
- **classification**: reference bug
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0009.py`
- **expected_independent**: Python semantics: a fresh instance should carry the documented defaults (window_length 11); a user-supplied dict should not be modified.
- **observed**: After editing one default instance's smoother_kws, a new SmoothedFiniteDifference() has window_length 5 (same dict object). A user dict {'window_length': 7} gains 'polyorder' and 'axis' keys.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Hyperparameters leak between instances in the same session (e.g. across a parameter sweep), so results depend on construction order.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0009_no_shared_mutable_defaults
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0010

**normalize_columns=True with an all-zero library column fails (no zero-norm guard)**

- **status**: confirmed
- **capability_ids**: OPT-03
- **source_finding**: OP-B-18
- **upstream_location**: pysindy/optimizers/base.py:457-460 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0010.py`
- **expected_independent**: Least squares on the non-zero columns recovers xi = [1, -2, 0, 0.5] exactly; the zero column simply gets coefficient 0.
- **observed**: STLSQ and SR3 with normalize_columns=True raise LinAlgError: SVD did not converge (division by a zero norm creates NaN; LAPACK also prints DLASCL errors).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Libraries often contain columns that vanish on a trajectory (e.g. a state that stays 0, duplicated constants); normalized fits then crash instead of ignoring the column.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0010_zero_column_normalization_actionable
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0011

**NumPy scalar time steps (np.float32, np.int64) are rejected with TypeError**

- **status**: confirmed
- **capability_ids**: DAT-02, UTL-07
- **source_finding**: CA-5.8
- **upstream_location**: pysindy/utils/base.py:84-86 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0011.py`
- **expected_independent**: float(np.float32(0.01)) is a valid time step; with it the harmonic oscillator x0'=x1, x1'=-x0 is recovered to 1.6e-5.
- **observed**: t=np.float32(0.01) and t=np.int64(1) raise TypeError: object of type ... has no len() (NumPy scalars have .shape, so they take the array branch). Related: a Python list t raises ValueError, a (n,1) t raises KeyError: 2. main: np.float32 and np.int64 dt and a (n,1) t are accepted (fixed by the scalar-to-array rewrite); a Python-list t now raises AttributeError: 'list' object has no attribute 'ndim'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: NOT_REPRODUCED, v2.0.0: untested
- **scientific_impact**: Time steps read from files or computed in float32/int arrays crash; users then cast ad hoc, and the brittle type checks obscure the actual data contract.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0011_numpy_scalar_dt
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0012

**STLSQ.complexity counts one extra term when threshold=0**

- **status**: confirmed
- **capability_ids**: MOD-06, OPT-08
- **source_finding**: OP-B-20
- **upstream_location**: pysindy/optimizers/stlsq.py:287-289 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0012.py`
- **expected_independent**: np.count_nonzero(coef_) = 12 for a dense 2x6 fit.
- **observed**: STLSQ(threshold=0).complexity = 13: the intercept term counts abs(0.0) >= 0 as nonzero.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Model-selection criteria that use complexity (AIC, Pareto fronts) are biased by one term at threshold 0, the usual start of a threshold sweep.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0012_complexity_threshold_zero
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0013

**drop_nan_samples keeps partially-NaN rows, contradicting its docstring**

- **status**: confirmed
- **capability_ids**: DAT-08, UTL-06
- **source_finding**: CA-5.7
- **upstream_location**: pysindy/utils/base.py:128-137 (v2.1.0)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0013.py`
- **expected_independent**: Per the docstring ('drops samples where either has a nan value'), only row 2 of [[1,nan],[nan,nan],[3,4]] survives.
- **observed**: Rows [1, nan] and [3, 4] are kept (only all-NaN rows are dropped). SINDy.fit with one NaN entry in x_dot then raises ValueError: Input contains NaN.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Users relying on the documented behaviour to mask missing data get a crash instead; the docstring misstates the NaN policy.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0013_rows_with_any_nan_dropped_and_counted
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0014

**SINDy.score predicts on raw x but its target derivative comes from smoothed x**

- **status**: confirmed
- **capability_ids**: MOD-07, DAT-07
- **source_finding**: CA-5.15
- **upstream_location**: pysindy/_core.py:491-494 (v2.1.0)
- **classification**: convention mismatch
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0014.py`
- **expected_independent**: Independent SciPy/NumPy pipeline (savgol 11/3 then 2nd-order FD; Theta and R^2 by hand): R^2 with predictions on raw x = 0.674422; on smoothed x (consistent with fit) = 0.674043.
- **observed**: model.score = 0.674422, i.e. it equals the raw-x variant exactly; fit uses smoothed_x_ for the features but score does not.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Scores for models fitted with smoothing differentiators mix two different state estimates; the effect is small here (4e-4 in R^2) but systematic, and score also grades against numerically differentiated noisy data.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0014_score_uses_regression_state
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0015

**CustomLibrary infers arity from __code__.co_argcount: ufuncs crash, defaulted arguments count**

- **status**: confirmed
- **capability_ids**: LIB-15
- **source_finding**: LD-C17
- **upstream_location**: pysindy/feature_library/custom_library.py:131,155,203 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0015.py`
- **expected_independent**: np.sin.nin = 1; inspect.signature(lambda a, b=2: a*b) has 1 required parameter, so both are unary.
- **observed**: CustomLibrary([np.sin]).fit raises AttributeError: 'numpy.ufunc' object has no attribute '__code__'; lambda a, b=2 is treated as binary and yields one feature 'f0(x0,x1)' instead of two unary features.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Natural library definitions either crash or silently produce a different candidate set (pairwise products instead of unary terms), changing the identified model.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0015_custom_arity
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0016

**FiniteDifference rewrites a negative axis on first call, so a refit on different-rank data is wrong**

- **status**: confirmed
- **capability_ids**: DIF-06, DIF-01
- **source_finding**: CA-5.3, LD-C16
- **upstream_location**: pysindy/differentiation/finite_difference.py:250-252 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0016.py`
- **expected_independent**: Analytic dynamics x0'=x1, x1'=-x0; a fresh SINDy on the 3-D data recovers it to 1.7e-5.
- **observed**: After a fit on 2-D data the axis hyperparameter is 0 (was -2); refitting the same object on (5, 400, 2) data differentiates along the spatial axis and returns all-zero coefficients (max error 1). On main the axis is still mutated and the refit raises IndexError instead.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Reusing one estimator across datasets (loops, notebooks, GridSearch) silently gives a wrong model and violates sklearn's fit-does-not-change-params contract.
- **upstream_issue**: none found
- **regression_test**: n/a: no axis attribute exists to mutate; configs are frozen dataclasses
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0017

**cvxpy-based L1 solutions are never exactly sparse (no post-solve support extraction)**

- **status**: confirmed
- **capability_ids**: OPT-18, MOD-06
- **source_finding**: OP-B-21
- **upstream_location**: pysindy/optimizers/_constrained_sr3.py:244-296 (v2.1.0)
- **classification**: numerical ambiguity
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0017.py`
- **expected_independent**: A NumPy ISTA (exact soft-thresholding) on the same objective ||X xi - y||^2 + lam ||xi||_1 reaches the same objective value (70.926901) with 2/10 nonzeros.
- **observed**: ConstrainedSR3(inequality path, converged with max_iter=10000, tol=1e-10) returns 10/10 nonzeros, smallest |coef| 2.5e-23, complexity 10. With the default max_iter=30 (an OSQP iteration cap) the objective is also not reached (71.71).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Sparsity and complexity reported for cvxpy-path models are meaningless; Pareto/complexity comparisons against STLSQ/SR3 are biased toward dense models.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0018

**main: multiple trajectories with scalar dt (or one shared t array) fail**

- **status**: confirmed
- **capability_ids**: DAT-04
- **source_finding**: CA-7.3.1
- **upstream_location**: main c4421fc pysindy/_core.py:391,396 (not present in v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0018.py`
- **expected_independent**: Both trajectories follow x0'=x1, x1'=-x0; v2.1.0 recovers it to 1.6e-5 with scalar dt.
- **observed**: main: fit([x1, x2], t=0.01) raises TypeError: 'float' object is not iterable; a shared t array raises ValueError: t must be positive; only a list of t arrays works. v2.1.0 is not affected. Also on main the call _check_multiple_trajectories(x, x_dot, u, sample_weight) shifts arguments by one slot.
- **affected_versions**: v2.1.0: NOT_REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: The documented multi-trajectory workflow with a fixed dt is broken on main; users must build per-trajectory time arrays.
- **upstream_issue**: possibly related (title match only): #484 [BUG] Multiple trajectories raises a ValueError
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0019

**main: scalar dt is expanded with float np.arange, so fit fails for some trajectory lengths**

- **status**: confirmed
- **capability_ids**: DAT-02, DIF-01
- **source_finding**: CA-7.3.2
- **upstream_location**: main c4421fc pysindy/_core.py:1490, pysindy/differentiation/base.py:69 (not present in v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0019.py`
- **expected_independent**: len(np.arange(0, 0.1*n, 0.1)) != n for n in [3, 6, 12, 24, 29, ...] (computed directly).
- **observed**: main: fit on n=3 samples with dt=0.1 raises ValueError: cannot reshape array of size 4 into shape (3,1); n=4 works. v2.1.0 is not affected.
- **affected_versions**: v2.1.0: NOT_REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Whether a fit succeeds depends on the trajectory length in an erratic way; the array grid also forces the slower non-uniform FD path.
- **upstream_issue**: none found
- **regression_test**: n/a: no time grid is built from dt (time_step only validates)
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0020

**STLSQ silences sklearn's ill-conditioning LinAlgWarning; its fallback branch is dead**

- **status**: confirmed
- **capability_ids**: OPT-08
- **source_finding**: OP-B-10
- **upstream_location**: pysindy/optimizers/stlsq.py:154-160 (v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0020.py`
- **expected_independent**: cond(Theta) = 2.8e10 and cond(Theta^T Theta + alpha I) = 1.1e20 > 1/eps; sklearn's ridge_regression on the same matrix warns LinAlgWarning: ill-conditioned matrix.
- **observed**: STLSQ(threshold=0, alpha=1e-5).fit emits no warning: the warning is filtered, so 'except LinAlgWarning' can never run (and would leave coef unbound and mutate self.alpha if it did).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Users get no signal that coefficient estimates from badly conditioned libraries (high polynomial degree, unscaled data) are numerically unreliable.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0020_0021_conditioning_reported_not_silenced
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0021

**STLSQ ConvergenceWarning prints a literal '{self.max_iter}'**

- **status**: confirmed
- **capability_ids**: OPT-08
- **source_finding**: OP-B-11
- **upstream_location**: pysindy/optimizers/stlsq.py:270 (v2.1.0)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0021.py`
- **expected_independent**: The message should contain the integer max_iter (1).
- **observed**: Warning text: 'STLSQ did not converge after {self.max_iter} iterations.' (missing f-prefix).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Cosmetic, but it hides the iteration budget in logs used to diagnose non-convergence.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0020_0021_conditioning_reported_not_silenced
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0022

**BaseOptimizer.set_params returns None and skips constructor validation**

- **status**: confirmed
- **capability_ids**: INT-02, OPT-02
- **source_finding**: OP-B-7, CA-5.5
- **upstream_location**: pysindy/optimizers/base.py:168-170 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0022.py`
- **expected_independent**: The sklearn estimator contract: set_params returns self; values rejected by the constructor (max_iter=-1 raises ValueError) should be rejected the same way.
- **observed**: STLSQ().set_params(threshold=0.2) returns None; set_params(max_iter=-1) is accepted; GridSearchCV(STLSQ(), ...) fails with AttributeError: 'NoneType' object has no attribute '__sklearn_tags__'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Optimizers cannot be tuned directly with sklearn model-selection tools, and invalid hyperparameters slip in via set_params (nested optimizer__ params through SINDy still work).
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0022_replace_validates
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0023

**initial_guess is interpreted in normalized units when normalize_columns=True**

- **status**: confirmed
- **capability_ids**: OPT-04, OPT-03
- **source_finding**: OP-B-6
- **upstream_location**: pysindy/optimizers/base.py:230-235 (v2.1.0)
- **classification**: convention mismatch
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0023.py`
- **expected_independent**: Dividing the physical-unit guess [2, -1, 50] by the column norms gives [0.0906, -0.00155, 219.36].
- **observed**: SR3(initial_guess=xi, normalize_columns=True).history_[0] equals the guess divided by the column norms, i.e. the guess is silently treated as normalized-unit coefficients.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: A warm start in physical units becomes a wrong starting point (off by the column norms), which matters for non-convex SR3-L0 where the start determines the local minimum.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0023_initial_guess_in_physical_units
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0024

**SINDy.fit does not validate the length of feature_names**

- **status**: confirmed
- **capability_ids**: MOD-08
- **source_finding**: CA-5.11
- **upstream_location**: pysindy/_core.py:403 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0024.py`
- **expected_independent**: 3 state columns but 2 names: the input is inconsistent and should be rejected at fit.
- **observed**: fit succeeds; equations() and print() later raise IndexError: list index out of range.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: The error surfaces far from its cause (at reporting time, possibly after long fits), and partially wrong names could mislabel equations if the lists happened to align.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0024_feature_names_length
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0025

**Prox/regularization guard rejects NumPy scalar weights (np.float32, np.int64)**

- **status**: confirmed
- **capability_ids**: UTL-09
- **source_finding**: TH 5.4
- **upstream_location**: pysindy/utils/base.py:161-169 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0025.py`
- **expected_independent**: Soft threshold prox_{0.1||.||_1}([0.3, -2, 0.05]) = [0.2, -1.9, 0] by hand; the weight's NumPy scalar type is irrelevant.
- **observed**: get_prox('l1')(x, np.float32(0.1)) and get_regularization('l1') raise ValueError: 'regularization_weight' must be a scalar (also np.int64(1)); np.float64 works because it subclasses float.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Penalty weights computed in float32 (e.g. from GPU or config arrays) crash; the status of the finding moves from HYPOTHESIS (user-visible) to confirmed.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0025_prox_numpy_scalar_weights
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0026

**sklearn clone/get_params fail for CustomLibrary, PDELibrary, ParameterizedLibrary and SINDyPILibrary**

- **status**: confirmed
- **capability_ids**: LIB-15, PDE-01, LIB-17, IMP-01, INT-01
- **source_finding**: LD-C9
- **upstream_location**: pysindy/feature_library/custom_library.py:92-104 (v2.1.0) and the other constructors
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0026.py`
- **expected_independent**: sklearn's clone requires every __init__ argument to be stored under its own name (estimator contract).
- **observed**: clone raises AttributeError for all four: CustomLibrary (library_functions), PDELibrary (is_uniform), ParameterizedLibrary (feature_library), SINDyPILibrary (library_functions). On main PDELibrary is fixed (9f7963b); the others still fail.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Models with these libraries cannot be used in GridSearchCV, cross-validation or any tool that clones estimators.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0026_configs_copy_and_round_trip
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0027

**Refitting a TensoredLibrary on data with more inputs silently drops the new inputs**

- **status**: confirmed
- **capability_ids**: LIB-04
- **source_finding**: LD-C15
- **upstream_location**: pysindy/feature_library/base.py:414-418 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0027.py`
- **expected_independent**: For 3 inputs, P(degree 1, no bias) x Fourier(1) has 3*6 = 18 columns; P + Fourier has 3+6 = 9 (counted by hand).
- **observed**: TensoredLibrary refit after a 2-input fit gives 8 columns instead of 18 (inputs_per_library written on first fit). ConcatLibrary is not affected (9 = 9).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Reusing a tensored library object across datasets silently removes candidate terms, so true terms can never be selected.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0028

**Integer input gives integer (truncated) output from FiniteDifference and CustomLibrary**

- **status**: confirmed
- **capability_ids**: DIF-03, LIB-15, LIB-07
- **source_finding**: LD-C21
- **upstream_location**: pysindy/differentiation/finite_difference.py:247 (np.full_like) (v2.1.0); feature_library/custom_library.py transform
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0028.py`
- **expected_independent**: Central differences of x = k^2 on t = 3k by hand in float64: [0.667, 1.333, 2.0, 2.667]; exp(k/4) = [1.0, 1.284, 2.718].
- **observed**: FiniteDifference returns int64 [0, 1, 2, 2]; CustomLibrary(exp(a/4)) returns int64 [1, 1, 2]. Integer NaN fill is undefined. PolynomialLibrary also returns integers (exact unless overflow).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Integer-valued measurements (counts, pixel data) silently give truncated derivatives and features, and therefore wrong models.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0028_integer_input
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0029

**FiniteDifference docs: drop_endpoints docstring inverted and the d/order error message reversed**

- **status**: confirmed
- **capability_ids**: DIF-07, DIF-03
- **source_finding**: LD-C18, DIF-07
- **upstream_location**: pysindy/differentiation/finite_difference.py:36-38, 89-94 (v2.1.0)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0029.py`
- **expected_independent**: Observed behaviour: drop_endpoints=True yields 2 NaN endpoints, False yields 0; for d=4, order=1 the stencil size is 4, so the requirement is d < stencil_size.
- **observed**: Docstring says 'If False, endpoints will be set to np.nan'; the error says 'It is required that d >= stencil_size' (and writes 2 * (d + 1) // 2 with the wrong precedence).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Users following the docstring invert the flag and lose or keep boundary points unexpectedly.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0029_drop_semantics_match_docs
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0030

**FiniteDifference non-uniform-path weights carry hundreds of eps of error (unscaled Vandermonde solve)**

- **status**: confirmed
- **capability_ids**: DIF-03, DIF-04
- **source_finding**: LD-C20
- **upstream_location**: pysindy/differentiation/finite_difference.py:96-118 (v2.1.0)
- **classification**: numerical ambiguity
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0030.py`
- **expected_independent**: Exact weights from a rational-arithmetic Vandermonde solve (offsets in units of h); a float64 solve in units of h is accurate to 4e-15.
- **observed**: order=8, d=2, h=1e-4: max weight error 1.2e-13 in units of h^-2 (543 eps; the audit quoted ~1000). The error is amplified by 1/h^d in the derivative. Pass criterion (>300 eps and >10x the scaled solve) was fixed after the first run, see notes.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Sets an avoidable round-off floor on high-order derivatives at fine resolution; matters for convergence studies, not for typical SINDy accuracy.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0030_weights_accurate_to_a_few_eps
- **verified_by**: registry-agent, independent-verifier-1
- **notes**: The 300-eps threshold was chosen after seeing the first measurement; the stronger, threshold-free statement is the comparison with the scaled solve (30x).

### BUG-0031

**SINDy.coefficients() docstring states the shape transposed**

- **status**: disputed
- **capability_ids**: MOD-04
- **source_finding**: MOD-04 (CA 2)
- **upstream_location**: pysindy/_core.py:134-145 (v2.1.0)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0031.py`
- **expected_independent**: A fitted 3-state model with a 10-term library: the coefficient matrix is (n_targets, n_library_terms) = (3, 10).
- **observed**: Docstring: 'coef: np.ndarray, shape (n_input_features, n_output_features) ... Equivalent to Xi^T'; the returned array is (3, 10), i.e. (n_targets, n_features).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Users following the docstring transpose the matrix and attach coefficients to the wrong library terms when post-processing.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0031_coefficient_shape_documented_correctly
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0032

**SR3.objective_history does not hold the SR3 objective F(w, u)**

- **status**: confirmed
- **capability_ids**: OPT-16
- **source_finding**: OPT-16 (OP 3, E5)
- **upstream_location**: pysindy/optimizers/sr3.py:262-268 (v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0032.py`
- **expected_independent**: F(w,u) = 1/2||y - Xw||^2 + lam R(u) + 1/(2nu)||w-u||^2 evaluated by hand on the returned coef_full_ / coef_ (L1, lam=5): 3.556429.
- **observed**: objective_history[-1] = 11.101999, which equals 1/2||y-Xw||^2 + (lam/2) R(w) + 1/(2nu)||w-u||^2: R is evaluated on the dense w and lam is halved.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Convergence or objective comparisons made from objective_history (e.g. across lam, nu or regularizers) are wrong; for L0 the reported value counts nonzeros of the dense iterate.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0032_sr3_objective_is_f
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0033

**Optimizer fit reads y.ndim before converting, so a list y raises AttributeError**

- **status**: confirmed
- **capability_ids**: OPT-01, INT-05
- **source_finding**: OP-B-28
- **upstream_location**: pysindy/optimizers/base.py:207 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0033.py`
- **expected_independent**: np.linalg.lstsq(X, np.asarray(y)) solves the same problem ([1, 0, -2]).
- **observed**: STLSQ.fit(X, list_y) raises AttributeError: 'list' object has no attribute 'ndim'. main: fixed (list y accepted).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: NOT_REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Minor: optimizers used as standalone sklearn regressors reject array-likes that sklearn accepts.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0033_list_targets
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0034

**WrappedOptimizer defaults to unbias=True and silently replaces a Lasso solution by OLS on its support**

- **status**: confirmed
- **capability_ids**: OPT-27, OPT-28
- **source_finding**: OPT-27 (OP 3, CONF by reading)
- **upstream_location**: pysindy/optimizers/wrapped_optimizer.py:30-32, base.py:150 (v2.1.0)
- **classification**: convention mismatch
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0034.py`
- **expected_independent**: ISTA on sklearn's Lasso objective (1/2n)||y-Xw||^2 + alpha||w||_1 gives [1.672, 0, 0, -0.717, 0, 0]; OLS on that support gives [1.997, 0, 0, -0.992, 0, 0].
- **observed**: WrappedOptimizer(Lasso(alpha=0.3)).coef_ = [1.997, 0, 0, -0.992, 0, 0], the OLS refit. The class docstring says it 'allows unbiasing' but does not say it is on by default.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Anyone comparing 'Lasso through PySINDy' with Lasso elsewhere (or studying shrinkage) gets a different estimator; benchmark rows labelled Lasso are really Lasso-support + OLS.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0034_lasso_not_silently_refit
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0035

**GridSearchCV(SINDy).fit(x, t=dt) yields all-NaN scores and an arbitrary best_params_**

- **status**: confirmed
- **capability_ids**: INT-03, MOD-07
- **source_finding**: CA-5.6
- **upstream_location**: pysindy/_core.py:442-494 (score requires t; v2.1.0)
- **classification**: reference bug
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0035.py`
- **expected_independent**: Each candidate (threshold 0.01 or 0.5) has a finite held-out R^2; threshold 0.01 recovers x0'=x1, x1'=-x0.
- **observed**: mean_test_score = [nan, nan]; best_params_ = {'optimizer__threshold': 0.01} chosen arbitrarily; only sklearn's 'Scoring failed' warnings (6) signal the problem (score is called with t=None).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Hyperparameter searches run in the natural way silently select the first grid point; the supported route (t in the y slot) only works for one trajectory with an array t.
- **upstream_issue**: none found
- **regression_test**: n/a: no scikit-learn estimator API (Q-04); GridSearchCV cannot be used silently
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0036

**SpectralDerivative silently assumes uniform spacing for a non-uniform t array**

- **status**: confirmed
- **capability_ids**: DIF-10, DAT-03
- **source_finding**: CA-5.14, LD-C12
- **upstream_location**: pysindy/differentiation/spectral_derivative.py:49-50 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0036.py`
- **expected_independent**: sin(t) on 128 sorted random points in [0, 2pi): analytic derivative cos(t); FiniteDifference (non-uniform) error 1.7e-3.
- **observed**: SpectralDerivative max error 1.37, no warning; it uses t[1]-t[0] as the spacing.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Irregularly sampled data differentiated spectrally give wrong derivatives and wrong models with no diagnostic.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0037

**utils.lorenz uses beta=2.66667 instead of 8/3**

- **status**: confirmed
- **capability_ids**: UTL-14
- **source_finding**: CA-5.18
- **upstream_location**: pysindy/utils/odes.py:71,85 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0037.py`
- **expected_independent**: Canonical Lorenz (1963) beta = 8/3; at x=(1,2,3) z' = 2 - 8 = -6 exactly.
- **observed**: Default beta = 2.66667 (relative error 1.25e-6); z' = -6.00001.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Tests or benchmarks that check recovery of 8/3 have a built-in 1.25e-6 error floor and can misattribute it to the method.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0038

**utils.mhd: the 4th equation damps x4 where the pattern of the other terms implies x3 (intent unverified)**

- **status**: hypothesis
- **capability_ids**: UTL-15
- **source_finding**: CA-5.18
- **upstream_location**: pysindy/utils/odes.py:120 (v2.1.0)
- **classification**: unresolved
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0038.py`
- **expected_independent**: By the pattern of the dissipative terms (-2nu x0, -5nu x1, -9nu x2 | -2mu x3?, -5mu x4, -9mu x5) the x3 equation should contain -2 mu x3; with only x3=1 and mu=1 that gives -2.
- **observed**: d(x3)/dt = 0.0: the code multiplies x[4]. The text is confirmed; whether it is a typo against the source model (Carbone and Veltri MHD) is a hypothesis.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Only matters for mu != 0 (default 0); then the reference system would have the wrong dissipation structure.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Status kept as hypothesis: the reproducer confirms what the code computes, not the intended model; needs the original MHD reference.

### BUG-0039

**AxesArray loses its axis metadata through pickle**

- **status**: confirmed
- **capability_ids**: UTL-01, INT-07
- **source_finding**: CA-5.9
- **upstream_location**: pysindy/utils/_axes.py:208 (class lacks __reduce__/__setstate__; v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0039.py`
- **expected_independent**: The pickle contract: a round trip should reproduce the object; copy.deepcopy keeps axes {'ax_time': 0, 'ax_coord': 1}.
- **observed**: pickle.loads(pickle.dumps(a)).axes raises AttributeError (the axis map is lost). Still present on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Multiprocessing or caching of intermediate AxesArray data fails; fitted SINDy models are unaffected because they store no AxesArray.
- **upstream_issue**: possibly related (title match only): #456 Make models guaranteed pickleable
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0040

**deeptime SINDyModel.print() fails: feature_names is never set**

- **status**: confirmed
- **capability_ids**: INT-09
- **source_finding**: CA-5.10
- **upstream_location**: pysindy/deeptime.py:164-185 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0040.py`
- **expected_independent**: The fitted model's coefficients are correct ([[0,0,1],[0,-1,0]] for x0'=x1, x1'=-x0), so print() has everything it needs.
- **observed**: SINDyModel.print() raises AttributeError: 'SINDyModel' object has no attribute 'feature_names'; predict works.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: The deeptime-compatible API cannot display the identified equations.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0041

**DiscreteSINDy.simulate rejects a list u although the docstring allows it**

- **status**: confirmed
- **capability_ids**: DSC-04
- **source_finding**: CA-5.12
- **upstream_location**: pysindy/_core.py:1051 (v2.1.0)
- **classification**: documentation defect
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0041.py`
- **expected_independent**: Independent recursion x_{k+1} = 0.5 x_k + u_k; with an array u simulate matches it to 5e-16.
- **observed**: Docstring: 'A list (with len(u) == t) or array'; a list u raises TypeError: list indices must be integers or slices, not tuple.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: Documented usage crashes; minor.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0042

**DiscreteSINDy.simulate rejects a NumPy integer number of steps**

- **status**: confirmed
- **capability_ids**: DSC-04
- **source_finding**: CA-5.8
- **upstream_location**: pysindy/_core.py:1023 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0042.py`
- **expected_independent**: x_{k+1} = 0.9 x_k; simulate(x0, 10) matches 0.9**k to 1.7e-15.
- **observed**: simulate(x0, np.int64(10)) raises ValueError: t must be an integer (isinstance(t, int)).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: Step counts computed with NumPy (len of arrays, np.sum) crash.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0043

**A single trajectory given as a nested Python list fails with AttributeError**

- **status**: confirmed
- **capability_ids**: DAT-01, DAT-04
- **source_finding**: CA 3.1 (P11b)
- **upstream_location**: pysindy/_core.py:1086 (list taken as multiple trajectories; v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0043.py`
- **expected_independent**: The same data as an ndarray recover x0'=x1, x1'=-x0 to 1.6e-5.
- **observed**: x.tolist() is treated as a list of 1-D trajectories and fails with AttributeError: 'list' object has no attribute 'shape'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Unclear error for a common input form; the ambiguity between 'list of rows' and 'list of trajectories' is not documented.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0043_nested_list_is_refused_not_misread
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0044

**Shipped example notebooks call constructors with keyword arguments the installed API rejects**

- **status**: confirmed
- **capability_ids**: INT-12
- **source_finding**: REF-0003
- **upstream_location**: examples/*.ipynb (v2.1.0 export; main clone)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0044.py`
- **expected_independent**: Static scan of code cells: every top-level keyword passed to SINDy/SR3/PDELibrary/WeakPDELibrary/SINDyEstimator is checked against inspect.signature of the installed class.
- **observed**: v2.1.0: 7 notebooks (4, 6, 9, 10, 12, 13, 15) pass v1-only keywords (SR3(threshold=, thresholder=, nu=), SINDy(feature_names=, t_default=), PDELibrary(library_functions=, function_names=), ...). main: 5 notebooks (10 and 12 were removed). PINNED_REFERENCE recorded 6 v1 failures plus 13_ensembling failing earlier on a removed sklearn argument; the scan shows 13_ensembling also contains v1 keywords.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: Users copying the official examples hit TypeErrors or port them incorrectly (e.g. SR3 threshold vs reg_weight_lam = threshold^2/(2 nu)).
- **upstream_issue**: possibly related (title match only): #256 example notebook 9_sindypi_with_sympy cannot be run; #478 tutorial 10 TypeError PDELibrary unexpected keyword argument
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0045

**main: WeakSINDy.fit validates u but never uses it, and labels a state column as u0**

- **status**: confirmed
- **capability_ids**: PDE-M1
- **source_finding**: CA-7.3.3
- **upstream_location**: main c4421fc pysindy/_weak.py:492 (absent in v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0045.py`
- **expected_independent**: Simulated x0' = -x0 + sin(2t), x1' = x0 - x1 (SciPy, rtol 1e-10): the true model needs a u0 term; a degree-1 library on [x0, x1, u0] has 4 columns.
- **observed**: main: n_features_in_=2, n_control_features_=1, names ['1', 'x0', 'u0'] for 3 columns, i.e. state x1 is labelled u0, and the control never enters the regression. Not applicable to v2.1.0 (no WeakSINDy).
- **affected_versions**: v2.1.0: NOT_APPLICABLE, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: Weak-form models of forced systems are silently fitted without the forcing and printed with wrong labels.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0046

**main: WeakSINDy.set_params(optimizer__threshold=...) does not reach the optimizer**

- **status**: confirmed
- **capability_ids**: PDE-M1, INT-01
- **source_finding**: CA-7.3.4
- **upstream_location**: main c4421fc pysindy/_weak.py:412-416 (absent in v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0046.py`
- **expected_independent**: sklearn nested-parameter contract: optimizer.threshold should become 0.5.
- **observed**: main: optimizer.threshold stays 0.1; a stray attribute optimizer__threshold = 0.5 is created.
- **affected_versions**: v2.1.0: NOT_APPLICABLE, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: GridSearchCV over WeakSINDy optimizer parameters silently evaluates a single configuration.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0047

**main: WeakSINDy.fit replaces self.feature_library by its flattened form**

- **status**: confirmed
- **capability_ids**: PDE-M1
- **source_finding**: CA-7.3.5
- **upstream_location**: main c4421fc pysindy/_weak.py:574 (absent in v2.1.0)
- **classification**: reference bug
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0047.py`
- **expected_independent**: sklearn contract: fit does not modify constructor parameters.
- **observed**: main: feature_library is a PolynomialLibrary before fit and a ConcatLibrary after (a different object).
- **affected_versions**: v2.1.0: NOT_APPLICABLE, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: clone/get_params/refit see a different estimator than the user built; refits can change term ordering.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0048

**main: ParallelImplicitSINDy.fit with u on a single trajectory raises**

- **status**: confirmed
- **capability_ids**: IMP-M1
- **source_finding**: CA-7.3.6
- **upstream_location**: main c4421fc pysindy/_sindypi.py:155 (absent in v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0048.py`
- **expected_independent**: A control array with u.shape[0] == x.shape[0] is valid input for SINDy.fit.
- **observed**: main: fit(x, t=dt, u=u) raises ValueError: u must be a Sequence; without u it works.
- **affected_versions**: v2.1.0: NOT_APPLICABLE, main@c4421fc: REPRODUCED, v2.0.0: NOT_APPLICABLE
- **scientific_impact**: Implicit SINDy with control inputs is unusable on single trajectories.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0049

**EnsembleOptimizer keeps coef_list across fits and writes n_subset back**

- **status**: confirmed
- **capability_ids**: ENS-01
- **source_finding**: CA-5.4, OP-B-13
- **upstream_location**: pysindy/optimizers/base.py:385,390-395,435 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0049.py`
- **expected_independent**: Each fit should aggregate its own 5 models; the second dataset's truth is [0, 0, 0, 3].
- **observed**: After a second fit len(coef_list) = 10 (5 stale models) and the median is [0.5, 0, 0, 1.5]; n_subset becomes 1000 after the first fit and is reused for the 200-row refit. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Refitting an ensemble (e.g. in a loop over noise levels) silently mixes models from previous datasets, giving wrong coefficients and inclusion probabilities.
- **upstream_issue**: possibly related (title match only): #325 [BUG] Ensemble-Sindy coefficients are wrong?
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0050

**EnsembleOptimizer accepts n_candidates_to_drop == n_features and then crashes**

- **status**: confirmed
- **capability_ids**: ENS-02
- **source_finding**: OP-B-13
- **upstream_location**: pysindy/optimizers/base.py:405 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0050.py`
- **expected_independent**: Dropping all 4 of 4 library columns leaves an empty problem; the guard should reject n_candidates_to_drop >= n_features.
- **observed**: The guard checks only '>'; fit fails deep inside sklearn with ValueError: Found array with 0 sample(s) (main: 0 feature(s)).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Unclear failure mode for an edge case of library bagging; minor.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0051

**SpectralDerivative discards the imaginary part of complex input and truncates integer input**

- **status**: confirmed
- **capability_ids**: DIF-10
- **source_finding**: LD-C12
- **upstream_location**: pysindy/differentiation/spectral_derivative.py:63-70 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0051.py`
- **expected_independent**: d/dt e^{it} = i e^{it} analytically (max error of a correct FFT derivative ~1e-14); for integer input the float FFT derivative computed by hand with numpy.fft is the reference.
- **observed**: v2.1.0 and main: complex input returns complex128 but max |d - i z| = 1.0 (the `x.dtype is complex` test is always False, so .real is taken); integer input round(10 sin t) returns int64 with max error 0.917 vs the float FFT derivative.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Complex-valued fields (e.g. Schroedinger/Ginzburg-Landau data) get a real-only derivative and integer-valued measurements get truncated derivatives, so the regression target is silently wrong.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0052

**FiniteDifference(periodic=True) fails for odd order (crash for order=1, NaN for order=3)**

- **status**: confirmed
- **capability_ids**: DIF-08
- **source_finding**: LD-C1
- **upstream_location**: pysindy/differentiation/finite_difference.py:156-180 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0052.py`
- **expected_independent**: A periodic centred stencil covers every grid point, so the derivative of sin t over a full period must be finite everywhere with error O(h^order) vs analytic cos t.
- **observed**: v2.1.0 and main: order=1 raises ValueError (shape mismatch (0,1) vs (1,1)); order=3 returns one NaN (x_dot[-2]); even orders are fine (order 2 error 1.6e-3, order 4 3.1e-6).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Users of periodic PDE data with odd stencil orders get a crash or a NaN that is later dropped as a sample, silently removing a grid point from the regression.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Run via the public __call__ so it works on main's AxesArray t wrapping.

### BUG-0053

**GeneralizedLibrary tensored feature names are the literal string 'x{k}'**

- **status**: confirmed
- **capability_ids**: LIB-05, LIB-17
- **source_finding**: LD-C2
- **upstream_location**: pysindy/feature_library/generalized_library.py:274 (v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0053.py`
- **expected_independent**: Names must be built from the input names x0..x2; '{k}' in an output name can only come from a missing f-string prefix.
- **observed**: v2.1.0: names end with ['x{k} sin(1 x{k})', 'x{k} cos(1 x{k})']. main @ c4421fc: names are 'x2 sin(1 x2)' etc. (NOT reproduced through this call path), although the un-prefixed literal is still present at main generalized_library.py:271.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: NOT_REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Every ParameterizedLibrary/SINDy-CP model printed without explicit feature names shows meaningless 'x{k}' terms, so equations cannot be read or compared by name.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1
- **notes**: Audit said 'master: present'; the line is present on main but no longer reached by get_feature_names() without input_features.

### BUG-0054

**GeneralizedLibrary ignores exclude_libraries in n_output_features_; weak/strong mixing guard is dead**

- **status**: confirmed
- **capability_ids**: LIB-05, LIB-06, LIB-17
- **source_finding**: LD-C3
- **upstream_location**: pysindy/feature_library/generalized_library.py:192-196, 290-307 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0054.py`
- **expected_independent**: n_output_features_ must equal the number of columns transform() returns (counted directly from the output array).
- **observed**: v2.1.0 and main: ParameterizedLibrary(num_features=2, num_parameters=1) reports n_output_features_=20 while transform returns 12 columns; GeneralizedLibrary([WeakPDELibrary, PolynomialLibrary]) constructs without error (has_weak/has_nonweak look for a nonexistent libraries_ attribute).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Code that sizes arrays or interprets coefficients from n_output_features_ (e.g. pysindy.deeptime) is wrong for SINDy-CP models, and invalid weak+strong mixtures are not rejected.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0055

**PDELibrary(implicit_terms=True) names every derivative axis 't'**

- **status**: confirmed
- **capability_ids**: IMP-04
- **source_finding**: LD-C4
- **upstream_location**: pysindy/feature_library/pde_library.py:228 (v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0055.py`
- **expected_independent**: With one spatial and one temporal axis the names must contain one spatial derivative x0_1 and one time derivative x0_t; the condition `(axis == ax_time,)` is a 1-tuple and therefore always truthy.
- **observed**: v2.1.0: ['x0', 'x0_t', 'x0_t', 'x0x0_t', 'x0x0_t'] (x0_1 mislabelled x0_t). main: NOT_APPLICABLE (implicit_terms removed from PDELibrary).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: NOT_APPLICABLE, v2.0.0: REPRODUCED
- **scientific_impact**: Implicit SINDy-PI/PDE models print spatial-derivative terms as time derivatives, so a discovered equation is misread.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0056

**WeakPDELibrary crashes with user multiindices, with set_params, and with sklearn clone**

- **status**: confirmed
- **capability_ids**: PDE-09, PDE-10, PDE-12
- **source_finding**: LD-C5
- **upstream_location**: pysindy/feature_library/weak_pde_library.py:208-221 (unbound local `multiindices`); is_uniform/periodic not stored (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0056.py`
- **expected_independent**: multiindices=[[1]] is a valid documented argument and sklearn clone/set_params must work on any constructed estimator.
- **observed**: v2.1.0: multiindices=[[1]] -> UnboundLocalError; set_params(K=7) -> UnboundLocalError; clone -> AttributeError: no attribute 'is_uniform'. main: all three raise UnboundLocalError.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Weak-form models cannot be grid-searched or cloned, and custom derivative sets cannot be specified at all.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0057

**WeakPDELibrary subdomain resampling raises ValueError on numpy>=2 for coarse grids**

- **status**: confirmed
- **capability_ids**: PDE-08
- **source_finding**: LD-C6
- **upstream_location**: pysindy/feature_library/weak_pde_library.py:309-315 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0057.py`
- **expected_independent**: Assigning a size-1 array into a scalar slot is an error on numpy>=2; a valid configuration should construct or raise a clear parameter error.
- **observed**: numpy 2.4.6, v2.1.0 and main: N=10,15,20 -> 10/10 seeds raise 'ValueError: setting an array element with a sequence.'; N=25 -> 0/10.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Any axis with fewer than ~21 points under the default H_xt = L/20 (common for spatial axes) cannot be used with the weak form on current numpy.
- **upstream_issue**: #335 [BUG] WeakSindy gets stuck in infinite loop (closed; same resampling loop, older-numpy symptom)
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0058

**SINDyPILibrary pairs x_dot function names in reverse order**

- **status**: confirmed
- **capability_ids**: IMP-01
- **source_finding**: LD-C7
- **upstream_location**: pysindy/feature_library/sindy_pi_library.py:233,254 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0058.py`
- **expected_independent**: Each column is compared with an independent np.gradient (2nd-order, edge_order=2) estimate of x_dot and its square.
- **observed**: v2.1.0 and main: names ['x0', 'x0_dot^2', 'x0_dot', ...]; the column labelled 'x0_dot^2' equals x_dot (max diff 1.4e-14) and the one labelled 'x0_dot' equals x_dot^2 (7.0e-14).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: SINDy-PI implicit models printed with these names attribute coefficients to the wrong x_dot terms, so the identified implicit equation is wrong as written.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0059

**SINDyPILibrary crashes when only one function family is given**

- **status**: confirmed
- **capability_ids**: IMP-01
- **source_finding**: LD-C8
- **upstream_location**: pysindy/feature_library/sindy_pi_library.py:298,306 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0059.py`
- **expected_independent**: The constructor contract requires 'at least one' of library_functions / x_dot_library_functions, so either alone is valid input.
- **observed**: v2.1.0 and main: library_functions only -> TypeError: object of type 'NoneType' has no len(); x_dot_library_functions only -> AttributeError: no attribute 'n_output_features_'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Users cannot build an x-only or x_dot-only implicit library without supplying dummy functions.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0060

**WeakPDELibrary(p=0) silently gives an all-zero weak time-derivative target**

- **status**: confirmed
- **capability_ids**: PDE-08, PDE-11
- **source_finding**: LD-C10
- **upstream_location**: pysindy/feature_library/weak_pde_library.py:252-256 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0060.py`
- **expected_independent**: With phi == 1 the cell integral of u_t is u(c+H)-u(c-H) = 2 sin(H) cos(c) >= 0.054 for sin t on [0,1]; integration by parts in time requires phi to vanish at the cell boundary (p >= 1).
- **observed**: v2.1.0 and main: p=0 accepted; convert_u_dot_integral(sin t) = [0, 0, 0, 0, 0].
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: A weak SINDy fit with p=0 regresses features against a zero target and returns the zero model or noise, with no warning.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0061

**SINDyDerivative inside PDELibrary ignores the derivative order d**

- **status**: confirmed
- **capability_ids**: PDE-04, DIF-12
- **source_finding**: LD-C13
- **upstream_location**: pysindy/feature_library/pde_library.py:343-347; pysindy/differentiation/sindy_derivative.py:77 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0061.py`
- **expected_independent**: For u = sin x on a periodic grid, u_xx = -sin x and u_x = cos x analytically.
- **observed**: v2.1.0 and main: the column named x0_11 has max |col - u_xx| = 1.41 and max |col - u_x| = 8.6e-15, i.e. it is a first derivative (d is swallowed into **kwargs).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: PDE models built with SINDyDerivative (spectral or other kinds) use u_x wherever u_xx (or higher) is named, so e.g. diffusion terms are fitted to the wrong feature.
- **upstream_issue**: #472 [BUG] SINDyDerivative does not handle PDEs (closed)
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0062

**SINDyDerivative() without kind raises KeyError; set_params(save_smooth=...) raises KeyError('kwargs')**

- **status**: confirmed
- **capability_ids**: DIF-11
- **source_finding**: LD-C13
- **upstream_location**: pysindy/differentiation/sindy_derivative.py:56,77 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0062.py`
- **expected_independent**: A default-constructible estimator must either work or raise a clear parameter error; sklearn set_params of a constructor argument returns self.
- **observed**: v2.1.0 and main: SINDyDerivative()(x, t) -> KeyError: 'kind'; SINDyDerivative(kind='finite_difference', k=1).set_params(save_smooth=False) -> KeyError: 'kwargs'.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Grid searches over SINDyDerivative parameters fail, and the default constructor is a trap with an opaque error.
- **upstream_issue**: #207 BUG: SINDyDerivative set_params() missed sklearn interface (closed PR; defect persists)
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0063

**WeakPDELibrary transforms trajectories whose length differs from spatiotemporal_grid without error**

- **status**: confirmed
- **capability_ids**: PDE-08
- **source_finding**: LD-C14
- **upstream_location**: pysindy/feature_library/weak_pde_library.py:758 (transform; no shape check) (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0063.py`
- **expected_independent**: A 200-sample trajectory cannot be integrated against weights built for a 100-point grid; the only correct behaviour is an error.
- **observed**: v2.1.0 and main: transform of a 200-point trajectory on a 100-point grid returns shape (10, 1) with no error or warning (cells index only the first 100 samples).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Weak features for test/validation trajectories of a different length are computed on the wrong time scale, giving silently wrong scores or refits.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0064

**Weak test-function integrals lose accuracy for large p (binomial-expansion cancellation)**

- **status**: confirmed
- **capability_ids**: PDE-08
- **source_finding**: LD-C19
- **upstream_location**: pysindy/feature_library/weak_pde_library.py:528-543 (_phi_int) (v2.1.0)
- **classification**: numerical ambiguity
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0064.py`
- **expected_independent**: Exact integral of (1-x^2)^p over [-1,1] = sqrt(pi) Gamma(p+1)/Gamma(p+3/2) (computed with math.lgamma).
- **observed**: v2.1.0 and main: relative error 1.4e-15 at p=4, 2.5e-13 at p=16, 2.5e-8 at p=32 (claim: 7.6e-13 / 2.5e-8 for the weight sum).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: High-p test functions (sometimes chosen for smoothness) carry 1e-8 relative quadrature error, which can exceed the noise floor in clean-data weak-SINDy studies.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Criterion: rel error at p=32 > 1e-10 and > 1000x the p=4 error.

### BUG-0065

**FROLS model-selection loss cumulates over targets, not over selection steps**

- **status**: confirmed
- **capability_ids**: OPT-24, OPT-31
- **source_finding**: OP-B-2
- **upstream_location**: pysindy/optimizers/frols.py:255 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0065.py`
- **expected_independent**: Per-target invariance: the loss of target k must not depend on other targets; the residual fraction after i+1 selections is 1 - sum_{j<=i} ERR[j,k] (cumsum over steps, axis 0). Checked by fitting target 1 jointly and alone, and by comparing loss_ columns with ERR_global by hand.
- **observed**: X~N(0,1) 200x3, Y=[X@[1,0,0], X@[1,2,3]]: target-1 loss jointly [1.6082, 0.3107, 0.081] vs alone [0.6082, 0.3107, 0.081]; loss_[:,1]-loss_[:,0] == ERR_global[:,1] exactly (cumsum over axis 1 = targets). Loss is cumulative error reduction, not residual. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: FROLS model selection (kappa path) picks a different model for one equation depending on which other equations are fitted alongside it, and with kappa=None argmin favours the step with the smallest error reduction rather than the smallest residual.
- **upstream_issue**: none found (related: #191 FROLS NaN entries, #193 dependent columns; different defects)
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0066

**FROLS never returns the full selected model and drops the last selected term**

- **status**: confirmed
- **capability_ids**: OPT-24, OPT-31
- **source_finding**: OP-B-3
- **upstream_location**: pysindy/optimizers/frols.py:227-236 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0066.py`
- **expected_independent**: Exact least squares (numpy lstsq) on noise-free y = 1*x0 + 2*x1 + 3*x2 gives [1, 2, 3].
- **observed**: FROLS(max_iter=10).coef_ = [0, 1.9831, 2.9048]; history_ nnz = [0, 1, 2] (history_[i] uses A[:i,:i], g[:i], so the model containing all i+1 selected terms is never stored). Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: On well-posed, noise-free data FROLS returns a wrong model missing a true term, with biased remaining coefficients; any benchmark using FROLS as a reference inherits this.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0067

**SSR forces the same number of terms in every equation**

- **status**: confirmed
- **capability_ids**: OPT-23, OPT-30
- **source_finding**: OP-B-4
- **upstream_location**: pysindy/optimizers/ssr.py:219-258 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0067.py`
- **expected_independent**: Lorenz has 2, 3, 2 terms per equation (analytic). Exact derivatives from the RHS and a hand-built degree-2 library; checked count_nonzero per row for coef_ and every history_ entry.
- **observed**: SSR default, kappa=1e-3 and criteria='model_residual' all return nnz [3,3,3]; every history_ entry has equal nnz across targets (one term removed from every target per step, single ind_best), so [2,3,2] is unreachable. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Systems whose equations have different sparsity (almost all) cannot be identified exactly by SSR: some equations get spurious terms or lose true ones.
- **upstream_issue**: none found (related: #532 SSR always picks the first model, fixed by #559; different defect)
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0068

**STLSQ sparse_ind crashes with the default unbias=True or an ndarray value**

- **status**: confirmed
- **capability_ids**: OPT-10
- **source_finding**: OP-B-5
- **upstream_location**: pysindy/optimizers/stlsq.py:292,297 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0068.py`
- **expected_independent**: Hand-written sequential thresholding restricted to columns [1,2,3] on Lorenz (exact derivatives) converges and removes 4 sparse-column terms; a valid list or array of column indices should therefore yield a model.
- **observed**: STLSQ(threshold=0.1, sparse_ind=[1,2,3]).fit -> IndexError: index 9 is out of bounds for axis 0 with size 9 (_unbias); sparse_ind=np.array([1,2,3]) -> ValueError: truth value of an array is ambiguous (`if not self.sparse_ind`); unbias=False works. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: The documented partial-thresholding feature is unusable with default settings whenever it actually removes a term.
- **upstream_issue**: #424 [BUG] sparse_ind argument in stlsq.py is not working (closed; PR #385 'Fixed coef_ for sparse_indices') — defect persists in 2.1.0
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0069

**SR3 transposes an array reg_weight_lam in __init__, breaking get_params/clone**

- **status**: confirmed
- **capability_ids**: OPT-13
- **source_finding**: OP-B-8, TH-5.4
- **upstream_location**: pysindy/optimizers/sr3.py:192-193 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0069.py`
- **expected_independent**: sklearn estimator contract: get_params() must return constructor arguments unchanged, so clone() and Est(**get_params()) succeed.
- **observed**: reg_weight_lam (3,10) stored as (10,3); clone -> RuntimeError: Cannot clone object; SR3(**opt.get_params()).fit -> ValueError: Invalid shape for 'regularization_weight': (3, 10). Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Weighted SR3 cannot be used in GridSearchCV, pipelines or any tool that clones estimators; a manual reconstruct silently changes the weight layout.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0070

**clone() silently drops **kwargs hyperparameters of TrappingSR3 and SBR**

- **status**: confirmed
- **capability_ids**: OPT-20, OPT-26
- **source_finding**: OP-B-9
- **upstream_location**: pysindy/optimizers/trapping_sr3.py:221; pysindy/optimizers/sbr.py:101 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0070.py`
- **expected_independent**: sklearn contract: clone(est) has the same parameters as est.
- **observed**: clone(TrappingSR3(_n_tgts=3,_include_bias=True,reg_weight_lam=0.3,max_iter=7)): reg_weight_lam 0.3 -> 0.005, max_iter 7 -> 30. clone(SBR(max_iter=3)).max_iter = 20. No warning. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Hyperparameter searches, ensembles or cross-validation over TrappingSR3/SBR silently run default hyperparameters instead of the requested ones.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0071

**ConstrainedSR3 returns coef_ = prox(w) that violates the equality constraints**

- **status**: confirmed
- **capability_ids**: OPT-17
- **source_finding**: OP-B-12a
- **upstream_location**: pysindy/optimizers/_constrained_sr3.py:401 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0071.py`
- **expected_independent**: Constraint residual C xi - d computed by hand (feature-major flattening) on both returned arrays; a constrained fit must satisfy C xi = d for the coefficients used by predict.
- **observed**: Lorenz (noise 0.1), constraint xi_x[zz] = 0.05: residual on coef_ (used by predict) = -0.0500, on coef_full_ = -6.9e-18. The L0 prox (threshold 0.1) removes the constrained term. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Physical constraints (e.g. energy-preserving quadratic terms) imposed by the user are not satisfied by the model that is printed, predicted and simulated.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0072

**ConstrainedSR3 enforces constraints in normalized units when normalize_columns=True**

- **status**: confirmed
- **capability_ids**: OPT-17, OPT-03
- **source_finding**: OP-B-12b
- **upstream_location**: pysindy/optimizers/base.py:254-257 (rescale after constrained solve) (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0072.py`
- **expected_independent**: Residual |C xi - d| by hand on coef_full_; with constraint xi_x[y] = 10 the physical coefficient must be 10. If the constraint is applied to normalized coefficients, the returned value is 10/||theta_y|| = 0.0341.
- **observed**: normalize_columns=False: |C xi - d| = 2.3e-14; normalize_columns=True: 9.966 (coefficient 0.034 = 10/293.65). No warning. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Any constrained model fit with normalized columns silently violates the user's physical constraints by the column-norm factor.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0073

**ConstrainedSR3 inequality path returns violating or infeasible solutions without error**

- **status**: confirmed
- **capability_ids**: OPT-18
- **source_finding**: OP-B-12c
- **upstream_location**: pysindy/optimizers/_constrained_sr3.py:272-293 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0073.py`
- **expected_independent**: max(C xi - d) by hand on coef_; feasible requires <= 1e-6. The pair xi <= -1, xi >= 1 is infeasible by inspection.
- **observed**: Feasible constraint xi_x[x] <= -10.5 (default max_iter=30 passed to OSQP as its iteration cap): max(C xi - d) = +0.482. Infeasible pair: no exception, returned model violates by 10.60. Only cvxpy's generic 'Solution may be inaccurate' UserWarning; no infeasibility report. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Users imposing stability or sign constraints get models that violate them, and infeasible constraint sets are not detected.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0074

**TrappingSR3 construction resets the global NumPy RNG (np.random.seed(1))**

- **status**: confirmed
- **capability_ids**: OPT-20
- **source_finding**: OP-B-14
- **upstream_location**: pysindy/optimizers/trapping_sr3.py:344 (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0074.py`
- **expected_independent**: np.random.RandomState(123).rand(2)[1] = 0.286139 is the user's second draw after np.random.seed(123); RandomState(1) after 3 draws gives 0.302333.
- **observed**: After seed(123), one draw, TrappingSR3(_n_tgts=3): next draw 0.302333 (= seed(1) stream), not 0.286139. Default m0 = [-1.166, -0.559, -2.000], in [-2,0) while the docstring says [-1, 1]. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Constructing the optimizer (including inside clone/GridSearchCV) silently changes the random stream of the surrounding experiment (noise, bootstrap samples), so seeded studies are not reproducible as written.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0075

**TrappingSR3(constraint_separation_index=...) raises TypeError**

- **status**: confirmed
- **capability_ids**: OPT-20
- **source_finding**: OP-B-14
- **upstream_location**: pysindy/optimizers/trapping_sr3.py:241 (v2.1.0)
- **classification**: reference bug
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0075.py`
- **expected_independent**: hasattr(dict, key) is False for dict keys (Python semantics), so the user's kwarg is never read and is passed twice.
- **observed**: TypeError: ConstrainedSR3.__init__() got multiple values for keyword argument 'constraint_separation_index'. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: REPRODUCED
- **scientific_impact**: Combined user equality+inequality constraints with TrappingSR3 cannot be configured.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0076

**MIOSR ignores Gurobi status: a timed-out solve returns all-zero coefficients silently**

- **status**: confirmed
- **capability_ids**: OPT-25
- **source_finding**: OP-B-15
- **upstream_location**: pysindy/optimizers/miosr.py:230 (status unchecked), :169 (None target_sparsity) (v2.1.0)
- **classification**: reference bug
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0076.py`
- **expected_independent**: Least squares on the true Lorenz support gives 7 nonzero terms with max |coef| 28; a model with zero terms is not a solution, and Gurobi Status 9 = TIME_LIMIT.
- **observed**: MIOSR(target_sparsity=7, regression_timeout=1e-4): Gurobi Status 9, coef_ all zero, no warning or exception (4/4 runs). regression_timeout=0 instead raises GurobiError 'Unable to retrieve attribute X'. MIOSR(target_sparsity=None, group_sparsity=(2,3,2), constraint_lhs=...) -> TypeError: unsupported operand type(s) for -: 'int' and 'NoneType'. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: An MIOSR fit that hits its time limit (default 10 s, easily reached on larger libraries) yields an empty model indistinguishable from a legitimate 'no dynamics' result.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Timeout is wall-clock; on a much faster machine the 1e-4 s budget might still find a solution (would then be NOT_REPRODUCED for the timeout part).

### BUG-0077

**TrappingSR3 local objective counts the quadratic-energy term twice and omits the cubic term**

- **status**: confirmed
- **capability_ids**: OPT-21
- **source_finding**: OP-B-16
- **upstream_location**: pysindy/optimizers/trapping_sr3.py:515 (v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0077.py`
- **expected_independent**: Finite differences in 1/alpha and 1/beta isolate each term's weight; Q = 0.5*sum(Qijk^2) computed by hand from PQ_ and the (perturbed) coefficients, H = 0.5*sum of the symmetrized Qijk squared.
- **observed**: Objective change when 1/alpha doubles = 2.000 x Q (expected 1 x Q); change when 1/beta doubles = 0.0 while H = 0.215. Affects objective_history and verbose output only (not the iterates). Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Convergence diagnostics for local trapping models are wrong, so users monitoring the objective may misjudge convergence or the role of beta.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0078

**cvxpy-based optimizers crash with GurobiError when cvxpy auto-selects Gurobi**

- **status**: not-reproduced
- **capability_ids**: OPT-18, OPT-20
- **source_finding**: OP-B-17, REF-0002
- **upstream_location**: pysindy/optimizers/_constrained_sr3.py:272-277 (OSQP-only kwargs passed unconditionally) (v2.1.0)
- **classification**: unresolved
- **severity**: crash
- **minimal_reproducer**: `repro/BUG-0078.py`
- **expected_independent**: Feasible convex problems; fit must not raise. Default solver chosen by cvxpy recorded explicitly.
- **observed**: Pinned env (cvxpy 1.7.5 + gurobipy installed): cvxpy picks OSQP for these QPs; ConstrainedSR3 inequality and TrappingSR3(reg_weight_lam=0.1) fit without error. Not reproduced here; the code still passes max_iter/eps_abs/eps_rel unconditionally (by inspection), and REF-0002 observed GurobiError with cvxpy 1.10.0 + gurobipy 14.0.0. Same on main.
- **affected_versions**: v2.1.0: NOT_REPRODUCED, main@c4421fc: NOT_REPRODUCED, v2.0.0: untested
- **scientific_impact**: Results and success of constrained/trapping/PI fits depend on which solvers happen to be installed and on the cvxpy version; with newer cvxpy + gurobipy the fits crash.
- **upstream_issue**: none found (related: #303 gurobipy requirement, #483 SINDyPI/CVXPY issues on Windows)
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Environment-dependent: only the pinned env was tested; NOT_REPRODUCED here is expected.

### BUG-0079

**SINDyPI prints to stdout for every model and mutates model_subset during fit**

- **status**: confirmed
- **capability_ids**: IMP-02
- **source_finding**: OP-B-22
- **upstream_location**: pysindy/optimizers/sindy_pi.py:110,117 (v2.1.0)
- **classification**: reference bug
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0079.py`
- **expected_independent**: verbose=False should print nothing; fit must leave __init__ parameters unchanged (sklearn contract).
- **observed**: fit on 5 features with verbose=False prints 5 lines 'Model  i'; get_params()['model_subset'] None -> range(0, 5) after fit. Same on main (SINDyPI deprecated there).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: A refit or clone after a first fit is restricted to the stale model_subset, and stdout noise pollutes logs of batch experiments.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0080

**StableLinearSR3: trimming unusable, Hurwitz enforced instead of documented negative definiteness, eigs_history holds singular values**

- **status**: confirmed
- **capability_ids**: OPT-19
- **source_finding**: OP-B-23
- **upstream_location**: pysindy/optimizers/stable_linear_sr3.py:38,315,317 (v2.1.0)
- **classification**: documentation defect
- **severity**: robustness
- **minimal_reproducer**: `repro/BUG-0080.py`
- **expected_independent**: numpy.linalg: for w = [[-1,10],[0,-1]] Re eig = [-1,-1] (Hurwitz) but eig(sym(w)) = [-6, 4] (not negative definite); singular values of coef [0.099, 10.099] vs eigenvalues [-1, -1].
- **observed**: trimming_fraction=0.2 accepted by the constructor, fit raises AssertionError (sr3.py:249, _objective called without trimming_array). On exact data from a Hurwitz, non-normal A the returned w is Hurwitz but indefinite, contradicting the docstring 'w negative definite'. eigs_history[-1] equals the singular values, not eigenvalues. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Users reading eigs_history as a stability diagnostic see singular values (always positive), and the advertised energy-decay (negative-definite) guarantee does not hold.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0081

**Optimizer docstring/default mismatches: TrappingSR3 alpha_m, ConstrainedSR3 'Cw <= d'**

- **status**: confirmed
- **capability_ids**: OPT-20, OPT-17
- **source_finding**: OP-B-29
- **upstream_location**: pysindy/optimizers/trapping_sr3.py:119,309; pysindy/optimizers/_constrained_sr3.py:51,55 (v2.1.0)
- **classification**: documentation defect
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0081.py`
- **expected_independent**: Arithmetic: docstring says default alpha_m = 0.1*eta (0.2 for eta=2); an inactive inequality xi_x[x] <= 0 would leave xi_x[x] near -10 while equality forces 0.
- **observed**: TrappingSR3(eta=2).alpha_m = 0.02 (code 1e-2*eta). ConstrainedSR3 with only constraint_lhs/rhs enforces equality (xi_x[x] = 4.9e-14) while constraint_lhs/rhs docs describe Cw <= d; the constructor does warn 'Assuming equality constraints'. Same on main.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: Users following the docstrings pick a 10x different trapping step size than they believe, or get equality instead of inequality constraints.
- **upstream_issue**: none found
- **regression_test**: pending
- **verified_by**: registry-agent

### BUG-0082

**1-D input triggers a spurious AxesWarning from an invalid intermediate axis map**

- **status**: confirmed
- **capability_ids**: DAT-01, UTL-02
- **source_finding**: CA 3.1
- **upstream_location**: pysindy/utils/_axes.py:820-826 (comprehend_axes; v2.1.0)
- **classification**: reference bug
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `repro/BUG-0082.py`
- **expected_independent**: x = exp(-t) as a 1-D array; the fit is correct ([0, -1]), so any warning is noise.
- **observed**: v2.1.0: fit and predict emit 'AxesWarning: 2 axes labeled for array with 1 axes' on every call. main rejects 1-D x with TypeError ('Most arrays must be at least 2d'), so the warning is gone but 1-D input is no longer accepted.
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: NOT_REPRODUCED, v2.0.0: untested
- **scientific_impact**: Spurious warnings on every DiscreteSINDy / 1-D call train users to ignore warnings, including real ones.
- **upstream_issue**: none found
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0082_no_warning_on_1d_input
- **verified_by**: registry-agent, independent-verifier-1

### BUG-0083

**WrappedOptimizer.predict uses the inner regressor (before unbiasing, in normalized coordinates) while coefficients()/equations()/simulate() report the final coefficients**

- **status**: confirmed
- **capability_ids**: OPT-27, OPT-06, MOD-03
- **source_finding**: independent verification (VERIFICATION.md), M6 review M6-R12 (research/upstream/reviews/M6.md)
- **upstream_location**: pysindy/optimizers/wrapped_optimizer.py:48-49 (predict returns self.optimizer.predict, the MultiOutputRegressor fitted inside BaseOptimizer.fit on the possibly normalized columns, before unbiasing); used by SINDy.predict and by SINDy.simulate (pysindy/_core.py:608-609). v2.1.0 (tag 1edf3126) and main@c4421fc.
- **classification**: found during independent verification
- **severity**: silent-wrong-result
- **minimal_reproducer**: `repro/BUG-0083.py`
- **expected_independent**: Linear system x' = A x (exact matrix-exponential samples, columns scaled 1 and 50), PolynomialLibrary(degree=1, include_bias=False) so Θ(x) = x (feature names checked); the prediction of the reported model is x @ coefficients().T, computed by hand. REPRODUCED if SINDy.predict differs from it by > 1e-6 of the derivative scale.
- **observed**: v2.1.0: WrappedOptimizer(ElasticNet(alpha=0.1)) with the default unbias=True: max |predict - x @ coef.T| = 11 (derivative scale 200, 5.5 %); WrappedOptimizer(Ridge(alpha=1e-3), normalize_columns=True): 1.42e4 (71x the derivative scale). In both, coefficients() is within 0.013 of the truth. Probe p15 (noisy Lorenz, degree 2): predictions differ from those of the identical coefficients by 7.64 (ElasticNet), 1.09 (Lasso), 0.294 (SR3), 0.155 (Ridge with intercept), 0.568 (ensemble) and 1.85e6 (normalized Ridge) at a prediction scale of 160. main@c4421fc: identical numbers (wrapped_optimizer.py unchanged).
- **affected_versions**: v2.1.0: REPRODUCED, main@c4421fc: REPRODUCED, v2.0.0: untested
- **scientific_impact**: SINDy.predict, score() and simulate() are not of the printed equations: rollouts, derivative scores and model selection by prediction error evaluate a different (biased or wrongly scaled) model; with normalize_columns=True the predictions are meaningless (wrong by the column norms). The coefficients themselves are correct.
- **upstream_issue**: none found: titles in research/upstream/github_issues.jsonl searched for predict / wrapped / unbias / normaliz; GH:0097 ('[Bug] unbias is not applied to intercept') and GH:0319 are possibly related (title match only)
- **regression_test**: tests/sindy/test_upstream_regressions.py::test_bug0083_compat_predict_uses_reported_coefficients
- **verified_by**: registry-agent, m6-review-probe-p15 (run by the M6.5c agent)
- **notes**: Promoted from hypothesis in M6.5c: dedicated reproducer repro/BUG-0083.py and a second check (verify/V-BUG-0083.py, which re-runs the M6 review probe p15 in sindy-ref and against the compat layer). The compat layer predicts with Θ·coef of its final coefficients and does not emulate this (docs/EXCLUSIONS.md, OPT-27..29 predict). The earlier verifier check is verify/V-BUG-0034.py.

### BUG-0084

**StableLinearSR3 coef_ (used by predict and coefficients()) is not the stabilized iterate; keeps a +0.50 eigenvalue on unstable data**

- **status**: hypothesis
- **capability_ids**: OPT-19
- **source_finding**: independent verification (VERIFICATION.md)
- **upstream_location**: pysindy/optimizers/stable_linear_sr3.py (v2.1.0)
- **classification**: found during independent verification
- **severity**: silent-wrong-result
- **minimal_reproducer**: `verify/V-BUG-0080.py`
- **expected_independent**: see the verifier check
- **observed**: see VERIFICATION.md
- **affected_versions**: v2.1.0: untested, main@c4421fc: untested, v2.0.0: untested
- **scientific_impact**: The returned model is not guaranteed stable although the optimizer is selected for that purpose.
- **upstream_issue**: none searched
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Reproduced once by the independent verifier only; status stays 'hypothesis' until a dedicated repro/ script and a second check confirm it (M4 or later).

### BUG-0085

**SINDyPI refit on a larger library reuses a stale model_subset and silently returns all-zero models for the new features**

- **status**: hypothesis
- **capability_ids**: IMP-02
- **source_finding**: independent verification (VERIFICATION.md)
- **upstream_location**: pysindy/optimizers/sindy_pi.py (v2.1.0)
- **classification**: found during independent verification
- **severity**: silent-wrong-result
- **minimal_reproducer**: `verify/V-BUG-0079.py`
- **expected_independent**: see the verifier check
- **observed**: see VERIFICATION.md
- **affected_versions**: v2.1.0: untested, main@c4421fc: untested, v2.0.0: untested
- **scientific_impact**: Implicit models for added terms are silently zero.
- **upstream_issue**: none searched
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Reproduced once by the independent verifier only; status stays 'hypothesis' until a dedicated repro/ script and a second check confirm it (M4 or later).

### BUG-0086

**coefficients() docstring over-counts rows when control inputs u are used**

- **status**: hypothesis
- **capability_ids**: MOD-04, CTL-01
- **source_finding**: independent verification (VERIFICATION.md)
- **upstream_location**: pysindy/_core.py:134-145 (v2.1.0)
- **classification**: found during independent verification
- **severity**: misleading-warning-or-doc
- **minimal_reproducer**: `verify/V-BUG-0031.py`
- **expected_independent**: see the verifier check
- **observed**: see VERIFICATION.md
- **affected_versions**: v2.1.0: untested, main@c4421fc: untested, v2.0.0: untested
- **scientific_impact**: Minor: docstring row count includes control features (replacement claim for disputed BUG-0031).
- **upstream_issue**: none searched
- **regression_test**: pending
- **verified_by**: registry-agent
- **notes**: Reproduced once by the independent verifier only; status stays 'hypothesis' until a dedicated repro/ script and a second check confirm it (M4 or later).

## Excluded findings (out of scope)

Performance-only findings and pure style or convention issues with no wrong result:

- REF-0004, CA §6: `simulate` is about 86x slower than a direct `solve_ivp`, and `predict` has about 490x per-call overhead. Performance only; trajectories are bit-identical.
- LD §7, OP §7: PolynomialLibrary column loop (2.5–34x slower than sklearn); FD array-t gather (about 6x memory); weak-library per-cell loops; STLSQ repeated Gram formation (10–30x); EnsembleOptimizer without batching; cvxpy problems rebuilt each iteration. Performance only.
- CA §6 / main: scalar dt is converted to an array, which forces the slow FD path (about 7x). Performance. The correctness side of that change is BUG-0019.
- CA-5.13: control-array `simulate` returns `len(t)-1` rows. Deliberate and announced by a warning; a design choice, not a defect.
- CA-5.19, MOD-01: defaults are instantiated in `__init__`, and `fit` sets the non-underscore attribute `feature_names`. sklearn-convention style with no wrong result. The convention violations that do give wrong results are registered: BUG-0016, BUG-0047, BUG-0049.
- OP-B-19: threshold and penalty meaning depend on `normalize_columns`. The auditor calls it "not a bug per se". It is a documented-by-omission design choice, recorded here as a usability hazard for the package docs.
- LD-H6: `PolynomialLibrary(degree=0, include_bias=False)` gives an opaque error on a degenerate (empty) library. Error-message quality only.
- CA-5.18 (part): `kinematic_commonroad` has stub `f_steer`/`f_acc`, and `lorenz_u` is shape-coupled to `lorenz_control`. These are placeholder example utilities, not used by M3 or benchmarks. The mutable default `p=[...]` lists are never mutated, so they are harmless.
- TH 5.4: `simulate`'s mutable default `integrator_kws` dict is never mutated. Style.
- TH §2.5: the spectral-norm "RMSE" and AIC_c in the external benchmark-paper code. Not part of the `pysindy` package.
- OP-B-12d: cvxpy is a de facto hard import for ConstrainedSR3 even for equality-only use. Packaging, not a wrong result.
- OP-E7 / B-15 (part): the Gurobi pip licence caps model size. Environment limit.
- DSC-01 (no `complexity` on DiscreteSINDy), DSC-05 (`score` argument order differs from SINDy), LIB-12 (`include_interation` typo), LIB-01 (not an ABC), UTL-08 (wrong return annotation), UTL-12 (dead code), DAT-06 (`t` required even with `x_dot`): API design, typos or dead code with no wrong result.

## Hypotheses not entered (HYP in the audits, no reproducer yet)

CA-5.16 (absolute 1e-14 support threshold); CA-5.17 (cubic `interp1d` extrapolation of `u`);
LD-H1 (tensor product of two weak libraries is invalid); LD-H2 (weak cells use the global RNG,
so downstream reproducibility suffers); LD-H3 (raw `x_dot` with a weak library); LD-H4
(non-closed multiindices); LD-H5 (curvilinear grids are treated as rectilinear); OP-B-24/25
(TrappingSR3 A-step eigenbasis and penalty scaling); OP-B-26 (normal-equation conditioning:
relevant to the M3 requirement "do not rely exclusively on normal equations", and BUG-0020
shows that the warnings that would reveal it are suppressed); OP-B-27 (SR3 absolute stopping
tolerance); TH:467a8ca (v2.1.0 PDE `predict` reshaped by the fitted grid). These are
candidates for a later pass.
