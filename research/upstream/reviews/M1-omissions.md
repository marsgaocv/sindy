# Independent review: FEATURE_MATRIX.md (FM-v1) omissions and errors

Date: 2026-12-26 · Reviewer: independent audit agent (read-only on upstream and the matrix) · Target: `/home/mars/sindy/FEATURE_MATRIX.md` (163 upstream rows + PR-01..30)
References: v2.1.0 `/home/mars/sindy_upstream/pysindy-v2.1.0` (1edf312), `main` `/home/mars/sindy_upstream/pysindy` (c4421fc). Scratch scripts: `/tmp/claude-1038/s/872701439633/scratchpad/omission_audit/` (`walk.py`, `ast_enum.py`, `probes.py`, `p2.py`..`p4.py`, `sr3.py`, `infeas.py`).

## 1. Method

1. **Runtime surface walk** (`walk.py`, sindy-ref env, pysindy 2.1.0): imported every submodule with `pkgutil.walk_packages` and listed every class and function defined there, with `inspect.signature` for constructors and every method/property. That gives 321 lines (`surface.txt`). I then grepped each name against the matrix text.
   - Result: every public class, function and method name appears in the matrix.
   - Names that do not appear are all private helpers (`_check_multiple_trajectories`, `_ind_inflection`, `_make_constraints`, `_prox_l*`, ...). Section 2 reviews the behaviour behind them.
2. **Fitted-attribute scan**: grep of `self.<name>_ =` across `pysindy/`. Only `libraries_full_` (GeneralizedLibrary, internal) is absent.
3. **main drift**: AST enumeration of v2.1.0 versus `git archive main` (`ast_enum.py`), diffed. Every main-only public symbol is covered (BINDy, EvidenceGreedy, TemporalNoisePropagation, WeakSINDy, TestFunctionPhi/UniformEvenBump, SubdomainSpecs/SemiTerm, EmptyLibrary, make_pde_feature_names, ParallelImplicitSINDy, standardize_shape, sample_weight, the PDELibrary/WeakPDELibrary signature changes). The only uncovered item is `_BaseOptimizer.fit(x, y)`, a new abstract contract on main (minor).
4. **Non-symbol behaviour**:
   - I read `pyproject.toml`, `examples/external.yml`, `examples/`, `asv_bench/`, every `warnings.warn` site (40), the composite-library delegation code, and the SSR/FROLS selection code.
   - I listed all 230-odd upstream test names to find behaviours that tests exercise but no symbol advertises.
   - I checked the installed `derivative` 0.6.3 method registry.
5. **Probes** (about 45 runtime checks) to verify cells. Examples: dtype of `dt`, pickling, `clone`, Ensemble defaults, SR3 `max_iter<10`, `sparse_ind` crash, `set_params(K=)`, ufunc in CustomLibrary, deeptime `print`, infeasible ConstrainedSR3, non-PDE library on gridded data, and weak+strong concatenation.
6. **Spot checks**: I checked 31 rows against the pinned source with `sed -n` or a probe (list in §3).
7. **Plan mapping**: every item in MASTER_PLAN §6.3 "Required core" and "Required scientific paths" was traced to a row. I also read §4.1B field and disposition requirements against the matrix.

## 2. Omissions

| # | Capability / behaviour | Upstream location | Why it matters | Suggested row |
|---|---|---|---|---|
| O-1 | **Built-in path model selection in SSR and FROLS.** `kappa` adds an L0 penalty `kappa·cond(Θ)·‖ξ‖₀` and picks the minimum-loss model on the path. With `kappa=None`, SSR picks the **inflection point** of the error curve (`_ind_inflection`: argmax of consecutive error ratios; raises on a 1-point path or negative losses; returns argmin if any error is 0). FROLS picks the per-target minimum of `loss_`. | `optimizers/ssr.py:191-195,251-271`; `optimizers/frols.py:149-153,255-264`; `test_ssr_inflection`, `test_ssr_history_selection`, `test_ssr_inflection_bad_args` | This is library-level model selection, and ENS-04 says there is none (see E-3). The selection rule decides the support that differential tests compare. The inflection rule is undocumented in the class docstring. | OPT-23a / OPT-24a: "Path selection rule (kappa·cond L0 criterion; inflection default for SSR)", Deferred(variant), benchmark-adapter-only. Cross-reference from ENS-04. |
| O-2 | **Packaging and dependency constraints of the reference.** `requires-python>=3.10`; `numpy>=2.0`; `scikit-learn>=1.1, !=1.5.0, !=1.6.0, !=1.7.1`; **`derivative>=0.6.2` is a hard dependency** although only `SINDyDerivative` uses it; `typing_extensions`; extras `cvxpy` (cvxpy>=1.5, scs), `miosr` (gurobipy), `sbr` (numpyro, jax), `dev`, `docs`. | `pyproject.toml:16-70` | INT-10 covers the import fallbacks but no row records the dependency surface. The excluded sklearn versions show fragile sklearn coupling, which bears on Q-04. The hard `derivative` dependency bears on the §5 dependency policy and the M2 backend decision. The pins also fix the reference environment. | INT-13 "Reference dependency set and version exclusions", Core (dependency policy), native-M3 (own minimal set; `derivative` only as an optional extra for the DIF-11..16 adapter). |
| O-3 | **Warnings inventory and non-convergence policy.** 40 `warnings.warn` sites. Examples: `ConvergenceWarning` for STLSQ/SR3/ConstrainedSR3/TrappingSR3/StableLinearSR3/SINDyPI non-convergence or infeasibility; "Sparsity parameter is too big ... eliminated all coefficients" (STLSQ continues with a zero row, `stlsq.py:224-238`); "Solver failed, setting coefs to zeros" (`_constrained_sr3.py:285`); `u` ignored in predict, continuous simulate and discrete simulate (`_core.py:111,603,1041`); Ensemble `n_subset` warnings (`base.py:397,406`); `DeprecationWarning` in `correct_shape`, PDE/Weak/SINDyPI libraries and `reorder_constraints`. | listed sites | §4.1D says the differential runner must capture warnings. No row says which upstream warnings are part of the contract. "Solver failed → zeros" and "all coefficients eliminated → zeros" are silent-ish numerical fallbacks that §6.4/PR-18 are meant to replace. | DIA-01 "Upstream warning and fallback catalogue", Core (numerical diagnostics), native-M3 (structured status, not warnings). Link to PR-18. |
| O-4 | **TrappingSR3 default hyperparameters switch off its defining terms.** If `eta`, `alpha` or `beta` is None, it is set to 1e20 (and `alpha_m=1e18`, `alpha_A=1e20`) with a warning, so the stability and ‖Q‖ terms are "essentially ignored". `_n_tgts=None` warns and falls back to 1 ("likely unable to fit"). | `trapping_sr3.py:228-235,295-330` | With default arguments, TrappingSR3 is effectively a constrained SR3. Adapter comparisons (OPT-20/21) must pin these values, or results are not "trapping". | Add to the OPT-20 Known-issues cell. |
| O-5 | **Composite libraries delegate the target to `libraries[0]`.** `calc_trajectory` and `get_spatial_grid` of Concat/Tensored/Generalized use the first library. Weak+strong concatenation fails with an opaque numpy concatenate `ValueError` (probe `p3.py`). | `feature_library/base.py:302,500`; `generalized_library.py:280-288` | Order-dependent target semantics. It is the real mechanism behind the weak/strong mixing failure that LIB-06 attributes to dead `has_weak`. | Extend LIB-03 and LIB-06 Known-issues; the native design note in LIB-04 already rejects mixing. |
| O-6 | **Non-PDE libraries on gridded data.** `SINDy().fit(u)` with `u` of shape `(n_x, n_t, D)` and PolynomialLibrary pools all spatial points as samples. `predict` returns a **flattened** `(n_x·n_t, D)` array, not the grid shape. | probe `p2.py`; `_core.py` `_process_trajectories`/`concat_sample_axis` | A distinct trajectory mode (pointwise or spatially pooled regression) that DAT-09 and PDE-07 do not state. The output shape differs from the PDELibrary case. Parity tests need it. | DAT-10 "Pooled spatial samples with a non-PDE library; flattened predict output", SciPath, native-M5 (explicit `mode`/layout). |
| O-7 | **`SINDyDerivative(kind="kernel")`**: the `derivative` 0.6.3 registry also exposes `Kernel` (GP/kernel smoothing derivative). | `derivative.methods` (`spectral, spline, trend_filtered, kalman, kernel, finite_difference, savitzky_golay`) | DIF-12..16 list six kinds. The seventh reachable estimator is unaccounted for. | DIF-17, Evaluate, benchmark-adapter-only. |
| O-8 | **External example sets not mapped**: `original` (sindy-original-example@30f4dcd), `plasma` (@1374625), `cavity-flow` (@2640223) in `examples/external.yml`. Only benchmarks/sindy_cp/trapping/stable_linear_sr3/sbr are cited. | `examples/external.yml` | §4.1B `examples.jsonl` must index every script and notebook. These sets also exercise `test_external`. | Add `ext:original`, `ext:plasma`, `ext:cavity-flow` to the Evidence legend and the affected rows (trapping, Galerkin UTL-15, MOD-01). |
| O-9 | **Ensemble constructor rules**: `bagging=False, library_ensemble=False` both default and the pair is **rejected** (`ValueError`, "use another optimizer"). `n_models<1` raises with a copy-pasted wrong message. Combined bagging + library ensembling is allowed. | `optimizers/base.py:342-376` | Interacts with E-1 below. Compat-shim error behaviour. | Fold into ENS-01/02. |
| O-10 | `SINDy.fit` requires `t` even when `x_dot` is supplied (`t=None` → `ValueError`, probe). | `utils/base.py:65-96` | DAT-06 suggests `x_dot` makes differentiation unnecessary, but `t` is still mandatory. This affects the compat layer and `fit(X, x_dot=...)` ergonomics. | Add to the DAT-06 Known-issues cell. |
| O-11 | Upstream performance harness at **v2.1.0**: `asv_bench/benchmarks/finite_difference_1D.py` (FD time and peak memory) and `inference.py` (single and batch `predict` time and peak memory). The matrix cites only main's asv files. | `asv_bench/` | Not a user capability. It is the upstream's own baseline for the M1 "performance baselines" deliverable and the M2 comparison. | Mention in the Method section or as an Evidence key, not as a row. |
| O-12 | Minor internals: `_BaseOptimizer.fit(x, y)` (main-only abstract contract); `GeneralizedLibrary.libraries_full_`; `f_steer`/`f_acc` also missing from `utils.__all__` (UTL-18 notes this only for the logistic maps). | `main:optimizers/base.py`; `generalized_library.py`; `utils/__init__.py:48-86` | Completeness only. | Append to UTL-05, LIB-05 and UTL-17/18. |

Checked and found **covered**: NaN policy (DAT-08, probe-confirmed `Input contains NaN`), endpoint dropping (DIF-07), multiple-trajectory detection (DAT-04), AxesArray semantics (UTL-01), feature-name formats (LIB-16), pickling (INT-07; round-trip predict probe passes), `clone`/GridSearch (INT-01..03; PDELibrary clone failure reproduced), optional-import fallbacks (INT-10), `examples/data` (UTL-19; also contains `optimizer_summary.jpg`, an image rather than data), the full `utils.odes` zoo (all 27 functions are named in UTL-13..18), deeptime (INT-08/09; `print` AttributeError reproduced), plotting (PRT-04), and all main-only public symbols.

## 3. Factual errors

| # | Row | Matrix says | Evidence | Fix |
|---|---|---|---|---|
| E-1 | ENS-01 | `EnsembleOptimizer(opt, bagging=True, n_models=20, ...)` | Signature `bagging: bool = False, library_ensemble: bool = False` (`optimizers/base.py:345-346` region). The default instance raises `ValueError: If not ensembling data or library terms, use another optimizer` (probe). | `bagging=False` (default), with an explicit note that one of `bagging`/`library_ensemble` must be True. |
| E-2 | MOD-06 | `SINDy.complexity` (`count_nonzero(coef_)+count_nonzero(intercept_)`) | `_core.py:650-655` returns `self.optimizer.complexity`. The `count_nonzero` formula is `_BaseOptimizer.complexity` (`optimizers/base.py:82-85`). | Attribute the formula to `_BaseOptimizer` and describe `SINDy.complexity` as delegation. |
| E-3 | ENS-04 | "Model selection exists only as example code ... no library API" | SSR and FROLS select a model on their path inside `_reduce` (kappa·cond L0 criterion, or the SSR inflection rule). See O-1. | Qualify: "no general selection API; SSR/FROLS embed a path-selection rule (OPT-23a/24a)". |
| E-4 | Q-01 | "This FM-v1 is hand-curated in `docs/`" | The file is at the project root (`/home/mars/sindy/FEATURE_MATRIX.md`). | Correct the location text. |
| E-5 | Method §1-2 | Scripts are in the temporary scratchpad and "must be moved into `research/upstream/`" | `surface_enum.py`, `evidence.py`, `count.py`, `terms*.tsv`, `v210.txt`, `main.txt` are already in `/home/mars/sindy/research/upstream/`. | Point the regeneration command at `research/upstream/`. |
| E-6 | DAT-08 | Optimizer-side NaN drop cited at `optimizers/base.py:183` | Line 183 is the `def fit(...)` line. The drop happens later in the body. | Cite the actual `drop_nan_samples` call line. Low severity. |
| E-7 | LIB-08 | "combining both raises" | True, but only at `fit` (`polynomial_library.py:181-185`), not at construction (probe). | Say "raises at fit". Low severity. |

**Spot-checked and correct** (31 rows; pinned source line or probe): MOD-01 (217, 317-331), MOD-09 (all 7 `check_is_fitted` lines), DAT-02 (float32/int64 dt TypeError), DAT-03 (list t rejected), DAT-06/08 (NaN rejection), DSC-02 (t=None rejected), DSC-04 (`:1023`, np.int64 rejected), CTL-05 (`:620` drop; length 20 → 19 rows), SIM-01 (`:642`, scalar t rejected), SIM-02 (643-646), OPT-01 (`:248`), OPT-02 (ValueError; `set_params` returns None), OPT-08 (154-160, `:270` non-f-string), OPT-10 (IndexError reproduced), OPT-12/OPT-11 (ZeroDivisionError for max_iter 5 and 9 when not converged at q=0; OK at 1 and 10), OPT-15 (λ=t²/2ν = 0.0025), OPT-18 (infeasible inequality → returns violating coefs with only a cvxpy "inaccurate" warning), OPT-20 (`:241`, `:344`), OPT-21 (`:515`), OPT-24 (`:255`; `ERR_global` is (n_features, n_targets), so cumsum over axis 1 sums targets: confirmed), OPT-25 (`:250`), OPT-28 (`test_pysindy.py:152-153`, `test_sindyc.py:140-143`), DIF-08 (odd-order periodic → NaN), DIF-09 (savgol 11/3/axis 0, `:57-61`), DIF-10 (`:49-50`), DIF-11 (`:56`; no kind → KeyError), LIB-05 (`:274`, 192-196), LIB-09 (F order honoured), LIB-12/13 (`:261`, `:290`), LIB-15 (ufunc AttributeError), PDE-01 (default Poly(3, no bias)), PDE-08 (H_xt = L/20), PDE-12 (UnboundLocalError reproduced), IMP-04 (`:228`), INT-07 (`test_optimizers.py:1196`), INT-09 (AttributeError reproduced), UTL-15 (`odes.py:120`), UTL-18 (`__all__` confirmed). The §16 counts (by area, class and disposition) re-parse exactly: 163 = 72/19/35/4/33 and 51/19/23/1/5/31/33.

## 4. Plan-mapping gaps (MASTER_PLAN §6.3, §4.1B)

**§6.3 Required core: every item is mapped.**

| Plan item | Row(s) |
|---|---|
| continuous systems | MOD-01..09 |
| discrete systems | DSC-01..05 |
| controls | CTL-01..05 |
| supplied derivatives | DAT-06 |
| multiple trajectories | DAT-04/05 |
| finite differences | DIF-03..08 |
| smoothed differentiation | DIF-09, DIF-13 |
| polynomial library | LIB-07/08/11/12 |
| Fourier library | LIB-14 |
| custom library | LIB-15 |
| STLSQ | OPT-08 |
| ordinary SR3 | OPT-12/15/16 |
| Lasso | OPT-28 |
| equations | PRT-01..03 |
| scoring | MOD-07, DSC-05, PR-30 |
| simulation | SIM-01, DSC-04 |
| forecasts | PR-08/12/13/14 |

**§6.3 Required scientific paths: every item is mapped.**

| Plan item | Row(s) |
|---|---|
| regular-grid PDE | PDE-01..07 |
| tested weak form | PDE-08/11 |
| shared-support solver | PR-02 |
| ensemble evaluation | ENS-01..03, PR-29 |
| validation selection | ENS-04, PR-15 |
| numerical diagnostics | PR-18, OPT-11/16 |
| three main forecast interfaces | PR-08/09/10 |

**Gaps against §4.1B and §6.3 field requirements:**

1. **Disposition vocabulary.** §4.1B requires one of five dispositions: native, compatibility adapter, benchmark-only, **deferred**, intentionally omitted. The matrix has no `deferred` disposition. Rows the plan would call deferred (revisit later) are filed as `omit-with-reason` or `benchmark-adapter-only`. Examples: LIB-10 and LIB-09 ("revisit if a workload needs it", Q-11), OPT-14 ("reconsidered at M5"), DIF-16 (Q-06), IMP-01/02 (Q-05). Add the `deferred` disposition, or state the mapping explicitly.
2. **Per-capability fields** that §6.3 requires: priority, owner, status, tests, supported devices, limitations, replacement instructions.
   - **Priority** is absent.
   - Owner, status, devices, limitations and replacement appear only as a blanket footer.
   - §4.1B also requires related API IDs, test and example IDs, and a candidate entry point. These exist only as regex evidence, not IDs.

   This is acceptable for FM-v1 only if Q-01(b) produces `capabilities.jsonl`.
3. **Machine-readable inventories missing.** §4.1B requires `files.jsonl`, `api.jsonl`, `capabilities.jsonl`, `tests.jsonl`, `examples.jsonl` and `regressions.jsonl` in `research/upstream/`. None exist yet. The matrix is the hand-curated seed, and Q-01 acknowledges this. The M1 gate cannot close on FM-v1 alone.
4. **§4.1C "candidate replay strategy for every test"** has no home in the matrix or in a referenced file.
5. **§4.1B "undocumented behaviour exposed by tests"** is only partly captured. O-1, O-3, O-6 and O-10 are test-exposed or runtime behaviours with no row.
6. **§6.3 Deferred "general missing-data inference"** has no row (DAT-08 covers rejection only). Add a PR-row stating it is deferred.

## 5. Verdict

**Minor gaps.** Symbol-level accounting is complete: every public v2.1.0 and main symbol, every constructor keyword checked, and the full ODE zoo are present. Thirty-one spot-checked rows are accurate apart from one wrong default (E-1, ENS-01 `bagging`), one misattribution (E-2), and one overstated claim (E-3, "no selection API"). The substantive omissions are behavioural rather than symbolic:
- SSR/FROLS path-selection rules (O-1)
- the dependency and pin surface (O-2)
- the warning and fallback catalogue (O-3)
- the TrappingSR3 default neutralisation (O-4)
- composite-library target delegation (O-5)
- pooled gridded regression with flattened predict (O-6)
- the `kernel` derivative kind (O-7)
- three external example sets (O-8)

Plan mapping of the Required core and Required scientific paths is complete. The structural gaps are the missing `deferred` disposition, the per-row §6.3 fields, and the §4.1B jsonl inventories, which already sit under Q-01. Fixing O-1..O-8 and E-1..E-3 adds about 6 rows and edits about 8 cells. No disposition of a Required-class item changes.
