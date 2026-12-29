> **Appendix to docs/reviews/M8b_API_NAMING_REVIEW.md.** Working inventory written by an independent read-only auditor (2026-12-28, baseline `rsi/continuous` 55b8ef168). Where the main review decides differently, the main review governs. Lead corrections are marked **[lead]**.

# M8b audit B: building blocks (libraries, optimizers, ensemble, differentiation)

Baseline: /home/mars/sindy, `rsi/continuous` at HEAD 55b8ef168, read-only. Every claim was
checked against the source, and most were also run with `sindy-dev` Python (`sys.path.insert(0,'src')`).
"[unverified]" marks the few claims that were not checked. All renames below are **proposals for API v2**:
each one ships with a deprecation alias, because the frozen M7 surface (docs/contracts/API_v1.json,
`sindy.__all__`) must keep working. compat/ keeps PySINDy names. Here it matters only as the
place PySINDy spellings (`sparse_ind`, `reg_weight_lam`, `weighted_l1`, `iwindow`, ...) can keep living.

Scope sizes (physical lines / non-blank non-comment / docstring lines):
libraries.py 464/375/42, optimizers.py 1101/946/188, ensemble.py 274/248/48,
differentiation.py 285/241/44. Total 2124 physical lines.

---------------------------------------------------------------------------------------------

## 0. Headline findings

1. **Real defects found while auditing names** (each verified by running it):
   - `Library.__add__` has no type check (`libraries.py:31-34`). `sindy.Polynomial(2) + 3`
     quietly builds `Concat((Polynomial(...), 3))` and fails later with
     `AttributeError: 'int' object has no attribute 'terms'`. `__mul__` (l.36-41) does check its operand.
   - docs/guide/variants.md:20 uses `model.solver_status.constraint_residual`, but no
     `solver_status` attribute exists (`hasattr(m, 'solver_status') == False`). The correct
     path is `model.status.solver.constraint_residual`.
   - docs/guide/variants.md:125-126 uses `model.ensemble.coef_list` / `.inclusion`, but
     `model.ensemble` returns a **dict** (model.py:343-351), so attribute access fails.
   - docs/guide/variants.md:124 and :151 call `.fit([x1, x2], t=dt)` / `.fit(xs, t=dt, ...)` with a
     scalar `dt`. Both raise ValueError ("for a list of trajectories pass a scalar dt ..."); they
     should pass `dt=dt`.
   - `_forced_split` is defined twice (`optimizers.py:642` and `:682`). The first definition
     is dead code (shadowed).
   - docs/EXCLUSIONS.md:50 (OPT-09) says "Native code exposes an explicit `solver=` and rank
     threshold". STLSQ has no `solver=` argument.
   - `SolverStatus.objective` holds per-iteration objectives for SR3 but the **final duality
     gap per target** for Lasso (`optimizers.py:1019,1033`). One field name covers two meanings.
2. **The same concept goes by different names** (details in section 2):
   - The sparsity knob is `threshold` (STLSQ), `lam` (SR3) and `alpha` (Lasso).
   - `alpha` means ridge strength in STLSQ but the L1 weight in Lasso.
   - The derivative order is `d` (FiniteDifference), `derivative_order` (PDELibrary/WeakPDELibrary).
     SavitzkyGolay has no such argument.
   - `order` means accuracy order (FiniteDifference) and polynomial degree (SavitzkyGolay). The
     same degree is called `polyorder` (SmoothedFiniteDifference) and `degree` (Polynomial).
   - `d` means derivative order in differentiation but the number of input columns in
     `Library.terms(d)`.
   - Library display names are `names(...)` on the library but `term_names` on the model.
     `feature_names` on the model means the *state variable* names.
3. **Too many library concepts.** Seven public names (Polynomial, Fourier, Custom,
   FunctionLibrary, Tensor, Subset, parameterized) plus `+`, `*` and `.on()`. `Tensor` and `Subset` duplicate
   `*` and `.on()`. `Concat`, the type `+` returns, is *not* exported, which is asymmetric.
   `FunctionLibrary` appears in no doc or tutorial (only tests and a C4 contract line).
   Proposal: teach 3 constructors (`Polynomial`, `Fourier`, `Custom`) and 3 operators
   (`+`, `*`, `.on`), and make the rest private or non-top-level (section 4).
4. **Error messages leak internal IDs** (`OPT-13`, `ENS-02`, `FEATURE_MATRIX PR-02`,
   `CONTRACTS C9, D-0014 Q-09`, `sindy-bench/adapters/pysindy_ref.py (sindy-ref environment)`).
   Some also use the wrong exception class: `NotImplementedError` for a missing argument.
5. **SavitzkyGolay(left, right, order, iwindow)** copies the `derivative` package's terse
   spelling. A first-time user cannot guess that `order` is the polynomial degree or what
   `iwindow` does. Proposal: `SavitzkyGolay(window=1.0, degree=3)` plus `window_samples=`
   (section 1.4).

---------------------------------------------------------------------------------------------

## 1. Review table

Legend for the action column: K = Keep, R = Rename, M = Merge, X = Remove, P = Make private / move
out of the top level. Where the choice is genuinely open, alternatives are given as "A | B".

### 1.1 libraries.py

| Kind | Current name (qualified) | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| module | `sindy.libraries` | Candidate-function libraries Θ(X) | "the library", "candidate functions" | `sindy.libraries` | K | Standard SINDy term. |
| class | `Library` (not exported) | Base class with `+`, `*`, `.on`, `n_terms`, `replace` | "a library" | `Library` | K (export for isinstance/subclassing, not in `__all__` docs) | pde.py:343 does `isinstance(..., _lib.Library)`. Users writing their own library need to know it exists. |
| method | `Library.__add__` | Concatenates columns (`Concat`) | "add more terms", "combine libraries" | `+` | K, **fix** | No isinstance check (l.31): `Polynomial(2)+3` builds a broken Concat. Return `NotImplemented` the way `__mul__` does. |
| method | `Library.__mul__` | Row-wise tensor product (`Tensor`) | "products of terms from both" | `*` | K | Standard (PySINDy `*`). |
| method | `Library.on(inputs)` | Restricts the library to the input columns `inputs` (states then controls) | "use only x and y", "apply to these variables" | `on` \| `on(variables)` accepting names too | K (consider accepting names) | Short and reads well (`Polynomial(2).on([0,1])`). Integer indices into [x, u] are error-prone. Accepting variable names once names are known would help, but needs resolution at the model level [design open]. |
| method | `Library.terms(d)` | Canonical machine form of each column | "which terms are in Θ" | `terms(n_inputs)` | R (argument only) | `d` collides with the derivative-order `d` of differentiation. The model already speaks of terms. |
| method | `Library.names(input_names)` | Display name of each column | "term names", "column labels" | `term_names(variable_names)` | R | The model calls the same thing `term_names` (model.py:357). Custom also needs `names_` as a field name because of this method (repr shows `names_=`). |
| method | `Library.transform(x, columns=None)` | Evaluates Θ (optionally only some columns) | "evaluate the library", "build Θ" | `transform` | K | Familiar from sklearn, and frozen in C4. `columns` is fine. |
| method | `Library.n_terms(d)` | Number of columns | "how many terms" | `n_terms(n_inputs)` | K (rename argument) | Clear. |
| method | `Library.params()` | JSON-able configuration dict (`{"type": ...}`) | "settings" | `params` | K | Shared by every block (also optimizers and differentiation). Used by save and the selection report. |
| method | `Library.replace(**kw)` | `dataclasses.replace` | "same but with degree=3" | `replace` | K | Consistent across all blocks. |
| class | `Polynomial(degree=2, include_bias=True, interaction_only=False, include_interaction=True)` | All monomials up to `degree`, graded lexicographic | "polynomial terms up to degree n" | `Polynomial` | K | Standard. |
| arg | `Polynomial.degree` | Maximum total degree | "degree" | `degree` | K | Matches the `degrees=` pool axis in select. |
| arg | `Polynomial.include_bias` | Constant column | "include a constant" | `include_bias` | K | sklearn/PySINDy name, well known. (`include_constant` would be plainer; not worth breaking.) |
| arg | `Polynomial.interaction_only` | Only products of distinct variables (no x²) | "cross terms only" | `interaction_only` | K | sklearn PolynomialFeatures name. |
| arg | `Polynomial.include_interaction` | False gives pure powers xᵢᵏ only | "no cross terms" | `include_interaction` \| merge both flags into `interactions: "all"|"only"|"none"` | K (open) | Two booleans with a forbidden combination (l.97-98) form a 3-valued enum. Merging would be cleaner but breaks the PySINDy spelling. Recommend keeping. |
| method | `Polynomial.exponents(d)` | (P, d) exponent matrix | "exponents of each monomial" | `exponents(n_inputs)` | K | Used by model.py:470,482 (sparse rollout) and compat. Rename the argument only. |
| func | `poly_exponents`, `n_poly_terms`, `poly_name`, `eval_monomials` | Polynomial helpers | (none) | `_poly_exponents` ... | P | Public spelling but not exported. Internal. |
| class | `Fourier(n_frequencies=1, include_sin=True, include_cos=True)` | sin(k xᵢ), cos(k xᵢ), k=1..n | "Fourier terms", "sines and cosines up to frequency n" | `Fourier` | K | Standard. Names `sin(1 x)` follow PySINDy (LIB-16). |
| arg | `Fourier.n_frequencies`, `include_sin`, `include_cos` | as named | "number of frequencies" | same | K | Self-explanatory. |
| class | `Custom(functions, names=None, interaction_only=True, include_bias=False, arities=None)` | User functions applied to every combination of `arity` input columns | "my own functions (sin, exp, 1/x...)" | `Custom` \| `Functions` | K | PySINDy `CustomLibrary`. "Custom" by itself is vague, but it is the familiar name. |
| arg | `Custom.names` | Display names (callables or format strings) | "function names" | `function_names` | R | PySINDy's own name. Removes the clash with the `names()` method, which forces the field `names_` (visible in repr, l.215). |
| arg | `Custom.interaction_only` (default **True**) | Combinations without repetition | "don't apply f(x, x)" | `interaction_only` | K, document | Same name as Polynomial but a different default and a slightly different meaning. Document it; changing it breaks PySINDy parity. |
| arg | `Custom.include_bias` (default **False**) | Constant column | | `include_bias` | K | Default differs from Polynomial (True). That is intentional, because Custom is usually added to Polynomial. |
| arg | `Custom.arities` | Explicit argument counts | "number of arguments of each function" | `arities` | K | Rare; error message points to it. |
| func | `arity(f)` | Infers argument count | | `_arity` | P | Internal. |
| class | `FunctionLibrary(function, column_names)` | A callable f(X)→Θ with fixed column names | "my own Θ function" | `Custom.from_function(f, names)` \| keep `FunctionLibrary` out of top level | M \| P | Satisfies CONTRACTS C4 ("a library may be a plain callable"). No docs or tutorials use it. The name sits too close to `Custom`. `function=None` is accepted at construction (`FunctionLibrary()` constructs) and fails at transform; validate it. |
| arg | `FunctionLibrary.column_names` | Display names | | `term_names` \| `names` | R | Third spelling of "names" (Custom: `names`, Library: `names()`, model: `term_names`). |
| class | `Concat` (not exported) | Result of `+` | | `Concat` | K (private type) | Users see it only in repr. Fine. |
| class | `Subset(library, inputs)` | Result of `.on()` | | (none) | P | Two ways to do the same thing. `.on()` is the taught one. Keep the class importable from `sindy.libraries` for serialization. |
| class | `Tensor(libraries)` | Result of `*` | | (none) | P | Same as Subset: `*` is the taught form. Keep in `sindy.libraries`. |
| func | `parameterized(feature_library, parameter_library, n_states, n_parameters)` | `parameter_library.on(params) * feature_library.on(states)` | "parameter-dependent library (SINDy-CP)" | keep \| move to compat (`ParameterizedLibrary` already exists there) | K (open) | A 5-line convenience with a confusing argument order: feature first, but parameter terms are outermost in the output. Names come out as `'1 1'`, `'mu 1'` (PySINDy parity). If kept, prefer keyword-only `parameterized(states=..., parameters=..., n_states=...)`. |
| func | `libraries.from_params` | Rebuilds a library from `params()` | | `_from_params` | P | Serialization internal. Three modules each have their own `from_params`. |
| func | `_cols` | Column-index validation | | (none) | K | Message "library column index out of range": add the offending index and P. |

### 1.2 optimizers.py

| Kind | Current name (qualified) | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| module | `sindy.optimizers` | Sparse regression on (Θ, Y) | "the sparse regression", "optimizer" | `sindy.optimizers` | K | PySINDy term. ("regression" would be more accurate, but "optimizer" is entrenched.) |
| class | `STLSQ(threshold=0.1, alpha=0.05, max_iter=20, normalize_columns=False, unbias=True, initial_guess=None, threshold_units="normalized", sparse_ind=None)` | Sequentially thresholded least squares with ridge | "STLSQ", "thresholded least squares" | `STLSQ` | K | Established (Brunton 2016). |
| arg | `STLSQ.threshold` | λ: coefficients with \|ξ\| < λ are removed | "threshold", "sparsity" | `threshold` | K | Literature λ, PySINDy name. |
| arg | `STLSQ.alpha` | Ridge strength | "ridge", "regularization" | `alpha` \| `ridge` | K (document) | PySINDy/sklearn Ridge name. Collides with Lasso's `alpha` (the L1 weight, i.e. the sparsity knob). Section 2. |
| arg | `STLSQ.max_iter`, `normalize_columns`, `unbias`, `initial_guess` | as named | | same | K | PySINDy/sklearn names. `unbias` = least-squares refit on the support. Clear enough. |
| arg | `STLSQ.threshold_units` ("normalized"/"physical") | Whether λ acts on normalized or physical coefficients (only with `normalize_columns=True`) | "is the threshold in data units?" | (decide Q-08), then remove | K now, X later | An invented concept with no effect unless `normalize_columns=True`. Once Q-08 settles, pick one behaviour and drop the argument (−~8 lines plus docs). |
| arg | `STLSQ.sparse_ind` | Columns that **are** thresholded; others are kept and unpenalized | "always keep these terms", "don't threshold the linear terms" | `sparse_terms` \| invert to `keep_terms` | R | Abbreviation copied from PySINDy, and its polarity is counter-intuitive (users usually name what to *keep*). compat keeps `sparse_ind`. Accepting term names would need resolution at the model level. |
| method | `STLSQ.fit(theta, y, sample_weight=None)` | One regression → `Result` | "fit the coefficients" | `fit` | K | C4. `theta, y` is right for a generic regression that is also used for x_next and PDE targets. |
| method | `STLSQ.fit_group(thetas, ys, sample_weights)` | Shared-support STLSQ over B problems → (results, info) | "same terms in every trajectory" | `fit_shared_support` \| `_fit_group` | R \| P | Called by SINDy.fit for `mode="shared_support"`. "group" suggests group lasso. Users never call it directly. |
| class | `SR3(lam=0.005, regularizer="l0", nu=1.0, tol=1e-5, max_iter=30, normalize_columns=False, unbias=False, initial_guess=None, weights=None)` | Relax-and-split SR3, returns the sparse iterate w | "SR3" | `SR3` | K | Established (Zheng 2019, Champion 2020). |
| arg | `SR3.lam` | λ, regularization weight | "lambda", "regularization strength" | `lam` | K | Literature λ (`lambda` is reserved). Shorter than PySINDy 2.x `reg_weight_lam`, which compat maps. |
| arg | `SR3.nu` | ν, relaxation | "nu" | `nu` | K | Literature symbol. |
| arg | `SR3.regularizer` ("l0","l1","l2","weighted_l0/l1/l2") | Penalty R | "L0 / L1 penalty" | `regularizer` with values "l0","l1","l2" only | K, simplify values | `weighted_*` must agree with `weights=` (NotImplementedError l.505 / ValueError l.511). Make `weights is not None` imply weighting, and keep `weighted_*` as compat aliases. Removes two error paths. |
| arg | `SR3.weights` | Per-coefficient penalty weights (P, D) | "penalize some coefficients less" | `weights` \| `penalty_weights` | K (open) | `weights` could be confused with sample weights (`sample_weight` in fit). `penalty_weights` is unambiguous. |
| arg | `SR3.tol` | Stop when ‖Δw‖/ν < tol | "tolerance" | `tol` | K | sklearn. |
| method | `SR3.l0_weight(threshold, nu)` (staticmethod) | λ giving an L0 hard threshold equal to `threshold` | "SR3 with threshold 0.1" | `SR3.from_threshold(threshold, nu=1, regularizer="l0")` \| `_lam_for_threshold` | R \| P | The name says "weight" while it returns λ. select.py:438 reimplements the same formula instead of calling it. A classmethod gives STLSQ users the threshold idea in SR3. |
| class | `ConstrainedSR3(SR3)` + `constraint_lhs`, `constraint_rhs`, `constraint_order`, `project_output`, `inequality_constraints` | SR3 with C·vec(Ξ)=d | "constrained SR3", "SR3 with equality constraints" | `SR3(..., constraint_lhs=, constraint_rhs=)` \| keep `ConstrainedSR3` | M (open) | SR3 already has the `_constraints` hook (l.540-542). A merge removes a class, the `isinstance(..., ConstrainedSR3)` in ensemble.py:241 and the separate `from_params` key. Keep `ConstrainedSR3` as an alias (and in compat). Counter-argument: the literature and PySINDy name it separately. |
| arg | `constraint_lhs`, `constraint_rhs` | C (m, P·D), d (m,) | "constraint matrix and right-hand side" | same | K | PySINDy names. Clear. |
| arg | `constraint_order` ("feature"/"target") | Layout of vec(Ξ): row-major Ξ (term-major) or PySINDy coef_ order | "how my C columns are ordered" | `constraint_order` ("term"/"equation") \| keep values | K (document) | "feature" and "target" are ML words, but they are PySINDy's values. Keep, and document as "term-major / equation-major". |
| arg | `project_output` (True) | Returns the KKT solution that satisfies the constraints to round-off, instead of w | "enforce the constraints exactly on the result" | `enforce_constraints` \| `exact` | R | "project_output" describes the mechanism, not the effect. |
| arg | `inequality_constraints` | Raises NotImplementedError only | | (none) | X (native) | An argument whose only behaviour is to raise. Keep it in compat. −~8 lines. |
| func | `reorder_constraints(c, n_features, output_order="feature")` | Converts C between the two layouts | "convert PySINDy constraint matrix" | `sindy.compat.reorder_constraints` \| `sindy.optimizers.reorder_constraints` | P (out of top level) | Duplicates `constraint_order="target"`. Exists for PySINDy migration. `n_features` here means number of library terms P, which conflicts with `feature_names` (= states) on the model. |
| class | `Lasso(alpha=1.0, max_iter=1000, tol=1e-4, normalize_columns=False, unbias=False, initial_guess=None)` | sklearn-scaled L1 by coordinate descent | "Lasso" | `Lasso` | K | Established. `alpha` matches sklearn. |
| class | `Result(coef, support, status)` | Return of every `fit` | "fit result" | `RegressionResult` \| `_Result` | R \| P | Generic name. Field `coef` vs `model.coefficients`. If users ever see it (standalone `STLSQ().fit(Θ, y)`, C4), rename the field to `coefficients`. |
| class | `SolverStatus` (top-level) | state/iterations/message/rank/n_columns/cond/near_threshold/column_scale/objective/solve_method/constraint_residual; `ok`, `rank_deficient`, `as_dict` | "did the solver converge, and why not" | `SolverStatus` | K, P (out of top level) | Users reach it only as `model.status.solver`. Not needed in `sindy.__all__`. |
| field | `SolverStatus.state` ("converged"/"max_iter"/"failed") | | | same | K | C5 frozen. |
| field | `SolverStatus.cond`, `rank`, `n_columns`, `near_threshold`, `column_scale`, `solve_method`, `constraint_residual` | Diagnostics | | same | K | Descriptive. |
| field | `SolverStatus.objective` | SR3: per-iteration objective. Lasso: final **duality gap** per target (l.1019,1033) | | `objective` (SR3) + new `duality_gap` (Lasso) | R (Lasso use) | One field name carries two meanings. |
| class | `ConvergenceWarning` | Warning when state != converged | "convergence warning" | `ConvergenceWarning` | K | sklearn name. Message good: "STLSQ did not converge after 20 iterations (...); see model.status". |
| func | `warn_if_not_converged` | Emits the above | | `_warn_if_not_converged` | P | Internal. |
| func | `lstsq_svd(a, b, alpha, rcond)` | SVD least squares / ridge | | `_lstsq_svd` | P | Internal numerics. Not exported. |
| func | `prox`, `penalty` | Proximal operator / penalty value | | `_prox`, `_penalty` | P | Internal. |
| const | `THRESHOLD_UNITS`, `REGULARIZERS` | Accepted string values | | `_THRESHOLD_UNITS`, `_REGULARIZERS` | P | compat duplicates REGULARIZERS anyway (compat/pysindy.py:592). |
| const | `RANK_CERT`, `GRAM_COND_MAX` | Cholesky-gate constants | | same | K | Named in CONTRACTS C5 (`sindy.optimizers.GRAM_COND_MAX`). Keep, out of user docs. |
| func | `optimizers.from_params` | Rebuilds an optimizer from `params()` | | `_from_params` | P | Serialization internal. |
| internal | `_Config` | Base: `replace`, `params` | | `_Config` | K | Private. Fine. |
| internal | duplicate `_forced_split` (l.642 and l.682) | First definition is dead | | delete l.642-653 | X | Dead code. Tests import the second one. |

### 1.3 ensemble.py

| Kind | Current name (qualified) | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| module | `sindy.ensemble` (public module) | Ensemble optimizer | "ensemble SINDy (E-SINDy)" | `sindy.ensemble` | K | A whole public module for one class plus a result type. `Ensemble` is already top-level, so the module need not appear in `__all__`. |
| class | `Ensemble(optimizer, bagging=True, library_ensemble=False, n_models=20, n_subset=None, with_replacement=True, n_candidates_to_drop=1, aggregator="median", seed=None)` | Bagging and/or library-bagging wrapper around any optimizer | "E-SINDy", "bootstrap the fit", "ensemble" | `Ensemble` | K | Fasel et al. 2022. Composition (`Ensemble(STLSQ())`) is the right design. |
| arg | `optimizer` | Base optimizer | | `optimizer` | K | |
| arg | `bagging` | Resample rows within trajectories | "bootstrap the data" | `bagging` | K | Literature term. |
| arg | `library_ensemble` | Drop random library columns per model | "library bagging" | `library_bagging` \| `library_ensemble` | R (open) | Fasel et al. call it "library bagging". PySINDy calls it `library_ensemble`. As a boolean flag, `library_bagging` reads better next to `bagging`. |
| arg | `n_models` | Number of models | "number of bootstraps" | `n_models` | K | |
| arg | `n_subset` | Rows per model | "sample size per bootstrap" | `n_samples` \| `subset_size` | R | "n_subset" reads as "number of subsets". |
| arg | `with_replacement` | Sampling with replacement | | `with_replacement` | K | Clearer than PySINDy `replace`. |
| arg | `n_candidates_to_drop` | Columns dropped per model | "terms to drop" | `n_terms_to_drop` | R | "Candidate" is a fourth word for a library column (term/feature/column/candidate). Use "term", as the model does. |
| arg | `aggregator` ("median"/"mean"/callable) | Combines member coefficients | "median or mean of the models" | `aggregate` \| `aggregator` | K | Fine. |
| arg | `seed` | RNG seed | | `seed` | K | |
| method | `Ensemble.fit(theta, y, sample_weight)` | One block | | `fit` | K | C4. |
| method | `Ensemble.fit_blocks(thetas, ys, sample_weights)` | One shared model on several trajectories, resampled within each (mode="shared") | "fit all trajectories together" | `fit_trajectories` \| `_fit_blocks` | R \| P | "blocks" is vague. SINDy.fit detects it by `hasattr(opt, "fit_blocks")` (model.py:240), which is a hidden protocol. |
| method | `Ensemble.fit_group(...)` | Shared-support ensemble | | `fit_shared_support` \| `_fit_group` | R \| P | Same as STLSQ.fit_group. |
| method | `Ensemble.from_params` (classmethod) | Rebuild | | `_from_params` | P | Inconsistent: classmethod here, module function elsewhere. |
| class | `EnsembleResult(coef, support, status, coef_list, inclusion)` | Optimizer result with every model | | (inherits Result) | K | |
| field | `EnsembleResult.coef_list` | (n_models, P, D) | "all bootstrap coefficients" | `coefficients_all` \| `member_coefficients` | R | `_list` describes the type, not the content, and it is not a list but an ndarray. |
| field | `EnsembleResult.inclusion` | Fraction of models in which a coefficient is nonzero | "inclusion probability" | `inclusion_probability` | R | Fasel et al. term. |
| prop | `SINDy.ensemble` (model.py:343) | Dict `{"coef_list", "inclusion"}` | | return `EnsembleResult` fields \| same dict keys | K, fix docs | variants.md:125-126 uses attribute access on a dict. Either return a small frozen object or fix the docs. |
| const | `AGGREGATORS` | Accepted strings | | `_AGGREGATORS` | P | |

### 1.4 differentiation.py

| Kind | Current name (qualified) | Actual functionality (verified) | User's natural description | Proposed name | Action | Rationale |
|---|---|---|---|---|---|---|
| module | `sindy.differentiation` | Time derivatives of (T, D) trajectories | "numerical derivative" | `sindy.differentiation` | K | |
| class | `FiniteDifference(order=2, d=1, boundary="one_sided")` | Fornberg-weight FD on uniform or irregular grids | "finite differences" | `FiniteDifference` | K | Standard. |
| arg | `FiniteDifference.order` | **Accuracy** order | "accuracy order" | `order` \| `accuracy` | K (document) \| R | PySINDy name, but it means something else in SavitzkyGolay. If SavitzkyGolay moves to `degree`, `order` stays unambiguous here. |
| arg | `FiniteDifference.d` | **Derivative** order | "which derivative (1st, 2nd)" | `derivative_order` | R | The error message has to explain it: "d (derivative order) must be ..." (l.122). PDELibrary/WeakPDELibrary use `derivative_order`. `d` means "number of inputs" in `Library.terms(d)`. compat keeps `d`. |
| arg | `boundary` ("one_sided"/"drop") | Edge handling | "what to do at the ends" | `boundary` | K | Clear. (PySINDy `drop_endpoints`.) |
| method | `FiniteDifference.__call__(x, dt)` | Derivative. `dt` may be a scalar step **or an array of times** | "differentiate x with respect to t" | `__call__(x, dt=None, t=None)` | R (argument) | The name `dt` lies when it is a time array. CONTRACTS C4 writes `differentiate(X, t)`. `sindy.fit` and `finite_difference` both separate `dt`/`t`. |
| method | `FiniteDifference.apply(x, dt)` | Returns `(x_dot, x_used)`: the model protocol | (none) | `_apply` \| `differentiate` | P \| R | Two public methods per class, and `apply` says nothing. It exists so smoothing can hand back the smoothed state. |
| func | `finite_difference(x, dt=None, order=2, d=1, boundary="one_sided", t=None)` (top-level) | Function form of FiniteDifference | "derivative of my data" | `sindy.differentiation.finite_difference` | P (out of top level) \| K | Two ways (`FiniteDifference()(x, dt)` vs `finite_difference(x, dt)`). The function is handy, but `sindy.__all__` does not need both. Rename `d` here too. |
| func | `fornberg_weights`, `savgol` | Helpers | | `_fornberg_weights`, `_savgol` | P | Not exported. Internal. |
| class | `SmoothedFiniteDifference(order, d, boundary, window_length=11, polyorder=3, regress_on_smoothed=True, smoother=None)` | Savitzky–Golay (or custom) smoothing, then FD | "smooth then differentiate" | `SmoothedFiniteDifference` | K | PySINDy name. Could be implemented as `FiniteDifference` with a `smoother` (saves ~25 lines), keeping the class name. |
| arg | `window_length`, `polyorder` | scipy `savgol_filter` parameters | | same | K | scipy spelling, recognisable. (`polyorder` is a third name for "degree", but it is scipy's.) |
| arg | `regress_on_smoothed` | Library is evaluated on the smoothed states | "fit on smoothed data" | `regress_on_smoothed` \| `fit_smoothed` | K | Clear. Better than PySINDy `save_smooth`. |
| arg | `smoother` | Callable x→x_smooth | | `smoother` | K | |
| method | `SmoothedFiniteDifference.smooth(x)` | Returns smoothed states | "smooth my data" | `smooth` | K | Useful. |
| class | `SavitzkyGolay(left=0.5, right=0.5, order=3, iwindow=False)` | Local polynomial least-squares **first** derivative on any grid | "Savitzky–Golay derivative with a window of 1 s and a cubic" | `SavitzkyGolay(window=1.0, degree=3, window_samples=None)` | K class, R args | `order` = polynomial degree here (the error message says "degree >= 1", l.236), the opposite of FD. `left`/`right` default to a symmetric half-width. Asymmetric windows are rare and can stay as `left=`/`right=` keyword aliases. `iwindow` (= window counted in samples) is opaque: a separate `window_samples: int` is explicit. The adapter and compat keep the `derivative` package names. |
| (missing) | SavitzkyGolay has no derivative-order argument | Always first derivative | | document | K | FD accepts `d`. A user asking SavitzkyGolay for second derivatives gets no option. Say so in the docstring. |
| name | `SavitzkyGolay` vs `SmoothedFiniteDifference` default | Both are "Savitzky–Golay"; the first differentiates the local fit, the second smooths with SG and then applies FD | | (docstrings) | K, document | A first-time user will confuse them. Add one line to each docstring pointing to the other. |
| func | `differentiation.from_params` | Rebuild | | `_from_params` | P | |
| param key | `params()["d"]` | Saved name | | `"derivative_order"` (read both) | R (v2) | Saved documents must keep loading: accept both keys. |

### 1.5 Docs in scope

| Item | Finding | Proposal |
|---|---|---|
| variants.md title "Selected SINDy variants (M5c)" | A milestone ID in a user-facing title | "Constraints, weights and ensembles" |
| variants.md:5 "`Ξ` with shape `(n_features, n_targets)`" | "features" here = library terms, while `model.feature_names` = states | Write "`(n_terms, n_states)`" (P × D) |
| variants.md:17-20 | `model.solver_status` does not exist | `model.status.solver.constraint_residual` |
| variants.md:27-86 | 60 lines of numerical-analysis history (review IDs, 27,918-fit evaluation, corrections) in a user guide | Move to research/ or a reference page. Leave 3 user-facing sentences: "Inconsistent constraints raise; redundant rows warn; nearly dependent rows that force huge coefficients set `status.state = "failed"`." |
| variants.md:98-104 | Weighted SR3 needs both `regularizer="weighted_l1"` and `weights=` | After the proposal: `SR3(lam=0.1, regularizer="l1", weights=w)` |
| variants.md:109-117 | `sparse_ind=(4,...,9)` uses raw indices with inverted polarity, and mentions "D-0016 gated solve" | `keep_terms=` / `sparse_terms=`, and drop the decision ID |
| variants.md:124, :151 | `fit(..., t=dt)` with a scalar raises ValueError | `dt=dt` |
| variants.md:125-126 | `model.ensemble.coef_list` fails (dict) | `model.ensemble["coef_list"]`, or change the property |
| variants.md:149-156 | `parameterized(...)` with `u=mus` "passed as controls" | Fine. Also show the equivalent `Polynomial(1).on([2]) * Polynomial(3).on([0, 1])`. |
| variants.md table | Cites FEATURE_MATRIX IDs (OPT-18, ...) | Keep IDs in a final column at most |
| tutorial 04, l.57-59 | Header column "threshold" printed from key `r['sparsity']` | The selection table key should name what it holds. If the knob is generic, the header should say "sparsity (threshold/λ/α)". |
| tutorial 04, l.37, 77-80 | Picking one coefficient needs `model.coefficients[model.term_names.index("v"), names.index("v")]` | Add a labelled accessor (e.g. `model.coefficient("v", in_equation="v")`, or `coefficients()` returning a labelled mapping). Coordinate with auditor A. |
| tutorial 04 | Library/optimizer use is implicit (defaults). `degrees=(1, 2)` is consistent with `Polynomial.degree` | Keep |
| EXCLUSIONS.md:50 | "Native code exposes an explicit `solver=`", but no such argument exists | Correct the sentence |
| EXCLUSIONS.md:52 | Says OPT-18 goes through the adapter, and the native error message names the adapter path | Fine in EXCLUSIONS. The *error message* should not. |

---------------------------------------------------------------------------------------------

## 2. Redundant APIs, unnecessary abstractions and inconsistent conventions

### 2.1 Same concept, different names

| Concept | Spellings (file:line) | Proposal |
|---|---|---|
| Sparsity knob | `STLSQ.threshold` (optimizers.py:264), `SR3.lam` (:488), `Lasso.alpha` (:996). select.py:315-322 and :433-445 need isinstance chains to map them, and reimplement `SR3.l0_weight` at :438 | Keep the literature names (λ is "threshold" in STLSQ papers, λ in SR3, α in sklearn Lasso). Add a private protocol `opt._sparsity` / `opt._with_sparsity(v)` on each class, so select drops its isinstance chains (−~15 lines). Public bridge: `SR3.from_threshold(...)`. |
| `alpha` | Ridge in STLSQ (:265), L1 weight in Lasso (:996), the ridge grid `alphas=` in select.py:347 | Document it. In select, rename the pool axis `alphas` → `ridge_alphas` (it does not apply to Lasso, where alpha is the sparsity axis) [auditor of select to confirm]. |
| Derivative order | `FiniteDifference.d` (differentiation.py:135), `SmoothedFiniteDifference.d` (:172), `finite_difference(d=)` (:74), `PDELibrary.derivative_order` (pde.py:333), `WeakPDELibrary.derivative_order` (weak.py:214) | `derivative_order` everywhere natively. compat keeps `d`. |
| Polynomial degree | `Polynomial.degree`, `SmoothedFiniteDifference.polyorder` (scipy), `SavitzkyGolay.order` | `degree` for SavitzkyGolay. `polyorder` stays (scipy). |
| `order` | FD accuracy order vs SG polynomial degree | See above. After the SG rename `order` has one meaning. |
| `d` | Derivative order (differentiation) vs number of inputs (`Library.terms(d)`, `n_terms(d)`, `exponents(d)`) | `n_inputs` in the library protocol. |
| Column/term names | `Library.names()` (libraries.py:110 etc.), `Custom(names=)` → field `names_` (:215), `FunctionLibrary.column_names` (:302), `model.term_names` (model.py:357), "candidates" (`n_candidates_to_drop`), "features" (variants.md:5, `reorder_constraints(n_features)`) | One word, "term": `term_names()`, `function_names=`, `n_terms_to_drop`, `n_terms`. |
| Coefficients | `Result.coef`, `EnsembleResult.coef_list`, `model.coefficients` | `coefficients` everywhere users can see it. |
| Sample timing | `FiniteDifference.__call__(x, dt)` takes a scalar or an array; `finite_difference(x, dt, ..., t=)` takes both; `sindy.fit(x, dt=, t=)`; C4 says `differentiate(X, t)` | Differentiators take `(x, dt=None, t=None)`, the same as `sindy.fit`. |
| Group/shared fits | `fit_group` (STLSQ, Ensemble), `fit_blocks` (Ensemble only) | `fit_shared_support` / `fit_trajectories`, or private. They are protocol hooks between SINDy.fit and optimizers. |
| `from_params` | Module function in libraries/optimizers/differentiation, classmethod on Ensemble | One private `_from_params` per module. |
| Weighting switch | `regularizer="weighted_l1"` and `weights=` must agree (optimizers.py:504-517) | `weights` alone switches weighting on. |
| Constraint layout | `constraint_order="target"` vs `reorder_constraints(...)` | Keep the argument. Move the function to compat. |

### 2.2 Two ways to do the same thing

- `Tensor((a, b))` vs `a * b`. `Subset(lib, inputs)` vs `lib.on(inputs)`.
  `parameterized(f, p, n, m)` vs `p.on(range(n, n+m)) * f.on(range(n))`. Teach the operators.
  Keep the classes non-top-level.
- `FiniteDifference()(x, dt)` vs `finite_difference(x, dt)`. Also `__call__` vs `apply` on every
  differentiator (three near-identical `apply` bodies, differentiation.py:144-148, 193-200,
  263-265).
- `ConstrainedSR3(...)` vs a possible `SR3(constraint_lhs=...)`: SR3 already carries the
  `_constraints` hook and the `project_output` read (optimizers.py:595, :599 read
  `self.project_output` in SR3.fit, an attribute only the subclass defines).
- `SR3.l0_weight` vs select's inline formula (select.py:438).
- `model.ensemble` (dict) vs `EnsembleResult` fields (object). Two shapes for the same data.

### 2.3 Unnecessary abstractions / concepts

- `threshold_units`: a second axis on top of `normalize_columns`, pending Q-08. Decide, then remove it.
- `inequality_constraints=False`: an argument that only raises.
- `weighted_*` regularizer names: they encode `weights is not None`.
- The `FunctionLibrary` vs `Custom` distinction: both mean "my own functions". Keep one public
  name (C4 requires the *capability*, not the class name).
- `Concat`/`Tensor`/`Subset` as user-facing types: they are implementation details of `+`, `*` and `.on`.
- `SolverStatus` in `sindy.__all__`: users never construct it.

### 2.4 Property vs method, other conventions

- Libraries: `terms()`, `names()` and `n_terms()` are methods because they need `n_inputs`. Fine.
- Optimizer configs are frozen dataclasses with a `replace` method. Libraries and differentiators
  likewise (`replace = replace`). Consistent. Keep.
- `Polynomial.include_bias=True` vs `Custom.include_bias=False`. `Polynomial.interaction_only=False`
  vs `Custom.interaction_only=True`. Same names, opposite defaults (PySINDy parity). Document them
  in one table in the library docstring.

---------------------------------------------------------------------------------------------

## 3. Error and warning messages

| file:line | Current text | Problem | Proposed rewrite |
|---|---|---|---|
| libraries.py:31-34 | (no check) | `Polynomial(2) + 3` → later `AttributeError: 'int' object has no attribute 'terms'` | Return `NotImplemented` → `TypeError: unsupported operand type(s) for +: 'Polynomial' and 'int'` |
| libraries.py:55 | "library column index out of range" | No values | "library column index {c.max()} out of range for {n_terms} terms" |
| libraries.py:209 | "Custom needs at least one function" | OK | Keep |
| libraries.py:301-302 | "library function returned shape (..), expected (..)" | OK | Keep |
| libraries.py:368 | "a tensor product needs at least two libraries" | OK, but the user only reaches it via `Tensor(...)` | Keep |
| libraries.py:461 | "a {kind} library holds user functions that cannot be serialized; pass library= when loading" | `kind` shows "callable"/"custom", internal type keys | "this model's library uses your own Python functions, which are not saved; pass the same library= to load()" |
| optimizers.py:113 | "expected Θ (N, P) and Y (N, D); got ..." | Greek in an error is OK for standalone optimizer use | Keep; add "(library matrix, targets)" |
| optimizers.py:115 | "Θ and Y must be finite" | Through `SINDy.fit` the usual cause is a library function producing inf/NaN (e.g. 1/x, log x) | "the library matrix Θ or the targets contain NaN/inf; check library functions such as 1/x or log(x) on your data" |
| optimizers.py:134 | "normalize_columns: library column(s) [..] are identically zero ..." | OK | Keep (would read better with term names, which the optimizer does not have) |
| optimizers.py:276-278 | "threshold must be non-negative", "alpha must be non-negative" | No value | "...got {value!r}" |
| optimizers.py:286 | "... sparse_ind must be a non-empty list ... (OPT-10)" | Internal ID | Drop "(OPT-10)" |
| optimizers.py:374 | message "threshold 0.1 eliminated every term" with state "converged" | An all-zero model is reported as converged with no warning | Keep the state (C5). Consider a UserWarning "threshold=0.1 removed every term; lower the threshold" at the model level [design decision]. |
| optimizers.py:505-508 | `NotImplementedError`: "regularizer 'weighted_l1' needs per-coefficient weights: pass weights= ... (FEATURE_MATRIX OPT-13)" | Wrong class (missing argument = ValueError) and an internal ID. variants.md:164 admits it is "kept for existing tests" | Remove the case by the `weights`-implies-weighting proposal. Otherwise ValueError without the ID. |
| optimizers.py:511, :515, :536 | "... (OPT-13)" | Internal ID | Drop the ID |
| optimizers.py:519-523 | "nu must be positive", "tol must be positive", "lam must be non-negative" | No value | Add `got {v!r}` |
| optimizers.py:620 | "constraint matrix with K columns is not a multiple of n_features=P" | `n_features` = library terms | "... not a multiple of the number of library terms P" |
| optimizers.py:776-784 (`_blown_up_message`) | ~5 lines with "column-normalized units", "nearly dependent directions", "1/cond in C" | Expert-only, but correct and actionable | Shorten the lead: "FAILED: two or more constraint rows are nearly identical but ask for different values, which forces coefficients of size {F}. Remove near-duplicate rows or check constraint_rhs." Keep the numbers after it. |
| optimizers.py:827-830 | UserWarning "constraints are nearly dependent: cond = ... over the r retained directions (> 1/sqrt(eps)) ..." | OK for experts | Keep |
| optimizers.py:834-837 | "constraints are inconsistent: rank(C) = r but rank([C | d]) = r'; ... Check the right-hand side and the constraint order ('feature' vs 'target')." | Good | Keep |
| optimizers.py:863-864 | `FloatingPointError` "constraint Schur complement below its certified bound (λmin ...)" | Jargon. Users cannot act on it | "internal error in the constrained solve (please report); λmin=..." |
| optimizers.py:909-913 | NotImplementedError "inequality constraints (FEATURE_MATRIX OPT-18) need a QP solver (cvxpy), ... (CONTRACTS C9, D-0014 Q-09). Use PySINDy's ... through the benchmark reference adapter sindy-bench/adapters/pysindy_ref.py (sindy-ref environment)." | Repository-internal paths, environment names and decision IDs | Remove the argument natively. In compat: "inequality constraints are not supported (they need a QP solver); use PySINDy's ConstrainedSR3 for them." |
| optimizers.py:915-916 | "ConstrainedSR3 needs constraint_lhs and constraint_rhs; use SR3 for an unconstrained fit" | Good | Keep |
| optimizers.py:926-927 | "unbias=True refits without the constraints; use project_output=True (the default) ..." | Good (rename the argument if `project_output` is renamed) | Keep |
| optimizers.py:932-933 | "constraint_lhs has K columns; this problem has P·D = ..." | Good | Keep |
| optimizers.py:946-948 | UserWarning "n of m equality constraints are redundant (rank r); ... (OPT-17)" | Internal ID | Drop "(OPT-17)" |
| ensemble.py:70 | "Ensemble needs a base optimizer with a fit method" | OK | Keep |
| ensemble.py:74-75 | "... otherwise use the base optimizer directly (ENS-01)" | Internal ID | Drop the ID |
| ensemble.py:122-124 | 'mode="shared_support" needs a group-sparse base optimizer and SR3 has none (STLSQ provides a group threshold; FEATURE_MATRIX PR-02).' | Internal ID; "group-sparse" is jargon | 'mode="shared_support" works only with STLSQ (it needs one support shared by all trajectories); SR3 does not support it' |
| ensemble.py:165-166 | "n_candidates_to_drop=k must be smaller than the number of library columns (P) (ENS-02)" | ID; "candidates" vs "columns" | "n_terms_to_drop=k must be smaller than the number of library terms (P)" |
| ensemble.py:170-172 | "library_ensemble=True drops library columns, but the base optimizer holds per-column settings ['sparse_ind']; unsupported combination (docs/guide/variants.md)" | OK | Keep (update names) |
| ensemble.py:182-183 | "... (ENS-01)" | ID | Drop |
| ensemble.py:251-253 | UserWarning "the median of constrained ensemble members violates the equality constraints (max |C·vec(Ξ) - d| = ...); ..." | Good, actionable | Keep |
| ensemble.py:272-273 | "this Ensemble used a custom aggregator callable, which cannot be restored from JSON; rebuild the optimizer in code" | Good | Keep |
| differentiation.py:37 | "a stencil of n points cannot approximate derivative order d" | OK | Keep |
| differentiation.py:90-91 | "finite differences of order 2 for derivative 1 need at least N samples, got M" | Good | Keep |
| differentiation.py:122 | "d (derivative order) must be a positive integer, got ..." | The name needs a gloss | "derivative_order must be ..." after the rename |
| differentiation.py:125-126 | "an even derivative (d=2) with odd accuracy order=1 cannot be reached with this stencil family; use order=2" | Good | Keep (rename `d`) |
| differentiation.py:161-162 | "Savitzky-Golay window_length=11 exceeds the N available samples" | Good | Keep |
| differentiation.py:182 | "need 0 <= polyorder < window_length" | No values | Add `got polyorder=..., window_length=...` |
| differentiation.py:195-197 | "Savitzky-Golay smoothing assumes uniform sampling; on an irregular time grid pass smoother= ... or use FiniteDifference / SavitzkyGolay ..." | Good. It also shows why the two SG classes confuse | Keep |
| differentiation.py:236 | "order must be a positive integer (degree >= 1 to differentiate)" | It explains `order` as `degree` | "degree must be >= 1" after the rename |
| differentiation.py:238 | "left and right must be non-negative and not both zero" | OK | "window must be positive" after the rename |
| differentiation.py:255-256 | "window at sample i has k points, fewer than order + 1 = ...; widen left/right" | Good | Keep (rename) |
| differentiation.py:281 | "a custom smoother cannot be restored; pass differentiation=" | Good | Keep |

---------------------------------------------------------------------------------------------

## 4. Simplification of common workflows (before / after)

All "after" forms are v2 proposals. Current forms keep working through aliases.

**4.1 Polynomial plus trig terms, only on the states (not on the control)**
```python
# before
lib = sindy.Polynomial(2) + sindy.Subset(sindy.Fourier(1), (0, 1))
# after (already possible today; teach only this form)
lib = sindy.Polynomial(2) + sindy.Fourier(1).on([0, 1])
```

**4.2 Own functions**
```python
# before: two classes, two "names" spellings
lib = sindy.Custom([np.exp, lambda x, y: x / y], names=["exp({})", "{}/{}"])
lib = sindy.FunctionLibrary(lambda X: X[:, :1] * X[:, 1:], column_names=("x y",))
# after
lib = sindy.Custom([np.exp, lambda x, y: x / y], function_names=["exp({})", "{}/{}"])
lib = sindy.Custom.from_function(lambda X: X[:, :1] * X[:, 1:], term_names=["x y"])
```

**4.3 Parameterized (SINDy-CP)**
```python
# before
lib = sindy.parameterized(sindy.Polynomial(3), sindy.Polynomial(1), n_states=2, n_parameters=1)
# after (operators only; or keyword-only parameterized(states=..., parameters=...))
lib = sindy.Polynomial(1).on([2]) * sindy.Polynomial(3).on([0, 1])
model = sindy.fit(xs, dt=dt, u=mus, library=lib)
```

**4.4 Keep some terms unthresholded**
```python
# before: list the columns that ARE thresholded, by index
opt = sindy.STLSQ(threshold=0.1, sparse_ind=(4, 5, 6, 7, 8, 9))
# after: list what to keep (indices now; names if resolved at the model level)
opt = sindy.STLSQ(threshold=0.1, keep_terms=(0, 1, 2, 3))
```

**4.5 SR3 at a known threshold**
```python
# before
opt = sindy.SR3(lam=sindy.SR3.l0_weight(0.1, nu=1.0), nu=1.0)
# after
opt = sindy.SR3.from_threshold(0.1, nu=1.0)          # regularizer="l0"
```

**4.6 Weighted SR3**
```python
# before: two switches that must agree
opt = sindy.SR3(lam=0.1, regularizer="weighted_l1", weights=w)
# after
opt = sindy.SR3(lam=0.1, regularizer="l1", weights=w)
```

**4.7 Equality-constrained SR3**
```python
# before
opt = sindy.ConstrainedSR3(lam=0.1, constraint_lhs=C, constraint_rhs=d)
model.status.solver.constraint_residual        # the docs say model.solver_status (wrong)
# after (merge option; ConstrainedSR3 stays as an alias)
opt = sindy.SR3(lam=0.1, constraint_lhs=C, constraint_rhs=d)   # enforce_constraints=True
```

**4.8 Ensemble (E-SINDy)**
```python
# before
ens = sindy.Ensemble(sindy.STLSQ(0.1), library_ensemble=True, n_candidates_to_drop=2,
                     n_subset=500, seed=0)
model = sindy.fit([x1, x2], dt=dt, optimizer=ens)
model.ensemble["inclusion"]                      # dict; docs show attribute access
# after
ens = sindy.Ensemble(sindy.STLSQ(0.1), library_bagging=True, n_terms_to_drop=2,
                     n_samples=500, seed=0)
model.ensemble.inclusion_probability
```

**4.9 Derivatives**
```python
# before
x_dot = sindy.FiniteDifference(order=2, d=1)(x, t)    # an array t passed as "dt"
x_dot = sindy.SavitzkyGolay(left=0.25, right=0.25, order=3)(x, dt)
x_dot = sindy.SavitzkyGolay(left=5, right=5, order=3, iwindow=True)(x, dt)
# after
x_dot = sindy.FiniteDifference(order=2, derivative_order=1)(x, t=t)
x_dot = sindy.SavitzkyGolay(window=0.5, degree=3)(x, dt=dt)
x_dot = sindy.SavitzkyGolay(window_samples=11, degree=3)(x, dt=dt)
```

**4.10 Reading one coefficient** (tutorial 04 l.37; needs model support, see auditor A)
```python
# before
model.coefficients[model.term_names.index("v"), model.feature_names.index("v")]
# after (one option)
model.coefficient("v", equation="v")
```

---------------------------------------------------------------------------------------------

## 5. SLOC impact and public-surface reduction

### 5.1 Code that the proposals remove or shrink (rough, physical lines)

| Proposal | Module | Est. lines |
|---|---|---|
| Delete dead first `_forced_split` (l.642-653) | optimizers | −12 |
| Remove native `inequality_constraints` (field + raise) | optimizers | −8 |
| `weights` implies weighting; drop `weighted_*` validation/errors, `_reg` simplification | optimizers | −12 |
| Decide Q-08 and drop `threshold_units` (field, validation, unit plumbing in `_stlsq`, docstring) | optimizers | −15 |
| Merge ConstrainedSR3 into SR3 (one `__post_init__`, one class header, drop ensemble isinstance, from_params key) | optimizers, ensemble | −15 |
| Private sparsity protocol replaces isinstance chains in select | select | −15 |
| Move `reorder_constraints` to compat (compat already holds the "target" logic) | optimizers | −0 (moves ~20) |
| One `_from_params` per module, symmetric with `params()`; Ensemble's classmethod folded | all four | −10 |
| `apply` once in a small base / mixin for the three differentiators | differentiation | −8 |
| SmoothedFiniteDifference as FiniteDifference plus smoother (shared validation, params) | differentiation | −20 |
| Drop `Subset`/`Tensor` from the top level (no code change), `FunctionLibrary` folded into `Custom.from_function` | libraries | −10 |
| Shorten docstrings that repeat review history (ConstrainedSR3 ~30 lines, `_blown_up_check` ~20, STLSQ.fit_group ~14, `_row_violation` ~12) | optimizers | −50 (docstrings; NCSL unaffected) |
| Ensemble `fit` / `fit_blocks` / `fit_group` share one draw loop | ensemble | −15 |
| **Subtotal from naming and API proposals** | | **≈ −140 to −190** |

The biggest single block in scope is the M7-R5 constraint blow-up check:
`_weak_split`, `_forced_split`, `_strong_fit_misfit`, `_blown_up_check`, `_blown_up`,
`_blown_up_message`, `_row_violation`, `_row_cond`. That is optimizers.py:638-811, ~175 lines plus
~60 lines of variants.md. It is frozen M7 behaviour (it sets `state="failed"`), so it stays in v1.
For the 4,000-5,000 SLOC goal it is the clearest candidate for a v2 decision: keep the exact
feasibility checks (inconsistent → raise, redundant → warn, per-row residual) and replace the
two-clause blow-up rule with a warning carrying row cond and `constraint_residual`. That would save
~120-150 more lines, but it is a behaviour change for the user to decide, not a rename.
Similarly, the certified Gram/Cholesky gate (`_gram_radius`, `_solve_block`; ~50 lines) is
contract-backed (C5 D-0016), so it stays.

Overall: these four modules are ~1,810 non-comment lines (≈ 1,620 without docstrings). The
proposals bring them to ≈ 1,450-1,500 without touching contract behaviour, or ≈ 1,330 with the
optional blow-up simplification.

### 5.2 Public names that can leave the top level (`sindy.__all__`)

Currently 18 top-level names come from these four modules. Proposed top level (11):
`Polynomial, Fourier, Custom, STLSQ, SR3, Lasso, Ensemble, FiniteDifference,
SmoothedFiniteDifference, SavitzkyGolay, ConvergenceWarning` (+ `ConstrainedSR3` as an alias
during deprecation).

Moved out of the top level (still importable from their module, so the frozen import paths keep
working through aliases): `Tensor`, `Subset` (→ `sindy.libraries`), `FunctionLibrary` (→
`Custom.from_function`, alias kept), `parameterized` (keep, or → compat), `SolverStatus` (→
`sindy.optimizers`), `reorder_constraints` (→ `sindy.compat`), `finite_difference` (→
`sindy.differentiation`), and the module `sindy.ensemble` from `__all__` (the class stays
top-level).

Made private inside modules (no underscore today, not exported, but look public):
`poly_exponents, n_poly_terms, poly_name, eval_monomials, arity, from_params` (×3),
`lstsq_svd, prox, penalty, warn_if_not_converged, THRESHOLD_UNITS, REGULARIZERS, AGGREGATORS,
fornberg_weights, savgol`, and `fit_group` / `fit_blocks` (protocol hooks; rename or underscore).
Keep `RANK_CERT`, `GRAM_COND_MAX` (named in CONTRACTS C5).

### 5.3 Names worth keeping as they are

`Polynomial(degree, include_bias, interaction_only)`, `Fourier(n_frequencies, include_sin,
include_cos)`, `+`/`*`/`.on`, `transform`, `terms`, `n_terms`, `params`, `replace`, `STLSQ(threshold,
alpha, max_iter, normalize_columns, unbias, initial_guess)`, `SR3(lam, nu, regularizer, tol)`,
`Lasso(alpha, tol, max_iter)`, `constraint_lhs/rhs`, `ConvergenceWarning`, the `SolverStatus` fields
(except Lasso's `objective`), `Ensemble(optimizer, bagging, n_models, with_replacement,
aggregator, seed)`, `FiniteDifference(order, boundary)`, `SmoothedFiniteDifference(window_length,
polyorder, regress_on_smoothed, smoother)`, `smooth`. These are established literature, sklearn,
scipy or PySINDy terms, or plain English.
