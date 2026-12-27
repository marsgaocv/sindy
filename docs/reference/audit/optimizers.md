# Upstream PySINDy audit: sparse-regression optimizers

Scope: every class in `pysindy/optimizers/` from the pinned **v2.1.0** snapshot
(`/home/mars/sindy_upstream/pysindy-v2.1.0`), plus helpers in `pysindy/utils/base.py`
(prox/regularization/trimming). The installed `sindy-ref` package was checked against the snapshot
(`diff -r` of `optimizers/` and `utils/base.py`: identical). Post-v2.1.0 `main` changes are listed in §1.6.
PySINDy is a reference here, not ground truth. Each optimizer is compared with the paper it cites.

Environment for the experiments: Python 3.11, numpy 2.4.6, scipy 1.17.1, sklearn 1.9.1, 80 CPUs.
The optional deps (cvxpy 1.10.0 with OSQP/Clarabel/SCS/HiGHS, gurobipy 14.0.0 restricted licence,
jax/numpyro 0.10.2/0.23.0) were first missing from `sindy-ref`. I installed them with `pip --target` into
the scratchpad. While I was working, **someone else also installed them into `sindy-ref` site-packages
(timestamps 16:12 PST)**, and that changed cvxpy's solver choice (see B-17). Probe scripts:
`/tmp/claude-1038/s/872701439633/scratchpad/audit_opt/e*.py` (`common.py` has the Lorenz generator
and an independent STLSQ). Line refs are `file:line` relative to `pysindy/optimizers/` unless stated.

---------------------------------------------------------------------------------------------------

## 1. Architecture summary

### 1.1 Class hierarchy

```
sklearn.BaseEstimator, abc.ABC
└── _BaseOptimizer                         base.py:78   (coef_/intercept_ annotations, complexity)
    └── BaseOptimizer(LinearRegression, _BaseOptimizer)  base.py:88   fit() template, _unbias()
        ├── STLSQ                          stlsq.py:14
        ├── SSR                            ssr.py
        ├── FROLS                          frols.py:9
        ├── SBR            (jax, numpyro)  sbr.py:18
        ├── MIOSR          (gurobipy)      miosr.py
        ├── WrappedOptimizer               wrapped_optimizer.py  (MultiOutputRegressor around any sklearn regressor)
        ├── EnsembleOptimizer              base.py:277 (bagging / library ensembling around another BaseOptimizer)
        └── SR3                            sr3.py:15
            ├── SINDyPI    (cvxpy)         sindy_pi.py   (deprecated on main)
            └── ConstrainedSR3 (cvxpy*)    _constrained_sr3.py:21
                ├── StableLinearSR3        stable_linear_sr3.py:21
                └── TrappingSR3 (cvxpy hard import) trapping_sr3.py:50
```
`__init__.py` imports the optional classes in `try/except (ImportError, NameError)`, so a missing
dependency makes the class disappear from the namespace without any message (`__all__` still lists it).
*ConstrainedSR3 imports cvxpy softly (`_constrained_sr3.py:6-12`). But the annotation `xi: cp.Variable`
in `_calculate_penalty` (`:219`) is evaluated at class-definition time, and there is no
`from __future__ import annotations`. So without cvxpy the class raises `NameError`, it is dropped,
and the `cvxpy_flag` check at `:169` is dead code. In effect cvxpy is a hard dependency of
ConstrainedSR3, **even for equality-only constraints, which are solved in closed form** (B-12).

### 1.2 `BaseOptimizer.fit` flow (base.py:183-263)
1. Wrap `x_`, `y` as `AxesArray`. `drop_nan_samples` drops a row only if *all* its entries are NaN
   (`utils/base.py:128`, uses `.any()` of non-NaN). A single NaN entry is passed through and then
   rejected by `check_X_y` ("Input X contains NaN").
2. `_preprocess_data` (base.py:42): `check_array` copies when `copy_X`. `sample_weight` becomes a
   row scaling by `sqrt(w)` (sparse diagonal matmul). No centering (`fit_intercept=False` is forced).
3. 1-D `y` is reshaped to `(n,1)`. `ind_ = ones((n_targets, n_features))`. `Theta_ = x`
   (unnormalized, after weighting).
4. `normalize_columns` divides each column by its L2 norm (`_normalize_features`, base.py:457). There is
   no guard for zero norms.
5. Initial guess: `np.linalg.lstsq(x_normed, y).T` (SVD, min-norm) **always computed** unless
   `initial_guess` is given. `initial_guess` is used as-is, **in normalized units** if
   `normalize_columns` (B-6).
6. `history_ = [coef_]`, then `_reduce(x_normed, y, **reduce_kws)` (abstract).
7. `ind_ = |coef_| > 1e-14` (absolute, on the normalized scale).
8. `unbias`: for each target, `LinearRegression(fit_intercept=False)` (scipy `lstsq`) on the support columns
   (base.py:265-274).
9. If normalized: `coef_`, `coef_full_` and every `history_[i]` are divided by `feat_norms`.
10. `intercept_ = 0.0` (a Python float, not the annotated `(n_targets,)` array).
`predict` is inherited from `LinearRegression` (`X @ coef_.T + intercept_`).

### 1.3 Coefficient conventions
- Public `coef_`: shape **(n_targets, n_features)**, always 2-D (1-D `y` gives `(1, p)`). `SINDy.coefficients()`
  returns `optimizer.coef_` directly (`_core.py:145`).
- Internally SR3 and its subclasses work with **(n_features, n_targets)** (`coef_sparse = self.coef_.T`,
  sr3.py:320) and transpose back at the end. Weighted `reg_weight_lam` is given by the user as
  `(n_targets, n_features)` and **transposed in `__init__`** (sr3.py:192-193). That breaks sklearn
  `clone` (B-8).
- Constraint vectors for ConstrainedSR3/MIOSR are flattened over `n_targets*n_features` in either
  "target" order (default, but it emits a deprecation warning on every fit) or "feature" order.
- STLSQ with `sparse_ind` changes the meaning of `coef_`: it holds **only the `sparse_ind` columns**
  `(n_targets, len(sparse_ind))`, and the rest goes to `optvar_non_sparse_` (stlsq.py:276-281).
- SINDyPI: `coef_` is `(n_features, n_features)`. Row i is the implicit model for library term i.
- `iters` means different things: STLSQ counts ridge solves (per target per sweep: 6 for 2 sweeps × 3
  targets, Exp. E1), SR3 counts outer iterations, FROLS/SSR count ridge calls.
- `complexity` = `count_nonzero(coef_)` (+intercept). STLSQ overrides it and adds 1 when `threshold == 0`
  (B-20).

### 1.4 Multi-target handling
- STLSQ, SSR, FROLS, MIOSR (dimension-wise mode): python loop over targets, independent fits. *However*
  SSR's model selection and its loop stop condition are joint (B-4). FROLS's loss is summed across
  targets (B-2).
- SR3: one Cholesky factor `(XᵀX + I/ν)` shared by all targets, solved with a matrix RHS (vectorised).
- ConstrainedSR3/StableLinear/Trapping: the coefficient matrix is flattened. Constraints may couple
  targets. The cvxpy paths build a dense block-diagonal `x_expanded` of size `(n·m) × (m·p)`
  (`_constrained_sr3.py:328-333`), which is O(n m² p) memory.
- MIOSR default (`target_sparsity=5`) puts **one cardinality budget on all targets combined**.
- WrappedOptimizer: `sklearn.multioutput.MultiOutputRegressor` (per-target clones).

### 1.5 Sklearn conformance problems (cross-cutting)
- `BaseOptimizer.set_params` returns `None` and calls `self.__post_init_guard` without parentheses, so it
  never runs (base.py:168-170; B-7).
- Several `__init__` mutate or derive parameters: SR3 transposes `reg_weight_lam`; TrappingSR3
  builds and concatenates constraints, reseeds the global RNG, and takes `**kwargs` (clone drops
  them, B-9). EnsembleOptimizer mutates `n_subset` and `coef_list` during fit. SINDyPI mutates
  `model_subset` and prints. SBR pops `seed` from the user's `mcmc_kwargs`.
- `STLSQ._regress` would mutate `self.alpha` (dead code, B-10).

### 1.6 Upstream `main` changes after v2.1.0 (111 commits)
`git diff --stat v2.1.0 main -- pysindy/optimizers`: new `evidence_greedy.py` (644 lines: `EvidenceGreedy`,
a backward-elimination search on Bayesian evidence with a Gaussian prior, default `normalize_columns=True`
that normalizes *targets too*). `base.py` now has an abstract `fit` and NaN handling moved out of the
optimizer. `SINDyPI` is deprecated in favour of a `ParallelImplicitSINDy` model. Sample weights (#673)
reworked. Older relevant fixes: #544 (prox/regularization shapes, ConstrainedSR3 penalty),
#548 (threshold→`reg_weight_lam`), `4d27145`/`6747bf7`/`9b5130a` (SSR model selection reworked
three times), `1e5fb9e` (FROLS history as list), `42e12e7` (SR3 pickling).

---------------------------------------------------------------------------------------------------

## 2. Capability inventory

| optimizer / arg | file:line | default | optional dep | notes |
|---|---|---|---|---|
| **BaseOptimizer** | base.py:88 | | sklearn | abstract `_reduce` |
| max_iter | base.py:146 | 20 | | `<=0` → ValueError (init only) |
| normalize_columns | :147 | False | | L2 column norms. Thresholds and penalties act on the **normalized** scale |
| initial_guess | :148 | None | | (p,) reshaped to (1,p). Normalized units if normalize_columns |
| copy_X | :149 | True | | passed to `check_array` |
| unbias | :150 | True | | lstsq refit on support. Several subclasses default False or forbid it |
| fit(x, y, sample_weight, **reduce_kws) | :183 | | | sqrt-weight row scaling. Extra kwargs go to `_reduce` |
| attrs: coef_, ind_, history_, Theta_, iters, intercept_(=0.0) | | | | `coef_full_` rescaled if present |
| **STLSQ** | stlsq.py:14 | | | sequentially thresholded ridge |
| threshold | :104 | 0.1 | | `>=` keeps (stlsq.py:141). <0 → ValueError |
| alpha | :105 | 0.05 | | ridge weight, sklearn `ridge_regression` (Cholesky of XᵀX+αI) |
| max_iter | :106 | 20 | | sweeps. ConvergenceWarning text is broken (B-11) |
| ridge_kw | :107 | None | | forwarded to `ridge_regression` (solver etc.); to `LinearRegression` if sparse_ind |
| sparse_ind | :112 | None | | threshold only these columns. Broken with unbias=True (B-5) |
| verbose | :111 | False | | prints table |
| unbias | :113 | True | | |
| attrs: optvar_non_sparse_, ind_non_sparse_ | :280 | | | only with sparse_ind |
| **SR3** | sr3.py:15 | | | Zheng et al. 2019 |
| reg_weight_lam | :140 | 0.005 | | scalar or (m,p) array (weighted_*). Stored transposed |
| regularizer | :141 | "L0" | | l0,l1,l2,weighted_l0/l1/l2 (case-insens.) |
| relax_coeff_nu | :142 | 1.0 | | ν>0. Also the implicit ridge 1/ν in the w-step |
| tol | :143 | 1e-5 | | on ‖u_k−u_{k−1}‖_F/ν (absolute) |
| trimming_fraction | :144 | 0.0 | | (0,1]. Incompatible with unbias |
| trimming_step_size | :145 | 1.0 | | |
| max_iter | :146 | 30 | | **<10 crashes** (B-1) |
| verbose, copy_X, initial_guess, normalize_columns, unbias(=False) | :147-151 | | | |
| calculate_l0_weight(thr, ν) | :209 | | | λ = thr²/(2ν) |
| enable_trimming / disable_trimming | :222/:235 | | | disable sets trimming_fraction=None |
| attrs: coef_full_, objective_history (no trailing _), trimming_array, history_trimming_ | :378-382 | | | |
| **ConstrainedSR3** | _constrained_sr3.py:21 | | cvxpy (de facto hard) | Champion et al. 2020 |
| reg_weight_lam / regularizer | :103/104 | 0.005 / "l0" | | ineq requires convex (l1/l2) |
| constraint_lhs, constraint_rhs | :110-111 | None | | (k, m·p), (k,) |
| constraint_order | :112 | "target" | | "target" → `reorder_constraints` → deprecation warning every fit |
| equality_constraints | :116 | False | | auto-True with warning if lhs given and neither flag |
| inequality_constraints | :117 | False | cvxpy | single convex solve, **no SR3 relaxation** |
| constraint_separation_index | :118 | None | | rows `[:idx]` ineq, `[idx:]` eq |
| verbose_cvxpy | :120 | False | | |
| tol / max_iter | | 1e-5 / 30 | | **passed to the cvxpy solver as eps_abs/eps_rel/max_iter** (OSQP-specific, B-17) |
| trimming_* | | | | ignored on the inequality path |
| **StableLinearSR3** | stable_linear_sr3.py:21 | | cvxpy | linear-only library assumed |
| reg_weight_lam / regularizer | :96/97 | 0.1 / "l1" | | nonzero λ → cvxpy each iteration |
| gamma | :114 | -1e-8 | | eigen real parts clipped to ≤ γ |
| constraint_separation_index | :111 | 0 | | differs from parent default None |
| alpha_A | :139 | =relax_coeff_nu | | not a parameter (set in init) |
| attrs: eigs_history (actually singular values), coef_history | :337-338 | | | |
| **TrappingSR3** | trapping_sr3.py:50 | | cvxpy (hard import :12) | Kaptanoglu et al. 2021 |
| _n_tgts | :205 | None→1 (+warning) | | required. Data-dependent parameter at init |
| _include_bias, _interaction_only | :206-207 | False | | must match the library. Library assumed quadratic poly |
| method | :208 | "global" | | "global" (auto energy-preserving constraints) or "local" |
| eta | :209 | None→1e20 | | stability-term weight. None effectively disables trapping |
| eps_solver | :210 | 1e-7 | | cvxpy tol |
| alpha, beta | :211-212 | None→1e20 | | local-method penalties on ‖Q‖, ‖Q_ijk+Q_jik+Q_kij‖ |
| mod_matrix | :213 | None→I | | Lyapunov matrix P |
| alpha_A, alpha_m | :214-215 | eta, 1e-2·eta | | step sizes. Doc says alpha_m default 0.1·eta (mismatch) |
| gamma | :216 | -0.1 | | NSD projection bound |
| tol_m | :217 | 1e-5 | | m convergence (L1 norm of change) |
| regularizer | :218 | "l1" | | l1/l2 (weighted) only |
| m0 | :219 | None→random | | **`np.random.seed(1)` global**, values in [-2,0] (doc: [-1,1]) |
| A0 | :220 | None→diag(γ) | | |
| **kwargs | :221 | | | forwarded to ConstrainedSR3. **Dropped by clone** (B-9) |
| attrs: A_history_, m_history_, p_history_, PW_history_, PWeigs_history_, PC_, PL_, PL_unsym_, PQ_, PT_, PM_, objective_history | | | | |
| **SSR** | ssr.py:99 | | | Boninsegna et al. 2018 |
| alpha | | 0.05 | | ridge |
| max_iter | | 20 | | **caps the path length** (p>21 never reaches small models) |
| ridge_kw | | None | | |
| criteria | | "coefficient_value" | | or "model_residual" (O(p²) ridge solves per step) |
| kappa | | None | | None → "inflection" selection. Else L0 penalty κ·cond(Θ) |
| attrs: err_history_ | | | | |
| **FROLS** | frols.py:80 | | | Billings 2013 (OLS/ERR) |
| kappa | :84 | None | | L0 penalty κ·cond(Θ) |
| max_iter | :85 | 10 | | max model size explored = max_iter (see B-3) |
| alpha, ridge_kw | :86-87 | 0.05, None | | ridge used to back-substitute the triangular A |
| attrs: ERR_global, loss_ | | | | |
| **SBR** | sbr.py:90 | | jax, numpyro | Hirsh et al. 2022 (likelihood on ẋ, not states) |
| sparsity_coef_tau0 | | 0.1 | | HalfCauchy global scale |
| slab_shape_nu, slab_shape_s | | 4, 2 | | InverseGamma(ν/2, ν s²/2) slab |
| noise_hyper_lambda | | 1 | | Exponential prior on a single shared σ |
| num_warmup, num_samples | | 1000, 5000 | | must be Python `int` (np.int64 rejected); 0 allowed |
| mcmc_kwargs, nuts_kwargs | | None | | `seed` is popped from the user dict |
| unbias | | False | | True → ValueError |
| **kwargs | | | | to BaseOptimizer |
| attrs: mcmc_ | | | | coef_ = posterior mean (dense, never exactly 0) |
| **MIOSR** | miosr.py:108 | | gurobipy (proprietary; pip ships size-limited licence) | Bertsimas & Gurnee 2023 |
| target_sparsity | | 5 | | **total** nonzeros over all targets. Must be Python int |
| group_sparsity | | None | | per-target k. Used only if target_sparsity=None |
| alpha | | 0.01 | | ridge |
| regression_timeout | | 10 s | | time limit. **Status not checked** (B-15) |
| constraint_lhs/rhs/order | | None/None/"target" | | equality only |
| attrs: model (gurobi model, dropped on pickle) | | | | |
| **SINDyPI** | sindy_pi.py:56 | | cvxpy | Kaheman et al. 2020 |
| reg_weight_lam / regularizer | | 0.1 / "l1" | | convex only |
| tol / max_iter | | 1e-5 / 10000 | | passed to the solver |
| model_subset | | None | | list[int]. Set to `range(p)` after fit (mutation) |
| verbose_cvxpy | | False | | prints "Model i" unconditionally |
| **WrappedOptimizer** | wrapped_optimizer.py | | | `optimizer` + BaseOptimizer args. unbias default **True** (silently refits e.g. Lasso). `COEF_THRESHOLD=1e-14` |
| **EnsembleOptimizer** | base.py:342 | | | |
| opt | | required | | inner optimizer (normalize/unbias are those of `opt`) |
| bagging / library_ensemble | | False/False | | at least one required |
| n_models | | 20 | | error message for <1 is wrong (says n_candidates_to_drop) |
| n_subset | | None → n (replace) or 0.6n | | **written back to self on first fit** (B-13) |
| n_candidates_to_drop | | 1 | | `== n_features` crashes (warning only for `>`) |
| replace | | True | | |
| ensemble_aggregator | | None → median(axis=0) | | callable on list of (m,p) |
| attrs: coef_list (**accumulates across fits**) | | | | global `np.random`, no random_state |
| **utils** prox/regularization | utils/base.py:175-280 | | | prox_l0 hard thr √(2w); prox_l1 soft; prox_l2 x/(1+2w). Shape-validated weights |
| capped_simplex_projection | utils/base.py:283 | | | bisection (scipy) for trimming weights |

Not in the optimizers package but optimizer-relevant: `SINDy(optimizer=None)` → `STLSQ()` default (`_core.py:323`).
On `main` only: `EvidenceGreedy(alpha=1.0, _sigma2, max_iter, normalize_columns=True, unbias=False, verbose)`.

---------------------------------------------------------------------------------------------------

## 3. Mathematical specification as implemented, vs. papers

Notation: Θ ∈ ℝ^{n×p} (after optional weighting and normalization), Y ∈ ℝ^{n×m}. ξ_i are the coefficients of target i.

**STLSQ** (stlsq.py:191). Initial ξ⁰ = lstsq(Θ,Y) (computed but only used for the stopping test).
S⁰ = all features (`ind_` starts all-True; **`initial_guess` has no effect on the result**: max diff 0.0, E2).
Sweep k: for each i with S_i≠∅, solve ξ_i = argmin ‖y_i − Θ_{S_i}c‖² + α‖c‖² (sklearn `ridge_regression`,
solver "auto" → `cholesky`: `scipy.linalg.solve(ΘᵀΘ+αI, Θᵀy, assume_a="pos")`, falling back to SVD on
LinAlgError; for p>n it uses the dual kernel form). Then S_i ← {j: |ξ_ij| ≥ τ}. Stop when the support of
ξ^k equals that of ξ^{k−1}, or when `sum(ind)==n_features_selected`. That second test uses the *initial*
count, so it fires only when nothing was ever removed. A final unbias step does lstsq on S.
- Brunton, Proctor & Kutz 2016 (PNAS) use plain least squares (α=0), threshold λ, a fixed ~10 iterations,
  and per-state loops. The ridge variant (STRidge) is from Rudy et al. 2017 (Sci. Adv.), which also
  normalizes columns and *searches* the tolerance. PySINDy uses a fixed τ, default α=0.05 **on unnormalized
  columns**, and refits without the ridge. The returned coefficients are pure LS on the final support,
  so α only affects which support is selected.
- Agreement with an independent numpy reimplementation (lstsq init, `solve(AᵀA+αI)`, `>=` threshold,
  support-change stop, lstsq unbias): **bitwise identical** (max |Δ| = 0.0) on Lorenz at 0/1/5/20 % noise.
  With unbias=False the difference is 1.8e-13 (E1).

**SR3** (sr3.py:311). Minimises F(w,u) = ½‖Y−Θw‖² + λR(u) + (1/2ν)‖w−u‖² by alternating:
w ← (ΘᵀΘ + I/ν)⁻¹(ΘᵀY + u/ν) (one Cholesky, cached), u ← prox_{νλR}(w).
prox_L0: hard threshold at √(2νλ). prox_L1: soft threshold νλ. prox_L2: w/(1+2νλ). These are correct for
R=‖·‖₀, ‖·‖₁, ‖·‖₂² (checked analytically). The returned `coef_` is u, and `coef_full_` is w.
Stopping: ‖u_k − u_{k−1}‖_F/ν < tol. u_0 is the lstsq guess.
- This matches Zheng et al. 2019 (IEEE Access 7:1404) with C=I. Their stopping rule is on the w/u iterate
  change, with tolerance scaled by ν. Here tol is absolute and divided by ν, so small ν makes convergence
  *harder*. With ν=1e-4 and λ = thr²/2ν, SR3 hit max_iter=20000 without converging but found the right
  support (E5).
- `_objective` (sr3.py:240-268) does not evaluate F. It returns ½‖r‖² + **½**·R(**w**) + ½‖w−u‖²/ν:
  R is evaluated on the *dense* w, and λ is halved. E5: L1 λ=5 reports 3199.86 vs the true F 3230.12,
  and the reported history is non-monotone for L1 λ=5 and L2. It is a diagnostic only, not used for stopping.
- The L0 variant is non-convex, so the alternation converges only to a stationary point (as in the paper).
- The implicit ridge I/ν is not scale-invariant. Scaling Θ by 1e-3 changed the support from 7 to 29 terms
  at the same λ, ν (E5). This is mathematically expected, but there is no guidance on it.
- Trimming (Champion et al. 2020): sample weights v ∈ capped simplex {0≤v≤1, Σv=(1−h)n}. The w-step uses
  weighted normal equations (re-factored every iteration). The v-step is a projected gradient with
  gradient ½‖r_j‖² and the *previous* w. It worked: with 100 gross outliers, trimming 2 % flagged 100 %
  of the outliers and restored the correct support (E5).

**ConstrainedSR3** (_constrained_sr3.py:298).
- Equality path: the same alternation, but the w-step solves the KKT system for min ½‖Y−Θw‖²+(1/2ν)‖w−u‖²
  s.t. C vec(w)=d using **explicit `np.linalg.inv(H)` and `inv(C H⁻¹ Cᵀ)` every iteration**
  (`:205-215`). H is constant, so this is wasted work and poorly conditioned (it squares κ(Θ) and then
  inverts). Champion et al. 2020 put the constraint on ξ (= w), so this is faithful. But then **the
  returned `coef_` (u) does not satisfy the constraints** (B-12, confirmed).
- Inequality path: **not SR3 at all**. It does one cvxpy solve of min ‖Θ̃ξ − vec Y‖² + λ·pen(ξ) s.t. constraints
  (`:349-355`), with no ½, and therefore a different λ scaling from the SR3 objective. There is no relaxation,
  no thresholding, `coef_full_` stays equal to the initial lstsq guess (confirmed), and `objective_history`
  has a single entry. L1 solved by an interior/ADMM solver gives no exact zeros: all 30 coefficients were
  nonzero on Lorenz (E6).

**StableLinearSR3** (stable_linear_sr3.py:248). Alternates (a) ξ ← cvxpy argmin ‖Θ̃ξ−y‖² + ‖ξ−A‖²/(2ν) + λ pen(ξ)
(or the SR3 w-step if λ=0 and there are no constraints) and (b) A ← "projection" of A_old = A − α_A(A−ξ)/ν onto
{Re eig ≤ γ}. α_A = ν is hard-wired, so A_old ≡ ξ. The projection eigendecomposes A_old but rebuilds with
the eigenvectors of ξ (`:231-241`). That only works because A_old ≡ ξ. Clipping eigenvalue real parts gives
*Hurwitz* stability, not negative definiteness as the docstring claims. Non-square case: it assumes the
first r=n_targets library rows are the linear terms. A constant column placed first silently breaks this,
although the constant happened to come out ~0 in E6. `trimming_*` is accepted but never applied.
`eigs_history` stores singular values.

**TrappingSR3** (trapping_sr3.py:657). Relax-and-split over (ξ, m, A) following Kaptanoglu et al. 2021
(Phys. Rev. Fluids 6, 094401; arXiv 2105.01843), eqs. 31-35 / Alg. 1:
ξ-step: λ=0 → closed-form Hessian solve (pinv, or `_equality_constrained_linlsq` via pinv); λ>0 → cvxpy with
cost ‖Θ̃ξ−y‖² + λ pen + ‖Pξ−A‖²/η [+ ½‖P_Qξ‖²/α + ½‖P_H ξ‖²/β for "local"]. m-step: one gradient step,
`trap_new = m − α_m ∇_m`. A-step: `_update_A` takes eigenvalues of (A − α_A ∇_A), clips them at γ, and
**rebuilds with the eigenvectors of PW, not of A_old** (`:467-482`). The paper's step is the projection
V diag(min(λ,γ)) Vᵀ with V the eigenvectors of the argument, so this deviates. It also uses `inv(V)`
instead of `Vᵀ` for a symmetric eigenbasis.
- Inconsistent scaling between the two ξ-paths: the λ=0 Hessian corresponds to ½‖r‖² + ½‖Pξ−A‖²/η +
  ½‖Q‖²/α + ..., while the cvxpy cost has a full ‖r‖² and ‖Pξ−A‖²/η but ½‖Q‖²/α. So α and β weigh
  twice as much relative to the data term in the cvxpy path, and λ is effectively halved
  (by inspection; HYPOTHESIS for impact).
- `_objective` "local" adds `nonlin_ens_loss` twice and never `cubic_ens_loss` (`:515`, B-16).
- Convergence requires both ‖Δm‖₁ < tol_m and ‖Δξ‖_F < tol. Defaults η=α=β=1e20 reduce it to a
  constrained (energy-preserving) regression. The λ>0 path gave dense ξ (30/30 nonzero, E10).

**SSR** (ssr.py:182). Ridge on the full support, then for k=1..max_iter remove one term per target per step:
"coefficient_value" removes the smallest |ξ_j| (of *nonzero* entries); "model_residual" removes the term
whose deletion gives the smallest residual (p ridge fits each). The removal is followed by a ridge refit.
Model selection: with kappa, argmin over steps of Σ_targets‖r‖² + κ·cond(Θ)·nnz; otherwise the
"inflection" index = argmax of the ratio of consecutive errors on the reversed path.
- Boninsegna, Nüske & Clementi 2018 (J. Chem. Phys. 148, 241723) eliminate per equation and pick the model
  per equation (cross-validation/inflection). PySINDy builds **one** path index for all targets, so every
  equation always has the same number of terms (B-4).

**FROLS** (frols.py:142). Forward orthogonal least squares (Billings 2013, NARMAX book): at step i, Gram-Schmidt
(MGS-like, through `_normed_cov`) the unselected columns against the selected q's. Pick
argmax ERR_m = g_m²⟨q_m,q_m⟩/⟨y,y⟩. Back-substitute the triangular A with **ridge** (α=0.05) to get ξ.
- `history_[i]` is built from the first *i* selected terms, so the term picked at step i is excluded and
  the full model is never in the history (B-3).
- Loss `cumsum(ERR_global, axis=1)` sums over targets, not steps, and uses the ERR itself rather than
  1−ΣERR (B-2). The paper's stopping criteria (ESR = 1−ΣERR < ρ, or information criteria) are not
  implemented correctly.

**SBR** (sbr.py). Regularized horseshoe (Piironen & Vehtari 2017): τ~HalfCauchy(τ₀), c²~InvGamma(ν/2, νs²/2),
λ_ij~HalfCauchy(1), λ̃ = cλ/√(c²+τ²λ²), β_ij~N(0, τ²λ̃²), σ~Exp(λ_σ) shared by all targets, ẋ ~ N(Θβᵀ, σ²).
NUTS. `coef_` = posterior mean, so the result is **never sparse**: 30/30 nonzero on Lorenz, max |true-zero
term| 6.9e-3 (E7). The docstring says the error model is on ẋ, not on states, unlike Hirsh et al. 2022
(arXiv 2107.02107). No credible-interval thresholding is offered. All hyperparameters are scale-dependent
(no normalization).

**MIOSR** (miosr.py). Gurobi MIQP: min Σ_i ‖y_i−Θξ_i‖² (constant dropped) + α‖ξ‖² s.t. SOS-1(ξ_j, z_j),
Σz ≥ mp − k [and per-target group budgets, and linear equalities]. Bertsimas & Gurnee 2023 (Nonlinear Dyn.,
arXiv 2206.00176) formulate it per dimension with k per equation. The PySINDy default joint k=5 over all
targets returned [1,2,2] terms on Lorenz (true [2,3,2]). With k=7, or group (2,3,2), the support was exact (E7).
After solving, entries outside the top-k |ξ| are zeroed (`:250`).

**SINDyPI** (sindy_pi.py). For each library term i: min_ξ ‖θ_i − Θξ‖² + λ pen(ξ) s.t. ξ_i = 0 (cvxpy),
following Kaheman, Kutz & Brunton 2020 (Proc. R. Soc. A 476:20200279). y is ignored by `_reduce`. The
paper's model selection over candidate implicit models is left to the user. The equality ξ_i=0 is met only
to solver tolerance: 100/100 entries were nonzero, including the "forced" diagonal (E10).

**EnsembleOptimizer** (base.py:388). Bagging: bootstrap (or 60 % without replacement) of rows. Library
ensembling: drop k random columns. Aggregation is the median by default (Fasel et al. 2022,
"Ensemble-SINDy", Proc. R. Soc. A). This is faithful except that the *inclusion-probability thresholding*
of Fasel et al. is not built in, and the median/mean of coefficients is taken directly.

**WrappedOptimizer**: delegates to `MultiOutputRegressor(est)`. With sklearn `Lasso` the objective is
(1/2n)‖r‖² + α‖w‖₁ (n-scaled, unlike every native optimizer here). Unbias is on by default.

---------------------------------------------------------------------------------------------------

## 4. Experiments (scripts in scratchpad `audit_opt/`; Lorenz σ=10, ρ=28, β=8/3, x0=(−8,8,27),
dt=0.002, n=5000, solve_ivp rtol=atol=1e-12, **exact** RHS derivative + Gaussian noise of
(level × std per state), degree-2 polynomial library p=10; truth has 7 nonzeros)

E1 STLSQ vs independent numpy (threshold 0.1, α 0.05):
```
noise=0.0 : max|ups-np|=0.0 support_equal=True ridge_calls=6 sweeps=2 nnz=7 supp=truth  err=5.8e-14
noise=0.01: max|ups-np|=0.0 support_equal=True ridge_calls=6 sweeps=2 nnz=7 supp=truth  err=5.4e-03
noise=0.05: max|ups-np|=0.0 support_equal=True ridge_calls=9 sweeps=3 nnz=8 supp!=truth err=1.2e-01
noise=0.2 : max|ups-np|=0.0 support_equal=True ridge_calls=9 sweeps=3 nnz=9 supp!=truth err=4.7e-01
unbias=False: max diff 1.8e-13
```
E2 normalize_columns: column norms span 70.7 (constant) to 53296 (z²). With normalize_columns=True,
threshold 0.1 is applied to the **normalized** coefficients (ξ_j·‖θ_j‖), so **all 30 terms survive** (vs 7
unnormalized). A tiny injected term 0.02·z² (below τ in original units) is kept, at 0.0199, when normalizing
and removed when not. So the threshold semantics change completely with this flag.

E3 condition number (noise-free, unbias on): deg 2..5 (p=10..56, κ(Θ)=7.7e3, 7.6e5, 1.2e8, 3.2e10): STLSQ recovers
the exact support with error 5.75e-14 for α ∈ {0, 0.05} at every degree. Normalize=True keeps every term
(10/20/35/56 per eq.). Ridge accuracy (noisy, target y): sklearn Cholesky vs augmented-QR lstsq relative coefficient difference
1.6e-12 (deg2), 2.5e-11 (deg3), 1.6e-9 (deg4), 4.2e-7 (deg5), **5.3e-4 (deg6, α=0.05) and 7.2 (deg6, α=1e-8)**.
sklearn emits `LinAlgWarning` from deg 4 on, **and STLSQ silences it** (stlsq.py:155).

E4 zero / duplicated / constant columns:
```
STLSQ zero col                 -> coef 0 (OK, Cholesky ridge with α>0; α=0 falls back to SVD) 
STLSQ zero col + normalize     -> LinAlgError "SVD did not converge" (+ RuntimeWarning divide)
SR3 zero col                   -> OK (I/ν regularises)
SSR zero col                   -> OK
FROLS zero col                 -> ValueError "orthogonalize linearly dependent columns"
dup column x (true coef -10)   -> STLSQ/SSR: [-4.9997, -4.9997]; SR3 [-4.9925, -4.9925]  (min-norm split)
FROLS dup col                  -> ValueError
two constant columns           -> STLSQ: both 0 in y-eqn (true const coef is 0) 
```
The duplicate split halves magnitudes. With τ > |ξ|/2, both copies are thresholded away, *deleting a true
term* (an inference from the split, not run).

E5 SR3 (n=5000, noise 1 %): L0 λ=thr²/2ν (thr .1) → 7 nnz, correct, 4 iterations. L1 λ=0.1 → correct. L1 λ=5 → 3 nnz.
L2 → 30 nnz. Reported vs true objective: 3022.75/3022.71, 3030.67/3026.17, 3025.4/3028, 3199.86/3230.12,
3086.18/3105.51. ν sweep for L0 (thr .1): ν=1 → 4 iters, ν=1e-2 → 11, ν=1e-4 → 20000 (ConvergenceWarning),
all with the correct support. Scaling Θ by 1e-3 → 29 nnz (vs 7). Trimming 0/2/5 % with 100 gross outliers
(500σ): support wrong (err 15.7) / correct (err 0.016) / correct (err 0.025, 860 iters).

E6 ConstrainedSR3 (noise 5 %): equality constraints ξ_x[x]+ξ_x[y]=0, ξ_x[x]=−10.5: |Cu−d| = 3e-14 without
normalization. **With normalize_columns=True: |Cu−d| = 10.48** (constraints are imposed in normalized units).
Constraint ξ_x[z²]=0.05 with L0 threshold 0.1: **u=0.0000, w=0.0500**. Inequality ξ_x[x] ≤ −10.5 with
the default max_iter=30: OSQP stops at its iteration limit (`user_limit`), and **Cu−d = +0.573 (violated)**
with only cvxpy's "Solution may be inaccurate" warning. With max_iter=1000 it is satisfied. For an infeasible
pair (x≤−1, x≥1): no exception, coef_ returned with residual (−8.8, +10.8).

E7 MIOSR (n=2000, noise 1 %): default → nnz/eq [1,2,2], max error 10. k=7 → [2,3,2], err 3.7e-3, 0.02 s.
group (2,3,2) → same. With timeout 0.001 s (deg 3, p=20): status 9 (TIME_LIMIT), gap=inf, **coef all zero,
no warning**. Deg ≥ 4 (p=35×3) → `GurobiError: Model too large for size-limited license`.
target_sparsity=None + constraints → `TypeError: unsupported operand type(s) for -: 'int' and 'NoneType'`.
SBR (n=1250, warmup 200, samples 500): 27.9 s CPU, 30/30 nonzero.

E8 greedy methods (noise 1 %): FROLS default → 8 terms per equation (wrong). kappa 1e-6 → [2,2,4]. kappa ≥1e-4 → empty
model. No kappa gives the true support. SSR (both criteria): default → [2,2,2]. kappa 1e-6 → [1,1,1].
kappa 1e-3/1e-1 → [3,3,3]. Never the true [2,3,2] (structurally impossible, B-4). SSR, p=35, default
max_iter: the smallest model explored has 15 terms.

E9 misc: sample_weight with half zeros equals the subset fit (OK). copy_X=False does not mutate the input (OK).
`history_[0]` is reported in original units (OK). A single NaN entry → ValueError.

---------------------------------------------------------------------------------------------------

## 5. Complexity and simplification opportunities

Size: 4195 lines in `optimizers/` (trapping_sr3 994, base 460, _constrained_sr3 405, sr3 382, stable_linear 338,
stlsq 318, miosr 279, ssr 271, frols 265, sbr 212, sindy_pi 169, wrapped 53).

1. **A single core**: STLSQ, SSR, FROLS and MIOSR all need only G=ΘᵀΘ and B=ΘᵀY (+‖y‖²) once you accept normal
   equations, which sklearn ridge already uses. A Gram-cached STLSQ gave identical results (≤1.2e-14) and was
   10-30× faster (§7). A new design can expose "support-restricted (ridge) LS solve on (G,B)" as the
   primitive, with QR/SVD fallbacks for ill-conditioned subsets.
2. The fit template mixes concerns: NaN dropping, sample weights, normalization, initial lstsq, unbias and
   rescaling. The initial lstsq is only needed for SR3-family warm starts and STLSQ's first stopping
   comparison, yet it is always computed (~20 % of STLSQ fit time, §7). Normalization should be a
   *transform of the problem* with explicit semantics for thresholds, initial guesses and constraints
   (currently inconsistent: B-6, B-12b).
3. SR3 family: one relax-and-split engine with a pluggable prox (already present via `get_prox`),
   constraints by a cached KKT factorization (no `inv`), and an optional generic convex path. Today three
   classes re-implement the loop (`sr3.py:311`, `_constrained_sr3.py:298`, `stable_linear_sr3.py:248`),
   and the trimming branch is copy-pasted.
4. The cvxpy "inequality" path should be either a real SR3 with a constrained w-step (QP per iteration) or
   clearly labelled "constrained lasso". Passing OSQP-only kwargs (`max_iter`, `eps_abs`) to whichever
   solver cvxpy picks is fragile (B-17).
5. TrappingSR3: 994 lines with 5-D projection tensors (`PQ_` is m⁴p), data-dependent parameters in `__init__`
   (`_n_tgts`, `_include_bias`), hard-coded quadratic-library assumptions and global RNG seeding. It needs
   a redesign around library metadata, not a port.
6. Drop or isolate: SINDyPI (deprecated upstream), WrappedOptimizer (a thin MultiOutputRegressor shim),
   StableLinearSR3 (narrow, buggy pairing logic, linear-only). MIOSR and SBR belong behind optional
   plug-ins: proprietary Gurobi, and a heavy jax stack (~28 s for a toy problem).
7. sklearn inheritance (`LinearRegression` as base) gives `predict`/`score` but costs: forced validation,
   clone/set_params problems (B-7/8/9), and `intercept_` semantics. A minimal protocol
   (`fit(Θ, Y) -> Ξ`, frozen config dataclass) is simpler.
8. Dead or vestigial code: STLSQ LinAlgWarning "double alpha" branch (never triggers); `cvxpy_flag` checks;
   `_BaseOptimizer.complexity` intercept handling; `iters` with three meanings; verbose printing scattered
   through solver loops.

---------------------------------------------------------------------------------------------------

## 6. Potential bugs / numerical issues

Each item is labelled CONFIRMED (reproduced, output shown) or HYPOTHESIS. Reproducers assume `Th, Y` = the
Lorenz library/targets above (`common.lorenz_data`) unless self-contained.

**B-1 CONFIRMED: SR3 (and subclasses using `SR3._objective`) crash for max_iter < 10.** `sr3.py:243`
`q % (self.max_iter // 10.0)` → `q % 0.0` on the second iteration, and `_objective` runs every iteration
even when verbose=False.
```
SR3(max_iter=5).fit(Th, Y)   -> ZeroDivisionError: float modulo
SR3(max_iter=9).fit(Th, Y)   -> ZeroDivisionError: float modulo ; max_iter=10 OK
```

**B-2 CONFIRMED: FROLS model-selection loss is wrong.** `frols.py:255` `np.cumsum(ERR_global, axis=1)` sums
over *targets* (ERR_global is (steps, targets)), and the loss is cumulative *error reduction* rather than
residual (1−ΣERR). With kappa=None, argmin picks the step with the smallest ERR. Target k's loss also
includes the ERR of targets <k.
```
X=randn(200,3); Y=[X@[1,0,0], X@[1,2,3]]; FROLS().fit(X,Y)
ERR_global=[[1,.6642],[0,.2624],[0,.0734]]  loss_=[[1,1.6642],[0,.2624],[0,.0734]]
```

**B-3 CONFIRMED: FROLS can never return a model containing all of the terms it selected, and silently
drops the last selected term.** `history_[i]` uses `A[:i,:i]`, `g[:i]` (`frols.py:227-236`). Exact data
y = 1·x0 + 2·x1 + 3·x2:
```
FROLS(max_iter=10).fit(X, y).coef_ -> [[0., 1.9568, 2.8997]]  (history nnz [0,1,2]); same with kappa=1e-12
```
This is a wrong answer on noise-free, well-posed data (true [1,2,3]).

**B-4 CONFIRMED: SSR forces equal sparsity across targets.** One term is removed from every target per step,
and a single `ind_best` is chosen from target-summed errors (`ssr.py:229-258`). Lorenz (true [2,3,2]) can
only yield [k,k,k]: observed [2,2,2], [1,1,1], [3,3,3] (E8). It also iterates at most `max_iter=20` steps, so
for p>21 the sparse end of the path is never explored (p=35: min explored 15 terms).

**B-5 CONFIRMED: STLSQ `sparse_ind` breaks with the default unbias=True whenever a term is removed, and with
any ndarray value.**
```
STLSQ(threshold=0.1, sparse_ind=[1,2,3]).fit(Th, Y)
  -> IndexError: index 9 is out of bounds for axis 0 with size 9   (stlsq.py:307)
STLSQ(threshold=0.1, sparse_ind=np.array([1,2,3])).fit(Th, Y)
  -> ValueError: The truth value of an array ... is ambiguous     (stlsq.py:292 `if not self.sparse_ind`)
```
Upstream test `test_sparse_subset_unbias` only covers the case where nothing is removed.

**B-6 CONFIRMED: `initial_guess` is interpreted in normalized units when normalize_columns=True.**
SR3(initial_guess=true Ξ, normalize_columns=True, max_iter=1): `history_[0]` row 0 = [0, −0.018, 0.0157]
(= Ξ/‖θ_j‖), not [0, −10, 10]. Also, for STLSQ, initial_guess has **no effect on the result** (max diff 0.0).
It only feeds the first support-change test.

**B-7 CONFIRMED: `BaseOptimizer.set_params` returns None and skips validation** (base.py:168-170: missing
`return self`, and `self.__post_init_guard` is not called). `STLSQ().set_params(threshold=0.2)` → `None`.
`set_params(max_iter=-1)` is accepted. This breaks sklearn chaining (`clone(...).set_params(...).fit`).

**B-8 CONFIRMED: SR3 family with array `reg_weight_lam` cannot be cloned** (`sr3.py:193` transposes in `__init__`):
`clone(SR3(reg_weight_lam=lam(3,10), regularizer='weighted_l0'))` → `RuntimeError: Cannot clone object ...`.
This affects GridSearchCV and anything that clones.

**B-9 CONFIRMED: `clone(TrappingSR3(...))` silently drops `**kwargs`.**
`clone(TrappingSR3(_n_tgts=3,_include_bias=True,reg_weight_lam=0.3,max_iter=7))` → reg_weight_lam 0.005,
max_iter 30. SBR has the same issue (`max_iter=3` → 20 after clone).

**B-10 CONFIRMED (by inspection): STLSQ's ill-conditioning fallback is dead and would crash if reached.**
`stlsq.py:154-160` sets `filterwarnings("ignore", LinAlgWarning)` and then `except LinAlgWarning`. An ignored
warning is never raised, so the branch is unreachable. If it ran, `coef` would be unbound (UnboundLocalError),
and it mutates `self.alpha`. Net effect: ill-conditioning warnings from sklearn (seen from deg 4, κ ≥ 1e8, E3)
are **suppressed**.

**B-11 CONFIRMED: STLSQ ConvergenceWarning message is not an f-string** (`stlsq.py:270`):
`"STLSQ did not converge after {self.max_iter} iterations."` is printed literally.

**B-12 CONFIRMED: ConstrainedSR3 constraint satisfaction.**
(a) Constraints are imposed on w (`coef_full_`), but `coef_` = prox(w) is returned and used for prediction:
constraint ξ_x[z²]=0.05 → `coef_` 0.0000, `coef_full_` 0.0500.
(b) With normalize_columns=True the constraints are enforced in normalized units, and after rescaling
|Cξ−d| = 10.48.
(c) Inequality path with the default max_iter=30 (passed to OSQP as its iteration cap): ξ_x[x] ≤ −10.5 is
violated (Cξ−d = +0.573). Infeasible constraints return a violating solution (residual up to 10.8)
without an exception.
(d) cvxpy is required to import the class even for equality constraints (by inspection, §1.1).

**B-13 CONFIRMED: EnsembleOptimizer state leaks across fits.** `coef_list` is initialised only in `__init__`,
so refitting appends (10 → 20 models, and the median then mixes the two datasets). `n_subset` is written back
on the first fit (5000), so refitting on 2000 samples bootstraps 5000 draws. `n_candidates_to_drop ==
n_features` crashes (`ValueError: Found array with 0 sample(s)`). The guard only checks `>`. The error message
for `n_models<1` names the wrong parameter. It uses the global `np.random` (no `random_state`).

**B-14 CONFIRMED: TrappingSR3 `__init__` side effects and kwargs bug.** It calls `np.random.seed(1)`
(`trapping_sr3.py:344`), which resets the user's global RNG stream (verified). m0 = (rand−1)·2 ∈ [−2,0], while
the doc says [−1,1]. `hasattr(kwargs, "constraint_separation_index")` (`:241`) is always False for a dict, so
passing that kwarg raises `TypeError: ... got multiple values for keyword argument 'constraint_separation_index'`.

**B-15 CONFIRMED: MIOSR ignores solver status.** Timeout → TIME_LIMIT with gap=inf, and **all-zero coefficients
returned silently**. target_sparsity=None with constraints → TypeError (`miosr.py:250` `int(None)`, and
`n − None` in the model). Warm start sets only the first `n_features` entries (`miosr.py:198`: loops
`range(n_features)` over an `m·p` vector), which is CONFIRMED by inspection. The Gurobi pip licence
caps the model size (p=35, m=3 fails).

**B-16 CONFIRMED (inspection): TrappingSR3 local objective adds `nonlin_ens_loss` twice** and omits
`cubic_ens_loss` (`trapping_sr3.py:515`). This affects only `objective_history` and verbose output.

**B-17 CONFIRMED: all cvxpy-based optimizers crash when gurobipy is installed** (as with `pysindy[miosr]` plus
cvxpy). cvxpy then auto-selects GUROBI, and the OSQP-specific kwargs `max_iter`/`eps_abs`/`eps_rel` raise
`GurobiError: Unknown parameter 'max_iter'`. This is not a `cp.error.SolverError`, so it is not caught:
```
ConstrainedSR3(..., inequality_constraints=True).fit -> GurobiError Unknown parameter 'max_iter'
TrappingSR3(..., reg_weight_lam=0.1).fit              -> same
SINDyPI(reg_weight_lam=0.1).fit                       -> same
```
More generally, results depend on which solvers happen to be installed (OSQP vs Clarabel vs Gurobi).

**B-18 CONFIRMED: normalize_columns + zero column → NaNs → LinAlgError** (no zero-norm guard,
`base.py:457-460`). FROLS raises ValueError on zero or duplicated columns even without normalization. These are
common in SINDy libraries (e.g. constant duplicates, or features identically zero on a trajectory).

**B-19 CONFIRMED: threshold/penalty semantics depend on normalize_columns** (E2: 7 → 30 terms at the same τ).
This is documented only as "normalize the columns". The same applies to SR3's λ and ν, MIOSR's α and
constraints, and SBR's hyperparameters. Not a bug per se, but a major usability and reproducibility hazard.

**B-20 CONFIRMED: STLSQ.complexity off by one at threshold=0**: `count_nonzero([abs(0.0) >= 0])` adds 1
(observed 31 with 30 nonzeros).

**B-21 CONFIRMED: cvxpy-based L1 solutions are never exactly sparse.** ConstrainedSR3-ineq gave 30/30 nonzero,
TrappingSR3 λ>0 30/30 (min |ξ| 7e-5), SINDyPI 100/100 including the constrained-zero diagonal. No post-solve
thresholding is done, so the "sparse" models are dense at the 1e-4 level and `complexity` is meaningless for them.

**B-22 CONFIRMED (inspection): SINDyPI side effects.** It prints "Model i" to stdout for every model (20 lines
in E10), sets `self.model_subset = range(p)` after fit, and if `xi.value is None` it assigns None into a float
array (would raise). It is deprecated on main.

**B-23 CONFIRMED (inspection): StableLinearSR3 inconsistencies.** It reconstructs A with the eigenvectors of ξ
and the eigenvalues of A_old (`stable_linear_sr3.py:231-241`), which is correct only because α_A ≡ ν makes
them equal. It claims negative definiteness but enforces Hurwitz. Trimming is accepted but ignored. It
prints "Solver failed" instead of warning. `eigs_history` holds singular values.

**B-24 HYPOTHESIS: TrappingSR3 `_update_A` uses the eigenvectors of PW with the clipped eigenvalues of A_old**
(`trapping_sr3.py:476-482`). This is not the projection onto the NSD cone described in Kaptanoglu et al.
(2021, Alg. 1). The pairing by sorted index is arbitrary when the eigenbases differ, so A may not be
symmetric NSD, and convergence/stability guarantees may not hold. Needs a numerical study (E6 reported max
eig(PW)=14.1 after 50 iterations with η=1, i.e. not stabilised).

**B-25 HYPOTHESIS: TrappingSR3 inconsistent penalty scaling between the λ=0 (Hessian) and λ>0 (cvxpy) paths**
(factor 2 on α, β and λ relative to the data term, §3). Changing λ from 0 to 1e-12 may change the
stability-term balance discontinuously.

**B-26 HYPOTHESIS: Normal-equation conditioning.** STLSQ (via sklearn Cholesky), SR3 (`cho_factor(ΘᵀΘ+I/ν)`),
ConstrainedSR3 (`inv`) and the MIOSR objective all square κ(Θ). E3 showed relative coefficient error growing
to 5e-4 (α=0.05) and O(1) (α=1e-8) for the deg-6 unnormalized library (κ not measured for deg 6; deg 5 had κ(Θ)=3.2e10). The final unbias step uses SVD-based
lstsq, which partly masks this for STLSQ. Support selection could still be affected for high-degree
unnormalized libraries. Not yet shown to change a selected support.

**B-27 HYPOTHESIS: SR3 stopping tolerance is absolute and unscaled** (‖Δu‖_F/ν < 1e-5). For coefficients of
size 1e3 it is effectively machine precision, and for 1e-6 it is meaningless. Small ν makes it stricter
(E5: ν=1e-4 hit 20000 iterations). Still to verify across scales.

**B-28 CONFIRMED (minor): sklearn-incompatible input handling.** `fit` reads `y.ndim` before `np.asarray`, so a
list y gives `AttributeError: 'list' object has no attribute 'ndim'`. `intercept_` is a float, not an
`(n_targets,)` array. SBR rejects `np.int64` sample counts. MIOSR rejects non-`int` target_sparsity.

**B-29 CONFIRMED (minor, inspection): doc/default mismatches.** TrappingSR3 alpha_m doc 0.1·η vs code 1e-2·η.
SR3 verbose header says "|y-Xw|^2" while the value is unscaled. The ConstrainedSR3 docstring describes
`Cw ≤ d` but defaults to equality. The STLSQ docstring example output is incorrect (shows `1 x1` artifacts).

---------------------------------------------------------------------------------------------------

## 7. Performance bottlenecks (measured; best of 3; random Gaussian Θ, 5-sparse truth, m targets)

STLSQ (τ 0.5, α 0.05), upstream vs direct numpy loop vs **Gram-precomputed** loop (G, B formed once, subsets
solved by `solve(G[S,S]+αI)`, unbias on G):
```
n=  1000 p= 10 m= 3: upstream   6.4 ms | numpy direct   0.7 ms | gram   0.4 ms | max diff 6.7e-15
n= 10000 p= 20 m= 3: upstream  18.4 ms | numpy direct   8.8 ms | gram   1.0 ms | 1.2e-14
n= 10000 p= 84 m= 3: upstream  75.6 ms | numpy direct  43.6 ms | gram   5.2 ms | 5.8e-15
n=100000 p= 56 m= 3: upstream 671.6 ms | numpy direct 583.1 ms | gram  35.4 ms | 1.1e-14
n= 10000 p=120 m=10: upstream 307.0 ms | numpy direct 223.1 ms | gram  41.4 ms | 1.1e-14
n=200000 p= 20 m= 3: upstream 606.7 ms | numpy direct 339.9 ms | gram  19.8 ms | 3.1e-15
```
Upstream overhead at n=1e5, p=56 (total 674 ms): validation + AxesArray + drop_nan 47 ms, initial lstsq (SVD)
139 ms, copy 11 ms. The rest is per-target, per-sweep `ridge_regression` forming ΘᵀΘ from the n×p data each
call (O(n p²) per call) plus the final unbias lstsq. **The dominant cost is repeated O(n p²) Gram formation.
Caching ΘᵀΘ, ΘᵀY gives 10-30× speedups with identical output** (on well-conditioned data; for
ill-conditioned libraries a QR of Θ once, O(np²), with subset updates, would keep accuracy).

SR3 L0 (λ 0.1): n=1e4, p=20 → 9.6 ms. n=1e5, p=56 → 317 ms (2 iterations; dominated by the initial lstsq and
ΘᵀΘ). 100 forced iterations at n=1e4: p=56 → 46 ms, p=120 m=6 → 143 ms. ConstrainedSR3 equality at the same
sizes: 44 / 147 ms. The per-iteration `inv` is negligible at these sizes but O((mp)³) per iteration in general.

Greedy (n=2000, m=3), seconds:
```
p=10: FROLS 0.059 | SSR coef 0.037 | SSR model_residual 0.137
p=20: FROLS 0.120 | SSR coef 0.049 | SSR model_residual 0.501
p=40: FROLS 0.587 | SSR coef 0.116 | SSR model_residual 2.160
p=80: FROLS 3.749 | SSR coef 0.359 | (model_residual not run)
```
FROLS is ~O(p³ n) per target in pure-Python loops (re-orthogonalising every candidate at every step, with
`m not in L[:i]` list scans). SSR model_residual is O(p²) ridge fits per step → O(p³) ridge fits overall.

EnsembleOptimizer: 100 bagged STLSQ models at n=1e4, p=20: 1.86 s = 100 × single fit (18.6 ms). Each model
repeats validation, the initial lstsq and Gram formation. There is no batching or vectorisation across models.
Bootstrap Grams could be formed as weighted Grams ΘᵀWΘ with multiplicity weights, which is batched-GEMM friendly.

cvxpy paths (OSQP forced, Lorenz p=10, m=3): TrappingSR3 λ=0.1, 20 outer iterations: n=1000 0.47 s, n=5000 1.74 s
(re-building and canonicalising the cvxpy problem every iteration). SINDyPI p=10: 0.15 s / 0.39 s.
ConstrainedSR3 inequality: 0.24-0.36 s. The dense block-diagonal `x_expanded` is (n·m)×(m·p): 3·n·m²·p doubles.
SBR: 27.9 s for n=1250, p=10, m=3, 700 NUTS draws (CPU jax).
MIOSR: 0.02-0.1 s for p=10-20, but limited by the licence beyond p·m ≈ 100.

---------------------------------------------------------------------------------------------------

## Summary of key implications for the new package
1. STLSQ is numerically faithful. An independent reimplementation matches it bit-for-bit, so it is a sound
   differential-testing target. Its semantics (fixed τ, ridge for selection only, LS refit, `>=` threshold)
   should be documented explicitly, and Gram caching gives an order-of-magnitude speedup.
2. FROLS (B-2, B-3) and SSR (B-4) are incorrect relative to their papers. Do not use them as differential
   ground truth. Reimplement from Billings 2013 and Boninsegna 2018.
3. Normalization semantics (B-6, B-12b, B-18, B-19) must be designed deliberately. Thresholds, guesses and
   constraints need to state their units.
4. Constrained/trapping/PI paths depend on the cvxpy solver environment (B-17, B-21, B-12c). Results are dense
   and constraints may be violated. They need explicit solver choice, status checks and post-solve support
   extraction.
5. MIOSR (proprietary Gurobi) and SBR (jax/numpyro) should be optional plug-ins at most.
