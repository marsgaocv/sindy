# Upstream PySINDy audit: feature libraries and numerical differentiation

- Scope: `pysindy/feature_library/*` and `pysindy/differentiation/*` in the pinned release.
- Reference: PySINDy **v2.1.0**, commit `1edf31260fc000692776b1f4259877e8b85e56e5`
  (snapshot `/home/mars/sindy_upstream/pysindy-v2.1.0`). Master (`c4421fc`, 111 commits later) is used only
  to say whether a finding still holds. Master moves weak-form SINDy out of the feature library into
  a sibling estimator, `pysindy/_weak.py` (1295 lines).
- Environment: `~/anaconda3/envs/sindy-ref` with pysindy 2.1.0, numpy 2.4.6, scipy 1.17.1,
  scikit-learn 1.9.1 and derivative 0.6.3.
- Probe scripts are in `/tmp/claude-1038/s/872701439633/scratchpad/audit_lib/` (`probe_bugs.py`,
  `probe_libs.py`, `probe_custom.py`, `probe_refit.py`, `probe_fd.py`, `probe_fd3.py`, `probe_coef.py`,
  `probe_other.py`, `probe_weak.py`, `probe_weak_trap.py`, `probe_hang2.py`, `probe_pde_diff.py`,
  `probe_perf.py`). That directory is temporary. Every number below can be regenerated from the
  snippets in this file.
- Scope warning: the upstream code is a reference, not ground truth. "As implemented" means only
  that the code does this.

Path abbreviations: `fl/` = `pysindy/feature_library/`, `df/` = `pysindy/differentiation/`.

---

## 1. Architecture summary

### 1.1 Data layout and AxesArray
- Data layout: `(*spatial, time, coord)`. `utils/_axis_conventions.py` sets `AX_TIME=-2` and
  `AX_COORD=-1`.
- `utils/_axes.py:820 comprehend_axes`:
  - labels the last axis `ax_coord` and the second-to-last `ax_time`;
  - labels every earlier axis `ax_spatial`.
- `AxesArray` (`utils/_axes.py:208`) is an `ndarray` subclass that carries named axes.
  - It supports string indexing: `arr[..., "coord", :]` inserts a new named axis, used for
    broadcasting outer products.
  - It overrides `concatenate`, `reshape`, `einsum`, `tensordot`, `linalg.solve` and `ix_`
    (`_axes.py:423-680`).
  - The libraries depend heavily on this. Several TODOs admit that the axis semantics are unclear,
    e.g. `fl/weak_pde_library.py:323` and `:446` ("Too unsure of which axis labels to use").
- Spatial grids are always **rectilinear (tensor-product)**.
  - The coordinate vector along axis `i` is taken as `grid[0,…,:,…,0, i]`
    (`fl/pde_library.py:339-347`, `fl/weak_pde_library.py:298-301`).
  - Curvilinear grids are silently treated as if they were rectilinear.

### 1.2 Base contract (`fl/base.py`)
- `BaseFeatureLibrary(TransformerMixin, BaseEstimator)` (`base.py:23`) declares three abstract
  methods: `fit`, `transform` and `get_feature_names` (`:78-128`).
  - It is not an `abc.ABC`, so the abstractmethods are not enforced.
  - Attributes: `n_features_in_` and `n_output_features_`; `size` is a property (`:142`).
- Hooks the `SINDy` core uses (`_core.py`):
  - `correct_shape` (`base.py:54`): 1-D data becomes `(time, 1)`. It warns about >2-D data only
    when the library type is exactly `BaseFeatureLibrary`, which never happens.
  - `calc_trajectory(diff_method, x, t)` (`base.py:69`): returns `(diff_method.smoothed_x_, x_dot)`.
    - So the library decides what the regression target is.
    - The weak library overrides it to return weak integrals (`weak_pde_library.py:990`).
    - Called from `_core.py:533`.
  - `get_spatial_grid` / `reshape_samples_to_spatial_grid` (`base.py:37-52`) reshape predictions
    back onto the PDE grid (`_core.py:125`).
- Operators:
  - `__add__` gives `ConcatLibrary`.
  - `__mul__` / `__rmul__` give `TensoredLibrary` (`base.py:130-140`).
  - `__mul__` flattens left-nested tensors; `__rmul__` does not.
- `x_sequence_or_item` (`base.py:148`) is the decorator every concrete `fit`/`transform` uses.
  - It wraps a single array (ndarray, scipy.sparse or a JAX-like array) into a one-element list and
    calls `comprehend_axes`.
  - It unwraps the result again.
  - Every library therefore works on `list[AxesArray]` (one entry per trajectory).
- Fit semantics: `fit` only counts output features and stores structure.
  - Several libraries refit sub-libraries inside `transform`: `PDELibrary.transform` calls
    `function_library.fit_transform` (`pde_library.py:354`), and so does the weak library (`:787`).
  - Composite libraries replace `self.libraries` with the fitted objects. These are the same
    objects, mutated in place.
- How the core uses libraries (`_core.py:386-410`):
  - `x_dot` is computed only when the user does not supply it (`_process_trajectories`, `:502-539`).
  - Then `feature_library.fit_transform(x)` runs, followed by `SampleConcatter`, which flattens the
    spatial and time axes into samples.
  - The default differentiator is `FiniteDifference(axis=-2)` (`_core.py:330`).
- Library ensembling is not part of the feature-library layer in v2.1.0. It lives in
  `EnsembleOptimizer` (`optimizers/base.py:295-430`, `library_ensemble`, `n_candidates_to_drop`):
  it drops random columns of the computed library before regression.

### 1.3 Composition
- `ConcatLibrary` (`base.py:188`): column-wise concatenation of the full inputs.
- `TensoredLibrary` (`base.py:306`): pairwise row-wise outer products. `inputs_per_library`
  restricts the inputs each factor sees; `_unique` removes duplicate indices.
- `GeneralizedLibrary` (`fl/generalized_library.py:16`) adds three options on top of
  concatenation:
  - per-library input subsets;
  - extra tensor products selected by a 0/1 `tensor_array`;
  - `exclude_libraries`.
- `ParameterizedLibrary` (`fl/parameterized_library.py:8`) is a `GeneralizedLibrary` that:
  - tensors a parameter library (the last `num_parameters` inputs) with a feature library (the
    first `num_features` inputs);
  - excludes both factors on their own;
  - rescales weak targets by `Σ fullweights0[k]` (`:70-79`). This is valid only because a parameter
    is constant over the domain.
- `calc_trajectory` and `get_spatial_grid` of composites delegate to `libraries[0]` or to the first
  non-`None` result (`base.py:302,500`; `generalized_library.py:280-287`).

### 1.4 Differentiation (`df/base.py`)
- `BaseDifferentiation(BaseEstimator)` requires `_differentiate(x, t)`. `__call__` forwards to it.
- Contract: `t` is a scalar `dt` or an array of sample times. Every method must set `smoothed_x_`,
  which the core reads back as the "x" used for regression (`base.py:69-72`).
- Methods are stateful: they write `smoothed_x_`, `stencil_inds` and `stencil`, and they mutate
  `axis` when it is negative.
- `PDELibrary` and `WeakPDELibrary` do not use instances.
  - They take a class, `differentiation_method=FiniteDifference`, plus `diff_kwargs`.
  - They instantiate it as `cls(d=…, axis=…, **diff_kwargs)` for every derivative
    (`pde_library.py:343`, `weak_pde_library.py:866-882`).

---

## 2. Capability inventory

Defaults are those of the v2.1.0 signatures.

| Capability | Class / arg | file:line | Default | Notes / limitations |
|---|---|---|---|---|
| Polynomial features | `PolynomialLibrary(degree)` | fl/polynomial_library.py:62 | 2 | Subclass of sklearn `PolynomialFeatures`. Uses the private `PolynomialFeatures._combinations` (`:105`), which depends on sklearn internals. |
| Pure powers only | `include_interaction` | :65,96-104 | True | When False, the order is bias, then for each degree e, x0^e … xn^e. |
| Square-free monomials | `interaction_only` | :66 | False | Error if combined with `include_interaction=False` (`:181`). |
| Constant term | `include_bias` | :67 | True | — |
| Memory order | `order` (C/F) | :68,251 | "C" | Dense only. |
| Exponent matrix | `powers_` property | :113 | — | Recomputed on every call. |
| Sparse input | csr/csc via `sparse.isspmatrix` | :218-245 | — | Output is csc. Not the deprecated sklearn fast-CSR path (removed by commit 14f4af9). |
| Feature count helper | `n_poly_features()` | :261 | — | Module-level, not exported. Typo in kwarg name: `include_interation`. |
| Identity | `IdentityLibrary()` | :290 | — | A function, not a class: `PolynomialLibrary(degree=1, include_bias=False)`. `isinstance` checks against it are impossible. |
| Fourier | `FourierLibrary(n_frequencies, include_sin, include_cos)` | fl/fourier_library.py:262 | 1, True, True | Features sin(kx), cos(kx) for k=1..n. No frequency scaling or offset arguments. Ordering is frequency, then feature, then sin/cos. |
| Custom functions | `CustomLibrary(library_functions, function_names, interaction_only, include_bias)` | fl/custom_library.py:83 | –, None, **True**, False | Arity comes from `f.__code__.co_argcount` (`:131,155,203`), so numpy ufuncs fail and default args count as arguments. The docstring promises per-variable 2-D function lists; these are not implemented. Default names are `f{i}(x0,…)`. |
| Concatenation | `ConcatLibrary(libraries)`, `lib1 + lib2` | fl/base.py:221 | — | — |
| Tensor product | `TensoredLibrary(libraries, inputs_per_library)`, `lib1 * lib2` | fl/base.py:348 | None (all inputs) | Names are `"a b"` (space). Ordering: the index of the first factor is outer. |
| Generalized | `GeneralizedLibrary(libraries, tensor_array, inputs_per_library, exclude_libraries)` | fl/generalized_library.py:72 | None, None, [] | `tensor_array` is a list of 0/1 rows of length n_libs, each with at least two ones. Tensored libraries are appended after the base libraries. Passing a numpy array for `inputs_per_library` triggers a warning and a conversion. |
| Weak/strong mixing guard | `has_weak`/`has_nonweak` | :82,290-307 | — | Dead code (see C3). |
| SINDy-CP | `ParameterizedLibrary(parameter_library, feature_library, num_parameters, num_features)` | fl/parameterized_library.py:49 | Poly(deg 1), Poly(deg 2), 3, 3 | The default library instances are shared mutable defaults. Weak-form target correction is at `:70`. |
| PDE strong form | `PDELibrary(function_library, derivative_order, spatial_grid, temporal_grid, include_bias, include_interaction, implicit_terms, multiindices, differentiation_method, diff_kwargs, is_uniform, periodic)` | fl/pde_library.py:80 | Poly(deg 3, no bias), 0, None, None, False, True, False, None, FiniteDifference, {}, None, None | Columns: [1] + f(u) + ∂^α u + f(u)·∂^α u. Multiindices are every α with 1 ≤ \|α\| ≤ `derivative_order`. Derivatives are taken on the full grid with `differentiation_method(d, axis, **diff_kwargs)`. `is_uniform` and `periodic` are deprecated (warning only) and not stored, which breaks `get_params`/clone (C9). |
| PDE implicit (SINDy-PI) | `implicit_terms=True` + `temporal_grid` | :124-159,174-175 | False | Adds time as a differentiation axis. Naming bug C4. |
| Custom derivative set | `multiindices` | :182-188 | None | List of integer arrays, one entry per axis. |
| Weak form | `WeakPDELibrary(function_library, derivative_order, spatiotemporal_grid, include_bias, include_interaction, K, H_xt, p, num_pts_per_domain, implicit_terms, multiindices, differentiation_method, diff_kwargs, is_uniform, periodic)` | fl/weak_pde_library.py:131 | Poly(3,no bias), 0, **required**, False, True, 100, L/20, 4, None(deprecated), False, None, FD, {}, None, None | Weights are built in `__init__` from the global `np.random` RNG; there is no seed parameter. The last grid axis must be time. Output is (K, n_features). |
| Weak target | `convert_u_dot_integral`, `calc_trajectory` | :623,990 | — | Computes −∫u ∂tφ. Ignores `t` and the differentiation method. |
| Weak constant term | `include_bias` | :960-965 | False | Σw0 = ∫φ, not 1. |
| SINDy-PI ODE library (deprecated) | `SINDyPILibrary(library_functions, t, x_dot_library_functions, function_names, interaction_only, differentiation_method, include_bias)` | fl/sindy_pi_library.py:132 | None, None, None, None, True, FD(drop_endpoints=False), False | Warns "deprecated". Columns: f(x), g(ẋ), f(x)·g(ẋ). Applies `nan_to_num` to ẋ. Only 2-D (time, coord) data (`:352`). Bugs C7 and C8. |
| Finite differences | `FiniteDifference(order, d, axis, is_uniform, drop_endpoints, periodic)` | df/finite_difference.py:66 | 2, 1, 0 (core uses −2), False, False, False | Arbitrary order and derivative via a Vandermonde solve. Non-uniform grids are supported. One-sided boundary stencils or periodic wrap. Any axis. |
| Smoothed FD | `SmoothedFiniteDifference(smoother, smoother_kws, save_smooth, **fd_kwargs)` | df/smoothed_finite_difference.py:48 | savgol_filter, {} → {window_length 11, polyorder 3, axis 0}, True | Smooths along axis 0 no matter what the FD `axis` is (C11). Shared mutable default dict. |
| Spectral | `SpectralDerivative(d, axis)` | df/spectral_derivative.py:40 | 1, 0 | Uses FFT, assumes a uniform periodic grid and uses only t[1]−t[0]. No checks. |
| `derivative` package wrapper | `SINDyDerivative(axis, save_smooth, **kwargs)` | df/sindy_derivative.py:106 | 0, True | `kind` is required (KeyError otherwise). Offers finite_difference, savitzky_golay, spline, trend_filtered, spectral, kalman (derivative 0.6.3). No `d` support. |
| Endpoint NaN | `drop_endpoints=True` | finite_difference.py:281 | False | NaNs are dropped later in the optimizer and scoring paths (`_core.py:499`). |
| Library ensembling | `EnsembleOptimizer(library_ensemble, n_candidates_to_drop)` | optimizers/base.py:346-430 | False, 1 | Not part of the library layer; listed here for completeness. |

Not present in v2.1.0 (out of scope for parity): per-library `library_ensemble` args (removed),
`GeneralizedLibrary` / Fourier frequency scaling, and Chebyshev, Legendre or other orthogonal
bases.

---

## 3. Mathematical specification as implemented

### 3.1 PolynomialLibrary (`polynomial_library.py:78-111,198-258`)
- Terms are all multisets c of input indices with `min_degree ≤ |c| ≤ degree`, in sklearn order:
  graded by degree, lexicographic within a degree, i.e. `combinations_with_replacement` order.
- `interaction_only=True` uses `combinations` (no repeats).
- `include_interaction=False` gives `[()] + [(i,)*e for e in 1..deg for i in features]`.
- Dense transform: for each term, `xp[..., i] = x[..., combo].prod(-1)`.
  - This is a fancy-index gather plus a product per column, i.e.
    O(N·Σ|c|) work and a temporary per column.
  - There is no reuse of lower-degree products.
- Names: `"x0^2 x1"` (space separated, `^e` when e ≠ 1). The bias is named `"1"`.
- The output dtype equals the input dtype, so int input gives int features.

### 3.2 FourierLibrary (`fourier_library.py:326-365`)
- `xp = [sin(1·x_j), cos(1·x_j)]` for j, then the same with k=2, and so on.
- Each term is a separate `np.sin`/`np.cos` call; there is no Chebyshev recurrence.

### 3.3 CustomLibrary (`custom_library.py:171-210`)
- For each function f with arity a, takes every `combinations(range(n), a)`, or
  `combinations_with_replacement` when `interaction_only=False`, and evaluates
  `f(x[...,c0], x[...,c1], …)`.
- The output array is allocated with the input dtype. An integer x truncates the function values.

### 3.4 TensoredLibrary and PDE mixed terms
- `(A ⊗ B)[s, i·nB + j] = A[s,i]·B[s,j]`, built as `lib_i[..., :, "coord"] * lib_j[..., "coord", :]`
  and reshaped (`base.py:356-374`).
- Names are `A_i + " " + B_j`, consistent with the values (probe P6: `x1 cos(1 x0)` matches).

### 3.5 PDELibrary (`pde_library.py:303-390`)
- Multiindices are α ∈ {0..D}^m with 1 ≤ Σα ≤ D, in `itertools.product` order: the last axis varies
  fastest. Example for 2-D, D=2: (0,1),(0,2),(1,0),(1,1),(2,0), named `x0_2, x0_22, x0_1, x0_12, x0_11`.
- m = number of spatial axes, plus 1 if `implicit_terms`.
- Derivatives are applied sequentially per axis: ∂^α u = ∂_{a1}^{α1}(…), each step a fresh
  `differentiation_method(d=α_a, axis=a)` on the full grid.
- Column order:
  - `[1]`;
  - `f_1..f_L(u)`;
  - `∂^{α_1}u_1..u_n, ∂^{α_2}u_1..`;
  - mixed terms `f_l(u)·∂^{α_k}u_j`, with (k, j) outer and l inner.
- Mixed names are the concatenation `"x0x1_1"` with no separator. These are ambiguous when input
  names are multi-character.
- Values match the names (probe P4: `x1x0_1` = u1·∂x u0 holds).

### 3.6 FiniteDifference (`finite_difference.py`)
- Stencil size `n = 2⌊(d+1)/2⌋ − 1 + order` (`:86`). The evaluation point is offset
  `⌊(n−1)/2⌋` from the left, so:
  - d odd, order even: centered stencil, n odd;
  - order odd: n even, left-biased stencil;
  - d even, order even: centered stencil.
- Coefficients solve the moment (Vandermonde) system `Σ_j c_j (t_j − t_0)^p = d!·δ_{p,d}` for
  p = 0..n−1:
  - per interior point on non-uniform grids (`_coefficients`, `:96-118`);
  - once from `dt` on uniform grids (`_constant_coefficients`, `:209-216`);
  - with `np.linalg.solve` on raw, unscaled powers.
- Interior output: `x_dot[(n−1)//2 : −⌈(n−1)/2⌉]`.
  - Uniform: a shifted-slice sum (`:265-272`).
  - Non-uniform: `_accumulate` gathers `x[stencil_inds]`, giving an n×|x| temporary, then
    contracts with an einsum (`:218-239`).
- Boundary, non-periodic (`:120-154`):
  - Each of the first ⌊(n−1)/2⌋ points uses the same one-sided stencil of `d+order` points starting
    at index 0, with the evaluation point moved. The last `right_len` points use the mirror stencil.
  - `right_len = ⌊(n−1)/2⌋ + (order odd)`.
  - Nominal boundary accuracy is `order`.
- Boundary, periodic (`:156-207`):
  - Centered n-point stencils with wrapped indices.
  - For array t the period is inferred as `t[−1] − t[0] + (t[1] − t[0])`, and offsets are wrapped
    into (−P/2, P/2].
- `is_uniform=True` with array t uses `dt = t[1] − t[0]` without any check.
- Delivered accuracy (measured, §4):
  - uniform grids: interior O(h^order), except d even with odd order;
  - jittered non-uniform grids: d=2 loses one order.
- `drop_endpoints=True` leaves the boundary entries as NaN. The docstring states the opposite
  (`:36-38`).

### 3.7 SmoothedFiniteDifference (`smoothed_finite_difference.py:63-71`)
- `x_s = savgol_filter(x, window_length=11, polyorder=3, axis=0)`, then FD on `x_s`.
- `smoothed_x_ = x_s` when `save_smooth`, so the regression also uses the smoothed state.

### 3.8 SpectralDerivative (`spectral_derivative.py:44-70`)
- `x^(d) = IFFT[(i k)^d FFT(x)]`, with k = 2π·{0..⌊n/2⌋, −⌈n/2⌉+1..−1}/(n·dt).
- The positive Nyquist frequency is kept: harmless for odd d because `.real` discards it, and
  correct for even d.
- `.real.astype(x.dtype)` is always applied, because `x.dtype is complex` is always False (C12).

### 3.9 SINDyDerivative (`sindy_derivative.py:141-155`)
- `methods[kind](**kwargs).d(x, t, axis)`. A scalar t becomes `arange(N)·t`.
- `smoothed_x_ = differentiator.x(...)`.

### 3.10 WeakPDELibrary (`weak_pde_library.py`)
- **Domain sampling** (`_set_up_weights`, `:274-321`):
  - K centres are drawn uniformly per axis from [x_min + H_i, x_max − H_i] with the **global**
    `np.random`.
  - Cell index sets are grid points strictly inside (c − H, c + H) along each axis.
  - At least 2 points per axis are required; the resample branch is broken (C6).
- **Shrinking** (`:331-341`):
  - Each cell is shrunk to its first and last interior grid points.
  - `H_k = (x_last − x_first)/2`, `c_k = midpoint`, rescaled `x̃ = (x − c_k)/H_k ∈ [−1, 1]`.
  - Effective cells are therefore smaller than `H_xt` and differ per cell.
- **Test function**: φ_k(x̃) = Π_axes (1 − x̃_a²)^p, with p = max(p, max α).
  - Derivatives come from the binomial expansion:
    `φ^{(d)}(x) = Σ_k C(p,k)(−1)^k P(2(p−k), d) x^{2(p−k)−d}` (`_phi`, `:512`).
  - Indefinite integrals of φ^{(d)} and x·φ^{(d)} come from the same expansion (`:528-559`).
- **Quadrature** (`_linear_weights`, `:562-589`, and the left/right endpoint corrections):
  - The data f is assumed piecewise **linear** between grid points.
  - ∫ f·φ^{(d)} is integrated exactly for that interpolant, giving weights w_i with
    `∫ f φ^{(d)} ≈ Σ_i w_i f_i` (hat-function moments of φ^{(d)}).
  - Multi-D weights are outer products of the 1-D weights.
  - Measured convergence is O(h²) (§4.5).
- **Jacobians**:
  - `fullweights0[k] = W0 · Π_a H_{k,a}` (`:472-485`), for features ∫ f(u) φ.
  - `fulltweights[k] = Wt · Π_a H_{k,a}^{1−δ_{a,t}}` (`:452-469`), for ∂_t on φ.
  - `fullweights1[k][j] = W_α · Π_a H_{k,a}^{1−α_a}` (`:488-510`). Note: H^{1−α} is the correct
    chain-rule factor (d/dx = H^{-1} d/dx̃ per derivative).
- **Features** (transform, `:758-988`):
  - f(u) terms: `∫ f(u) φ_k`, as `tensordot(fullweights0[k], f(u)[cell])`.
  - Pure derivatives: `(−1)^{|α|} ∫ u ∂^α φ_k`, after integration by parts (`:809-825`). The data
    is never differentiated numerically.
  - Mixed `f(u)·∂^α u` (`:828-957`): integrate by parts m = ⌊α/2⌋ times,
    `(−1)^{|m|} Σ_{β≤m} C(m,β) ∫ ∂^β φ · ∂^{m−β} f(u) · ∂^{α−m} u`.
    - ∂^{m−β} f(u) and ∂^{α−m} u are computed **pointwise on the full grid** with
      `differentiation_method` (FD by default).
    - So mixed weak terms still contain numerical derivatives of noisy data. For α=1 that is a
      full first derivative of u.
    - The lookups `j0, j1, j2 = np.where(np.all(derivs == …))[0][0]` (`:920-924`) assume every
      needed sub-multiindex is in `multiindices`. A custom, sparse `multiindices` would hit
      IndexError (hypothesis; custom multiindices crash earlier anyway, C5).
  - Bias: Σ_i w0_i = ∫φ_k (Jacobian included), not a column of ones.
- **Target** (`convert_u_dot_integral`, `:623-649`): `−∫ u ∂_t φ_k`. This is valid only when φ
  vanishes on ∂Ω_k, which needs p ≥ 1; p=0 gives a zero target (C10).
- **Multiple trajectories**: the same cells and weights are reused for every trajectory. A
  trajectory longer than the grid is accepted silently and only its first part is used (C14).

### 3.11 SINDyPILibrary (`sindy_pi_library.py:331-407`)
- Columns: `[1] + f_i(x combos) + g_k(ẋ combos) + f_i(x)·g_k(ẋ)`, with ẋ = `nan_to_num(FD(x, t))`
  computed inside `transform`.
- Since `t` is fixed at construction, every trajectory must share one time base.

---

## 4. Measured derivative accuracy

Test function: f(t) = sin 3t + ½ cos t on [0, 2], with analytic derivatives (`probe_fd.py`).

- Columns:
  - "int" = max error over points not touched by boundary stencils;
  - "edge" = error at index 0;
  - "rate" = log2(e_257 / e_513).
- Grids:
  - **uniform**;
  - **stretched**: t = 2(s + 0.3 sin(πs)/π), a smooth map with h ratio about 1.6;
  - **jitter**: interior nodes perturbed by U(±0.3h), seed 0.

### 4.1 FiniteDifference, interior and edge (selected; full table in the probe output)

| grid | d | order | n_st | int N=65 | int N=513 | rate | edge N=65 | edge N=513 | edge rate |
|---|---|---|---|---|---|---|---|---|---|
| uniform | 1 | 1 | 2 | 1.47e-1 | 1.84e-2 | 1.00 | 1.22e-2 | 1.05e-3 | 1.09 |
| uniform | 1 | 2 | 3 | 4.46e-3 | 6.98e-5 | 2.00 | 8.76e-3 | 1.37e-4 | 2.00 |
| uniform | 1 | 3 | 4 | 2.07e-4 | 4.04e-7 | 3.00 | 7.31e-5 | 2.44e-8 | 3.76 |
| uniform | 1 | 4 | 5 | 7.72e-6 | 1.89e-9 | 4.00 | 4.57e-5 | 1.13e-8 | 4.00 |
| uniform | 1 | 6 | 7 | 1.45e-8 | 1.03e-13 | (floor) | 2.82e-7 | 1.16e-12 | 5.93 |
| uniform | 2 | 2 | 3 | 6.62e-3 | 1.04e-4 | 2.00 | 7.84e-3 | 2.15e-5 | 2.74 |
| uniform | 2 | **3** | 4 | 6.62e-3 | 1.04e-4 | **2.00** | 6.10e-3 | 1.21e-5 | 3.00 |
| uniform | 2 | 4 | 5 | 7.72e-6 | 1.92e-9 | 3.97 | 1.03e-4 | 3.30e-9 | 4.95 |
| uniform | 3 | 2 | 5 | 5.93e-2 | 9.29e-4 | 2.00 | 4.11e-1 | 6.49e-3 | 2.00 |
| uniform | 3 | 4 | 7 | 1.21e-4 | 3.49e-8 | 3.77 | 3.91e-3 | 1.02e-6 | 3.94 |
| stretched | 1 | 2 | 3 | 7.17e-3 | 1.16e-4 | 2.00 | 1.48e-2 | 2.32e-4 | 2.00 |
| stretched | 1 | 4 | 5 | 2.03e-5 | 5.38e-9 | 3.99 | 1.29e-4 | 3.23e-8 | 4.00 |
| stretched | 2 | 2 | 3 | 1.07e-2 | 1.67e-4 | 2.00 | 1.69e-2 | 4.36e-5 | 2.79 |
| jitter | 1 | 2 | 3 | 6.09e-3 | 1.07e-4 | 1.99 | 8.82e-3 | 1.38e-4 | 2.00 |
| jitter | 2 | **2** | 3 | 1.44e-1 | 3.50e-2 | **0.95** | 6.75e-3 | 1.88e-5 | 2.73 |
| jitter | 2 | 4 | 5 | 3.77e-4 | 1.06e-6 | **2.90** | 8.81e-5 | 2.68e-9 | 5.03 |
| jitter | 3 | 2 | 5 | 6.54e-2 | 1.12e-3 | 1.99 | 3.65e-1 | 5.76e-3 | 2.00 |

Findings:

- On uniform and smooth grids, the nominal order is achieved in the interior for d=1 and for even
  order with d=2.
- **d even with odd `order` delivers order−1.** The 4-point off-centred stencil for d=2 is
  second-order, not third (uniform rate 2.00). The `order` argument overpromises.
- **On rough non-uniform grids, d=2 loses one order** (jitter: order 2 gives rate 0.95, order 4
  gives 2.90). The centred-stencil superconvergence relies on symmetry. This is expected
  mathematically but undocumented.
- Boundary one-sided stencils have the same nominal order but 2–30× larger constants. For d=3 the
  edge error is 7× the interior error.
- `is_uniform=True` on the stretched grid (N=257) gives max error **1.11**, with no warning.
- With `drop_endpoints=True`, N=33, the NaN indices are:

  | order | NaN indices |
  |---|---|
  | 1 | [32] |
  | 2 | [0, 32] |
  | 3 | [0, 31, 32] |
  | 4 | [0, 1, 31, 32] |

  The lost points are asymmetric for odd order.

### 4.2 Round-off floor (uniform grid, t ∈ [0, 1.7], non-dyadic; `probe_fd3.py`, `probe_coef.py`)

| order, d | N=1001 | N=10001 | N=100001 | best observed |
|---|---|---|---|---|
| 2, 1 | 2.60e-5 | 2.60e-7 | 2.60e-9 | still truncation-limited |
| 4, 1 | 4.06e-10 | 3.33e-12 | 3.97e-11 | ~1e-12 |
| 8, 1 | 4.97e-12 | 1.28e-11 | 2.55e-10 | ~5e-12 |
| 4, 2 | 5.95e-9 | 4.55e-8 | 1.19e-5 | ~6e-9 |
| 8, 2 | 2.17e-8 | 1.33e-6 | 1.58e-4 | ~2e-8 |

- The dt path and the array-t path agree to 1e-14 at N=101 and 9.5e-7 at N=10001 (order 8, d=2).
- On dyadic grids such as `linspace(0, 2, 1025)` they are bit-identical.
- The Vandermonde-solve coefficients have an absolute error of ~1e-13 relative to exact Fornberg
  weights. Example: order 8, d=2, coefficients in units of dt²; max error 2.4e-13 at dt=1e-4,
  i.e. about 1000 ulp.
- That error is amplified by 1/dt^d. At N=10001, order 8, d=2, the observed error of 1.3e-6 is
  about 30× above the pure-data round-off estimate ε‖c‖₁/h² ≈ 4e-8.
- Recommendation: use Fornberg's recursion or a scaled Vandermonde (offsets measured in units of
  h).

### 4.3 Periodic FD (sin t, full period, array t)

| N | order 2 | order 4 |
|---|---|---|
| 32 | 6.41e-3 | 4.93e-5 |
| 64 | 1.61e-3 | 3.09e-6 |
| 128 | 4.02e-4 | 1.93e-7 |
| 256 | 1.00e-4 | 1.21e-8 |

- Clean order 2 and order 4, including at the endpoints.
- With scalar dt the error is identical (1.61e-3 / 3.09e-6 at N=64).
- On a non-uniform periodic grid (t + 0.2 sin t, N=64) the error is 2.3e-3 uniformly.
- Odd orders are broken (C1).

### 4.4 Other differentiators (`probe_other.py`, N=257 on [0, 2] unless stated)

- SmoothedFD (savgol 11/3), clean signal:

  | N | interior max | edge |
  |---|---|---|
  | 65 | 5.15e-3 | — |
  | 513 | 6.99e-5 | — |
  | 1025 | 1.75e-5 | 3.45e-5 |

  Rate about 2, dominated by FD2.
- Noisy (σ=0.01), N=513, interior RMSE: FD2 1.85, SFD w11 0.467, SFD w31 0.148.
- Spectral:
  - periodic sin(6πt): max error 2.3e-14 (N=16) to 4.1e-13 (N=128); d=2 at N=64: 2.0e-11;
  - non-periodic f: max error grows with N, 3.28 at N=16 to **41.7** at N=128, from the Gibbs
    effect at the ends; mid-domain 9e-3.
  - No warning on non-uniform t: max error 1.6.
- SINDyDerivative (derivative 0.6.3), clean max interior / edge / noisy RMSE / time:

  | kind and kwargs | clean max interior | edge | noisy RMSE | time |
  |---|---|---|---|---|
  | finite_difference k=1 | 2.8e-4 | 2.2e-3 | 0.92 | 2.4 ms |
  | savitzky_golay (left=right=0.05, order 3) | 2.9e-6 | 5.4e-6 | 0.19 | 22 ms |
  | spline s=1e-2 | 0.18 | 0.39 | 0.79 | 1.3 ms |
  | trend_filtered order 0, α=1e-2 | 2.09 | 0.92 | 0.79 | 57 ms |
  | spectral | 5.9 | 86 | — | 0.5 ms |
  | kalman α=1e-4 | 7.5e-3 | 3.9e-2 | 0.033 | 61 ms |

  - spectral is non-periodic data, so the large error is expected.
  - kalman is the best of these on noise.
  - The numbers depend strongly on the hyperparameters and are recorded only as a baseline.

### 4.5 Weak form quadrature (`probe_weak.py`)

**Weight sums.** These are exact identities: Σw0 = H∫φ and Σwt = 0. Any deviation is round-off
from the binomial expansion.

| p | rel. error of Σw0 | \|Σwt\| |
|---|---|---|
| 2, 4 | ≤7e-16 | ≤5e-15 |
| 8 | 3e-15 | 1e-14 |
| 16 | **7.6e-13** | 4e-12 |
| 32 | **2.5e-8** | 9e-8 |

The error is independent of N, so it is cancellation in Σ(−1)^k C(p,k) x^{2(p−k)}.

**1-D target and feature vs adaptive quadrature** (p=4, H=0.2, K=20; error ratio 4 per halving
of h, i.e. O(h²)):

| N | max \|target err\| | max \|∫uφ err\| |
|---|---|---|
| 51 | 5.27e-4 | 1.73e-4 |
| 101 | 1.39e-4 | 4.56e-5 |
| 401 | 9.03e-6 | 2.96e-6 |
| 1601 | 5.70e-7 | 1.87e-7 |
| 3201 | 1.43e-7 | 4.67e-8 |

**Alternative, not upstream** (`probe_weak_trap.py`): the plain trapezoid rule on −u·φ' on the same
kind of grid-aligned cell gives:

| N | error |
|---|---|
| 51 | 8.96e-4 |
| 101 | 5.78e-5 |
| 201 | 3.73e-6 |
| 401 | 2.32e-7 |
| 801 | 1.46e-8 |

That is **O(h⁴)**: φ' vanishes to order p−1 at the cell ends, so the Euler–Maclaurin corrections
vanish. The cells differ between the two runs, so compare rates, not individual values. The
"exact integration of the linear interpolant" upstream is therefore *less* accurate than a simpler
rule on uniform grids.

**2-D (x,t), u = sin 2x cos t, D=2, degree 2.** Maximum relative error vs 60×60 Gauss quadrature
of the strong form:

| N per axis | u_t | u | u_xx | u·u_x (mixed) |
|---|---|---|---|---|
| 33 | 3.5e-3 | 3.5e-3 | 3.2e-3 | 2.0e-2 |
| 65 | 8.8e-4 | 8.8e-4 | 8.8e-4 | 4.9e-3 |
| 257 | 5.5e-5 | 5.5e-5 | 5.5e-5 | 3.5e-4 |

- All terms converge at O(h²).
- The mixed term is about 6× worse because it contains a pointwise FD derivative of u.
- The integrals are mathematically consistent: weak ∫uφ_xx equals strong ∫u_xx φ to quadrature
  accuracy, including the H^{1−α} Jacobians and the (−1)^{|α|} sign.

### 4.6 PDELibrary with the differentiators (`probe_pde_diff.py`; u = sin x on a periodic grid, N=64)

| method | u_x max error | u_xx max error |
|---|---|---|
| FD | 3.2e-3 | 1.8e-3 |
| FD periodic | 1.6e-3 | 8.0e-4 |
| FD order 4 | 1.8e-5 | 2.1e-5 |
| Spectral | 8.6e-15 | 1.5e-13 |
| SINDyDerivative(kind="spectral") | 8.6e-15 | **1.41** (wrong derivative, C13) |

- Non-uniform spatial grid (x = s^1.5, N=80): 3.2e-3.
- 2-D mixed ∂x1∂x2 (40×45 grid): interior error 1.6e-3.

---

## 5. Complexity and simplification opportunities

- **Size**: roughly 2,000 LOC of library code plus 500 LOC of differentiation code, against an
  essential core that is much smaller:
  - `weak_pde_library.py` is 992 lines, about 300 of them in `_set_up_weights` and `transform`;
  - the five tensor-weight builders (`tweights`, `weights0`, `weights1`, `full*`) repeat the same
    code;
  - left/right/interior weights are three code paths for one formula.
- **Two parallel PDE code paths.** `PDELibrary` and `WeakPDELibrary` duplicate:
  - multiindex generation;
  - naming, with two different `derivative_string` implementations, one of them buggy (C4);
  - column assembly;
  - feature counting.

  One "term planner" producing (function term, multiindex) pairs, plus two evaluators (strong and
  weak), would remove this duplication. Master's `_plan_weak_form` moves in this direction.
- **`SINDyPILibrary`** is deprecated and duplicates `CustomLibrary`, `TensoredLibrary` and `FD`.
  It can be expressed as `Custom(x) + Custom(ẋ) + Custom(x)*Custom(ẋ)`. Candidate to drop
  (document the omission).
- **`GeneralizedLibrary`** is a superset of `ConcatLibrary` and `TensoredLibrary`, and
  `ParameterizedLibrary` is a preset of it. A single "library expression" model would simplify all
  four:
  - a list of (input subset, factor list) products;
  - `+` as concatenation and `*` as tensoring.
- **`IdentityLibrary`** should be a real class or an alias of degree-1 polynomial terms.
- **`PolynomialLibrary`** depends on sklearn's private `_combinations` and inherits sklearn's
  constructor and validation. A 20-line multi-index generator plus an incremental product
  (degree-k columns = degree-(k−1) columns × x_j for j ≥ last index) removes the dependency and
  the per-column fancy-index gather (§7).
- **FiniteDifference** has:
  - three coefficient builders (interior, forward boundary, periodic boundary) and two
    accumulation paths;
  - an `axis` that is mutated;
  - a per-point Vandermonde solve.

  Replacement: Fornberg weights per point, with uniform grids special-cased to one stencil, and
  one `einsum`/`sliding_window_view` accumulation.
- **Weak form**:
  - Cells, weights and target are fixed at `__init__` from the global RNG. This makes the library
    data-shape-dependent, non-clonable and non-reproducible.
  - Proposal: build the weights at fit time from an explicit seed or explicit cells.
  - Represent the K test functions as separable sparse matrices V_a (K × N_a) per axis. Then
    feature[k] = Σ V_x[k,i] V_t[k,j] F[i,j]. This is one `einsum` / sparse product for all K and
    all features, instead of Python loops over K, derivatives and features.
  - Trapezoid or Gauss quadrature on the grid is simpler and higher order on uniform grids (§4.5).
- **AxesArray**: about 900 lines of `ndarray` subclassing, with string indexing used in a handful
  of places. An explicit "(spatial..., time, coord)" convention with plain arrays plus a small
  shape-metadata object would be simpler. Several upstream bug fixes (93f14a7, 690aa06, f5b2015,
  18d449e, f13d593, 21e933b) were AxesArray plumbing.

---

## 6. Potential bugs and numerical issues

Labels:
- **CONFIRMED** = reproduced in the pinned environment; the snippet output is shown.
- **HYPOTHESIS** = suspected from reading the code, not reproduced.
- "(master: present)" = the offending line still exists at `c4421fc`.

All snippets assume `import numpy as np; import pysindy as ps; from pysindy.feature_library import *;
from pysindy.differentiation import *; x = np.random.default_rng(0).standard_normal((50,3))`.

**C1. FiniteDifference(periodic=True) is broken for odd `order`** (`finite_difference.py:301-307`).
CONFIRMED.
- The periodic boundary index set has ⌊(n−1)/2⌋ entries on the right, but the interior leaves
  ⌈(n−1)/2⌉ points.
```python
t=np.arange(64)*2*np.pi/64
FiniteDifference(order=1, periodic=True)._differentiate(np.sin(t)[:,None], t)  # ValueError: shape mismatch (0,1)
d=FiniteDifference(order=3, periodic=True)._differentiate(np.sin(t)[:,None], t); np.isnan(d).sum()  # -> 1 (x_dot[-2] is NaN)
```

**C2. GeneralizedLibrary tensored feature names are literal `"x{k}"`** (`generalized_library.py:274`,
missing `f`-prefix). CONFIRMED (master: present).
```python
GeneralizedLibrary([PolynomialLibrary(1,include_bias=False), FourierLibrary()], tensor_array=[[1,1]]).fit(x).get_feature_names()[-2:]
# ['x{k} sin(1 x{k})', 'x{k} cos(1 x{k})']
```
This affects every `ParameterizedLibrary` (SINDy-CP) model printed without explicit feature names.

**C3. `exclude_libraries` is ignored in `n_output_features_`, and the weak/strong mixing guard is
dead** (`generalized_library.py:192-196` and `:290-307`). CONFIRMED.
- `lib not in self.exclude_libraries` compares estimator objects with ints, so nothing is excluded.
- `has_weak` / `has_nonweak` look for the attribute `libraries_`, which no class defines.
```python
lib = ParameterizedLibrary(num_features=2, num_parameters=1).fit(x)
lib.n_output_features_, lib.transform(x).shape[1]   # (20, 12)
GeneralizedLibrary([WeakPDELibrary(spatiotemporal_grid=np.linspace(0,1,50),K=10), PolynomialLibrary()])  # no error raised
```
Impact on the core (HYPOTHESIS): `n_output_features_` is read by `deeptime.py:187` and by user
code. It is not used for regression shapes.

**C4. PDELibrary `implicit_terms=True` names every derivative axis "t"** (`pde_library.py:228`).
CONFIRMED.
- The condition `(axis == ax_time,)` is a 1-tuple and therefore always truthy.
```python
lib = PDELibrary(PolynomialLibrary(1,include_bias=False), 1, spatial_grid=np.linspace(0,1,10),
                 temporal_grid=np.linspace(0,1,20), implicit_terms=True).fit(np.random.randn(10,20,1))
lib.get_feature_names()   # ['x0', 'x0_t', 'x0_t', 'x0x0_t', 'x0x0_t']  (the first should be x0_1)
```

**C5. WeakPDELibrary crashes with user `multiindices`, with `set_params`, and with sklearn `clone`**
(`weak_pde_library.py:210-222`, `:146-147`). CONFIRMED.
- The local name `multiindices` is only bound when `self.multiindices is None`.
- After the first setup `self.multiindices` is a list, so any re-setup fails.
- `is_uniform` / `periodic` are constructor parameters that are never stored.
```python
WeakPDELibrary(spatiotemporal_grid=np.linspace(0,1,50), K=5, multiindices=[[1]])  # UnboundLocalError
w = WeakPDELibrary(spatiotemporal_grid=np.linspace(0,1,50), K=5); w.set_params(K=7)  # UnboundLocalError
from sklearn.base import clone; clone(w)   # AttributeError: no attribute 'is_uniform'
```
The constructor also overwrites `derivative_order`, `p`, `H_xt` and `spatiotemporal_grid`
(`:219,231,250,256`), which violates the sklearn parameter contract.

**C6. Weak-cell resampling raises on numpy ≥2; coarse grids cannot be used**
(`weak_pde_library.py:309-315`). CONFIRMED with numpy 2.4.6.
- `np.random.uniform(..., size=1)` is assigned into a scalar slot.
- On older numpy (HYPOTHESIS) it would instead loop forever when no cell can contain 2 points.
```python
for N in [10,15,20,25]: ...WeakPDELibrary(spatiotemporal_grid=np.linspace(0,1,N), K=100)
# N=10,15,20: 20/20 seeds -> ValueError: setting an array element with a sequence; N=25: 0/20
```
Any axis with fewer than about 21 points under the default H_xt = L/20 fails, which includes
spatial axes of many PDE datasets.

**C7. SINDyPILibrary pairs x_dot function names in reverse order** (`sindy_pi_library.py:233,254`
use `function_names[-1-i]`). CONFIRMED (master: present).
```python
lib = SINDyPILibrary(library_functions=[lambda a:a], x_dot_library_functions=[lambda a:a, lambda a:a**2],
        function_names=[lambda s:s, lambda s:s, lambda s:s+"^2"], t=np.linspace(0,1,50)).fit(x[:,:1])
lib.get_feature_names()  # ['x0', 'x0_dot^2', 'x0_dot', ...]; column 1 is actually x0_dot
```

**C8. SINDyPILibrary crashes with only one function family** (`sindy_pi_library.py:298,306`).
CONFIRMED.
- `library_functions` only, no names: `TypeError: object of type 'NoneType' has no len()`.
- `x_dot_library_functions` only: `AttributeError: no attribute 'n_output_features_'`.

**C9. sklearn `get_params` / `clone` fail for PDELibrary, CustomLibrary, ParameterizedLibrary and
SINDyPILibrary.** CONFIRMED.
- The constructor arguments are stored under different names (`functions`, `x_functions`) or not
  stored at all (`is_uniform`, `periodic`, `feature_library`).
- `clone(PDELibrary(derivative_order=1, spatial_grid=xs))` gives
  `AttributeError: 'PDELibrary' object has no attribute 'is_uniform'`.
- The same error class appears for `CustomLibrary` (`library_functions`), `ParameterizedLibrary`
  (`feature_library`) and `SINDyPILibrary`.
- Master fixed `PDELibrary` (commit 9f7963b).

**C10. Weak library with p=0 silently produces a zero target** (`weak_pde_library.py:252-256` only
rejects p<0). CONFIRMED.
- `WeakPDELibrary(spatiotemporal_grid=t, K=5, p=0).convert_u_dot_integral(np.sin(t)[:,None])`
  returns `[0,0,0,0,0]`.
- Integration by parts in time needs φ to vanish at the boundary, which requires p ≥ 1.
- More generally, p must exceed every *integrated* derivative order. The code enforces
  p ≥ max α but not p ≥ 1 for time.

**C11. SmoothedFiniteDifference always smooths along axis 0 and shares a mutable default
`smoother_kws`** (`smoothed_finite_difference.py:49,61`). CONFIRMED.
```python
a = SmoothedFiniteDifference(axis=1); a.smoother_kws   # {'window_length': 11, 'polyorder': 3, 'axis': 0}
b = SmoothedFiniteDifference(); b.smoother_kws["window_length"]=5
SmoothedFiniteDifference().smoother_kws["window_length"]   # 5 -- all default instances share one dict
```
- With the core default `axis=-2` on PDE data `(x, t, coord)`, the data is smoothed along *space*
  but differentiated along *time*.
- Smoothed data also replaces x in the regression (`save_smooth=True`).

**C12. SpectralDerivative discards the imaginary part of complex input and truncates integer
input** (`spectral_derivative.py:63-70`; `x.dtype is complex` is always False). CONFIRMED
(master: present).
- For z = e^{it}: the output dtype is complex128, but max |d − iz| = 1.0.
- An int input returns int64 values (`[0 2 1 2 …]`).
- Non-uniform `t` is accepted silently (max error 1.6).

**C13. SINDyDerivative inside PDELibrary/WeakPDELibrary ignores `d`.** CONFIRMED.
- `PDELibrary(..., differentiation_method=SINDyDerivative, diff_kwargs={"kind":"spectral"})` makes
  `x0_11` a *first* derivative (max error vs −sin x is 1.41).
- `d` goes into `kwargs` and is never used as a derivative order.
- Also: `SINDyDerivative()` without `kind` raises `KeyError('kind')`, and
  `SINDyDerivative(kind=…).set_params(save_smooth=False)` raises `KeyError('kwargs')`
  (`sindy_derivative.py:126`).

**C14. The weak library accepts trajectories whose shape differs from `spatiotemporal_grid`.**
CONFIRMED.
- Built on a 100-point grid, `transform` of a 200-point trajectory returns (10, 1) features with
  no error.
- Cells index only the first 100 samples, and the time scale is inconsistent.

**C15. Refitting a composite on data with more features silently drops the new features**
(`base.py:415-418`, `generalized_library.py:156-159`; `inputs_per_library` is written in `fit`).
CONFIRMED.
- Tensored library refit from 2 to 3 inputs: `n_output_features_ = 8`; a fresh fit gives 18.
- Generalized library: names `['x0', 'x1']`.

**C16. FiniteDifference mutates `self.axis` when it is negative** (`finite_difference.py:250-252`).
CONFIRMED.
- `FiniteDifference(axis=-1)` used on 2-D data, then on 3-D data, differentiates the 3-D data along
  axis 1 instead of the last axis, silently.
- The core default is `axis=-2`. One `SINDy` object fitted on ODE (2-D) data and then on PDE
  (3-D) data would differentiate along the wrong axis (HYPOTHESIS, same mechanism).

**C17. CustomLibrary arity by `__code__.co_argcount`.** CONFIRMED.
- `CustomLibrary([np.sin])` raises AttributeError (ufuncs have no `__code__`).
- `lambda a, b=2: a*b` is treated as binary and produces `f0(x0,x1)`.
- The per-variable 2-D function list promised in the docstring raises AttributeError.

**C18. FD `order` overpromises for even d with odd order; d=2 loses one order on non-uniform
grids.** CONFIRMED (numbers in §4.1). The error message at `finite_difference.py:89-94` states the
inequality backwards ("required that d >= stencil_size"). The `drop_endpoints` docstring is also
inverted (`:36-38`).

**C19. Weak test-function round-off for large p.** CONFIRMED (§4.5):
- relative error of the weight sum 7.6e-13 at p=16 and 2.5e-8 at p=32, independent of N;
- the cause is alternating binomial-expansion cancellation in `_phi_int` / `_xphi_int`.

**C20. FD Vandermonde coefficients carry ~1e-13 absolute error, about 1000 ulp.** CONFIRMED
(§4.2): order-8 coefficients vs exact Fornberg weights. That the solve dominates the high-N error
floor (about 30× the data round-off) is a HYPOTHESIS. It fits the magnitudes but was not isolated
further.

**C21. Integer inputs give integer outputs in FD, Polynomial and Custom.** CONFIRMED.
- `FiniteDifference()._differentiate(np.arange(10)[:,None]**2, t)` returns int64.
- NaN fill into an int array is undefined.

**H1. TensoredLibrary of two weak libraries is mathematically invalid.** HYPOTHESIS, from the
mathematics.
- It returns (∫fφ)(∫gφ) instead of ∫fgφ.
- Nothing prevents it; only `ParameterizedLibrary` corrects the case of a constant parameter.

**H2. Global RNG side effects.** CONFIRMED that different `np.random.seed` values give different
cells (B5d). HYPOTHESIS that this breaks reproducibility of downstream ensembles: constructing a
`WeakPDELibrary` consumes global RNG state.

**H3. User-supplied `x_dot` with a weak library is passed raw (N rows), while the library has K
rows** (`_core.py:392`). HYPOTHESIS: this should error in the optimizer rather than silently
mis-fit. Not run.

**H4. Mixed weak terms with custom, non-closed `multiindices` would hit IndexError in the
product-rule lookups** (`:920-924`). HYPOTHESIS; it is currently masked by C5.

**H5. Rectilinear-grid assumption.** HYPOTHESIS. Curvilinear `spatial_grid` arrays are accepted,
but only the first row and column coordinates are used (`pde_library.py:339-347`), with no check.

**H6. `PolynomialLibrary(degree=0, include_bias=False)` raises
`ValueError: need at least one array to concatenate`.** CONFIRMED. The empty library is
degenerate, but the error message is opaque.

---

## 7. Performance bottlenecks (measured; best of 3, single thread; `probe_perf.py`)

**PolynomialLibrary.transform vs sklearn `PolynomialFeatures` vs a naive incremental-product
prototype.** All outputs are bit-for-bit comparable (`allclose`).

| N | n | deg | n_out | pysindy | sklearn | incremental |
|---|---|---|---|---|---|---|
| 1e4 | 3 | 2 | 10 | 1.7 ms | 0.7 ms | 0.8 ms |
| 1e4 | 3 | 5 | 56 | 10.6 ms | 2.8 ms | 6.2 ms |
| 1e4 | 10 | 3 | 286 | 83 ms | 14 ms | 49 ms |
| 1e5 | 10 | 3 | 286 | 843 ms | 331 ms | 753 ms |
| 1e4 | 20 | 4 | 10626 | 3787 ms | 582 ms | 2470 ms |
| 1e3 | 50 | 3 | 23426 | 2372 ms | 69 ms | 422 ms |

The pysindy transform is 2.5–34× slower than sklearn. The cost is the per-column Python loop with
a fancy-index gather `x[..., combo].prod(-1)` (`polynomial_library.py:255-256`).

**FiniteDifference d=1, order 2, x of shape (N, 10):**

| N | dt path | array-t path | peak alloc (array-t) | np.gradient |
|---|---|---|---|---|
| 1e4 | 0.9 ms | 4.6 ms | — | 0.7 ms |
| 1e5 | 11.6 ms | 47 ms | 46 MiB for 8 MiB of data | 13.4 ms |
| 1e6 | 187 ms | 594 ms | 458 MiB for 76 MiB of data | 203 ms |

The array-t path allocates about 6× the data size because of the `x[stencil_inds]` gather in
`_accumulate`, and is 3–5× slower.

**PDELibrary** (1-D space, D=3, degree 2, 2 fields, 41 columns): 11 ms at 128×128, 74 ms at
256×512. Acceptable.

**WeakPDELibrary, 2-D (x,t), D=2, degree 2:**

| grid | K | init (weights) | transform | target |
|---|---|---|---|---|
| 64² | 100 | 121 ms | 51 ms | 4.8 ms |
| 128² | 100 | 121 ms | 54 ms | 4.9 ms |
| 256² | 100 | 128 ms | 66 ms | 5.3 ms |
| 128² | 400 | 375 ms | 201 ms | 20 ms |

- 1-D time-only, N=1e4, K=200, degree 3, 3 fields: init 326 ms, transform 45 ms.
- Cost scales linearly with K and is nearly independent of grid size, so it is Python-loop overhead.
- Per-cell loops: K × (#derivatives) × (#product-rule terms) `tensordot` calls, plus list
  concatenation `self.x = self.x + [...]` inside loops (`:320,467,485,509`).
- Mixed terms also recompute full-grid FD derivatives in every `transform`.
- Construction cost is paid at every `__init__`, so also on every `clone` / grid-search candidate.
- A separable sparse-matrix formulation would make it a few dense or sparse products.

**Summary of hot spots, in priority order:**
1. Polynomial column loop.
2. Weak per-cell Python loops and their init cost.
3. FD non-uniform gather memory.
4. Refitting `function_library` inside every PDE/weak `transform`.
