# M8a A5 — agent notes (runtime: polynomial library and finite differences)

Parent: `rsi/continuous` f957ffef0 (src/sindy identical to `checkpoint/m7-frozen`). Candidate
commit: c2cfce634 (src diff only in `src/sindy/libraries.py`, `src/sindy/differentiation.py`).
Class 1. Results are claimed bitwise identical; the lead's G1–G3 are authoritative.

## Profile (before)

- `Polynomial(2).transform`, X (5000, 3): about 240 µs, of which `eval_monomials` about 165 µs and
  `poly_exponents` about 23 µs. Per column, `eval_monomials` called `np.flatnonzero` on the row,
  copied a strided column `pw[e][:, j]`, multiplied it in place, then wrote it into the strided
  output column (one extra pass). `poly_exponents` called `np.bincount` + `np.array` once for
  every term.
- `finite_difference(X, dt)` order 2, X (5000, 3): about 620 µs. About 75 µs per stencil offset
  came from the fancy-indexed row gather `x[rows + ok]`, and about 40 µs per block from
  re-running the Python-loop Fornberg recursion on the same integer offsets in every call.
- Declared cases `sweep_features_deg3..5` are full `SINDy.fit` calls (Lorenz, T = 5000).
  cProfile at degree 5: about 90 % of the time is in `optimizers._stlsq` → `lstsq_svd`
  (`numpy.linalg.svd`). Library construction is about 4 % and the derivative about 2 %. Those
  cases cannot move much from changes in these two files. `optimizers.py` is out of A5 scope.

## Changes

1. `eval_monomials`: powers are built on one contiguous `(D, N)` copy of `x.T`
   (`pw[k] = pw[k-1] * pw[1]`, the same elementwise products as before). Each column is written
   directly into `out[:, k]`:
   - copy for a single factor, `1.0` for the bias;
   - otherwise `np.multiply(f0, f1, out=col)` followed by `col *= f_i`, with the factors in
     increasing variable index.

   The multiplication order per feature is exactly the old one: `((p_j0 * p_j1) * p_j2) …`, with
   powers by repeated multiplication. The nonzero pattern comes from `exps.tolist()` instead of
   one `flatnonzero` per row. The `ones_like(x)` array (never read) is gone.
2. `poly_exponents`: each degree block is built with one `np.bincount` over the flattened
   combination table, and the no-interaction rows are built as `e * eye(d)`. The rows, their
   order and the dtype (int64) are unchanged.
3. `finite_difference`: in the uniform path, the weights of the fixed integer offsets come from a
   private `@lru_cache(maxsize=64)` wrapper `_int_weights(offsets_tuple, d)` that calls
   `fornberg_weights` (a read-only array, at most 64 tiny vectors). Division by `h**d` still
   happens per call. The stencil rows are always consecutive, so each block accumulates in
   place into the output slice `out[lo:hi]`, zeroed first, so the summation is still
   `0.0 + w0*x0 + w1*x1 …`, which keeps signed zeros. The data come from slices `x[lo+ok:hi+ok]`
   instead of fancy-indexed copies. The zero-weight skip and the irregular path (with the
   negative-control anchor line `w = fornberg_weights(tt[idx] - tt[rows][:, None], d)`) are
   unchanged.

Not done (rejected while exploring, measured in scratch):
- Reusing lower-degree columns as prefixes. This is bitwise-safe when the prefix is exactly the
  left-to-right partial product, but it gained nothing at D = 3.
- Level-vectorized fancy-index gather/scatter. This was 2–4× slower: column fancy indexing on
  C-ordered arrays is slow.
- Computing a transposed `(P, N)` buffer then one transpose copy. This was slower: the transpose
  dominates.
- Row-chunked variants. These were slower because of Python overhead.
- Returning an F-ordered Θ. Rejected without testing: it could change the BLAS paths downstream.

## Verification (agent-side)

- `research/m8a/A5_selfcheck.py` extracts `checkpoint/m7-frozen:src/sindy` as `sindy_ref` and
  compares 16 136 cases bytewise. Each comparison checks shape, dtype, C/F contiguity and
  bytes, or the identical exception type and message. Seeds run from 0 to 4119. The cases
  cover:
  - Polynomial at degrees 0–5 with every bias, interaction_only and include_interaction
    combination, d in {1…6, 8, 12, 16, 24, 32, 48}, checking transform, column subsets,
    out-of-range columns, 1-D input, exponents, terms, names and poly_exponents;
  - inputs with huge or tiny scales, ±0, ±inf, NaN, subnormals, F-ordered and integer-valued
    data;
  - eval_monomials on arbitrary exponent rows;
  - Fourier, Custom, Concat, Tensor (2 and 3 factors), Subset, parameterized, and the compat
    GeneralizedLibrary;
  - finite_difference for every valid (order 1–6, d 1–4) pair, both boundaries, dt, uniform
    t, irregular t and an array passed as dt, plus FiniteDifference.apply and
    SmoothedFiniteDifference.apply;
  - repeated calls with changing dt (cache);
  - 120 end-to-end SINDy fits on single trajectories and multi-trajectory lists (dt, t lists,
    irregular t, smoothed FD), comparing coefficients and predict_derivative.

  Result: **PASS, 0 failures** (`results/m8a/A5/selfcheck.txt`). Sensitivity check: two
  deliberate mutations, (a) one 3-factor reassociation and (b) starting the FD accumulator at
  -0.0, gave 567 failures. Some of these hit the FD groups, so the check detects both kinds of
  rounding and sign changes.
- `./h ci` (quick suite): 1042 passed, 1 skipped (the existing sklearn skip); validate PASS.
- `pytest -m contract`: 168 passed. `tests/sindy/test_api_frozen.py`: passed.
  `docs/contracts/API_v1.json` is untouched.
- Negative controls m4/m5/m6 (`-m "full or standard or not full"`): passed. Both anchors
  (`irregular-as-uniform`, `parameterized-drop-cross`) are textually present and still
  meaningful.
- Complexity (`complexity_report.py`, core): SLOC 5243 → 5246 (+3), cc_sum 2301 → 2300,
  cc_max 82 → 82, functions with cc > 10: 51 → 51, exact duplication 2.37 % → 2.37 %,
  normalized duplication 7.41 % → 7.39 %.

## Timing (agent-side, CPU 71, direction only): `results/m8a/A5/agent_perf.txt`

- `m8a_paired_perf.py` (5 rounds):
  - `derivative` 0.38× and 0.48× (`faster` in both runs);
  - `predict_one` 0.74× and 0.58× (faster);
  - `fit` 0.875× (faster);
  - `sweep_systems_B64` 0.90× (faster);
  - `library_build` 0.92× and 0.76× median, but one round > 1 in each run, so **not `faster` by
    the rule**. This is noise on a 0.3 ms operation timed 7 times;
  - `sweep_features_deg2..5` 0.95–0.98× (neutral; SVD-bound);
  - no case `slower`; peak-RSS deltas within ±1 MB.
- Micro-benchmark (5 alternating process pairs):
  - polynomial transform at degree 2/3/4/5: 1.56× / 1.69× / 1.77× / 2.00× faster;
  - D = 12, degree 3: 2.4× faster;
  - FD order 2: 4.3× faster;
  - FD order 4, d = 2: 7.9× faster;
  - FD on an irregular grid: 1.46× faster;
  - smoothed FD: 1.54× faster.

## Risks / caveats

- Declared `sweep_features_deg3..5` will most likely **not** reach `faster` under the
  preregistered rule. Their time is dominated by the SVD in `optimizers.py`, outside A5's files.
  `library_build` may also miss `faster` because of noise (one bad round in each agent run).
  `derivative` is a robust `faster`.
- `eval_monomials` is internal (not in API_v1.json). It assumes float64 `x`, which is always the
  case through `as_states` (its only caller is `Polynomial.transform`). For a hypothetical direct
  caller with non-float64 `x`, the rounding of products with 3 or more factors could differ,
  because the old code multiplied in x's dtype and the new code multiplies in place in the
  float64 output column. No such caller exists in the package.
- `_int_weights` is a process-wide cache of at most 64 read-only arrays. `fornberg_weights`
  itself (used by `pde.py`) is unchanged.
- Running `./h ci` appended `test_start`/`test_end` events to `research/EXPERIMENT_LOG.jsonl` and
  wrote `results/tests/20261228-093405-quick.xml` in this worktree. These are left uncommitted.
