# M7 complexity report (per module, §8.4 Simplicity)

Commit `5ffc0b6bd1` (src dirty: False), generated 2026-12-30T19:02:39-08:00 by `sindy-bench/tools/complexity_report.py`. Counting rules: sindy-bench/tools/code_counts.py (sloc, logical, ast, cc); duplication: token shingles, K=40, exact and identifier-normalized, within the measured component; coupling: intra-package import graph incl. lazy imports. The same rules are applied to PySINDy v2.1.0 below and in `m7_matched_comparison.md`.

## sindy core (`src/sindy`)

| unit | physical | sloc | logical | ast_nodes | functions | classes | cc_sum | cc_mean | cc_p90 | cc_max | funcs_cc_gt_10 | dup_exact_pct | dup_normalized_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `__init__.py` | 72 | 55 | 22 | 284 | 1 | 0 | 2 | 2.0 | 2 | 2 | 0 | 0.0 | 64.58 |
| `_auto.py` | 260 | 216 | 176 | 2234 | 11 | 0 | 115 | 10.45 | 24 | 30 | 3 | 0.0 | 6.11 |
| `_tunable.py` | 48 | 30 | 28 | 344 | 6 | 0 | 21 | 3.5 | 3 | 8 | 0 | 0.0 | 0.0 |
| `_validate.py` | 98 | 74 | 74 | 848 | 5 | 0 | 40 | 8.0 | 11 | 16 | 2 | 7.98 | 7.98 |
| `baselines.py` | 107 | 71 | 69 | 902 | 14 | 2 | 25 | 1.79 | 2 | 7 | 0 | 0.0 | 6.26 |
| `controls.py` | 136 | 92 | 94 | 1316 | 10 | 1 | 44 | 4.4 | 8 | 16 | 1 | 0.0 | 6.92 |
| `differentiation.py` | 290 | 206 | 194 | 2563 | 20 | 3 | 77 | 3.85 | 8 | 11 | 1 | 0.0 | 7.28 |
| `ensemble.py` | 274 | 204 | 159 | 2618 | 12 | 2 | 100 | 8.33 | 14 | 19 | 4 | 6.15 | 13.26 |
| `forecasting.py` | 901 | 646 | 570 | 7472 | 78 | 8 | 290 | 3.72 | 9 | 27 | 6 | 2.64 | 11.92 |
| `io.py` | 328 | 254 | 187 | 2802 | 15 | 0 | 106 | 7.07 | 12 | 28 | 3 | 0.0 | 0.0 |
| `libraries.py` | 467 | 338 | 323 | 3994 | 53 | 8 | 173 | 3.26 | 6 | 10 | 0 | 4.0 | 11.7 |
| `model.py` | 1680 | 1259 | 1093 | 15194 | 118 | 5 | 665 | 5.64 | 12 | 39 | 18 | 4.34 | 9.58 |
| `optimizers.py` | 1095 | 764 | 705 | 10528 | 52 | 9 | 280 | 5.38 | 10 | 47 | 5 | 0.0 | 5.8 |
| `pde.py` | 692 | 535 | 474 | 7025 | 38 | 2 | 280 | 7.37 | 16 | 26 | 9 | 1.82 | 4.3 |
| `select.py` | 1476 | 1191 | 1016 | 15457 | 58 | 6 | 552 | 9.52 | 19 | 84 | 18 | 0.0 | 1.72 |
| `simulate.py` | 319 | 237 | 220 | 3176 | 20 | 3 | 95 | 4.75 | 12 | 18 | 3 | 5.12 | 13.79 |
| `weak.py` | 411 | 276 | 253 | 3658 | 26 | 2 | 109 | 4.19 | 8 | 22 | 2 | 0.0 | 1.32 |
| **core total** | 8654 | 6448 | 5657 | 80415 | 537 | 51 | 2974 | 5.54 | 12 | 84 | 75 | 1.92 | 7.04 |

## sindy compat (`src/sindy`/compat)

| unit | physical | sloc | logical | ast_nodes | functions | classes | cc_sum | cc_mean | cc_p90 | cc_max | funcs_cc_gt_10 | dup_exact_pct | dup_normalized_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `compat/__init__.py` | 1 | 0 | 1 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| `compat/pysindy.py` | 1753 | 1231 | 1086 | 12780 | 131 | 33 | 531 | 4.05 | 8 | 26 | 12 | 4.01 | 9.55 |
| **compat total** | 1754 | 1231 | 1087 | 12783 | 131 | 33 | 531 | 4.05 | 8 | 26 | 12 | 4.01 | 9.55 |

Optional-extension component: no optional-extension modules exist: pyproject declares no extras (C9); scikit-learn is used lazily/optionally by compat only.

**Shipped total (core + compat):** physical 10408, sloc 7679, logical 6744, ast_nodes 93198, functions 668, classes 84, cc_sum 3505, cc_mean 5.25, cc_p90 12, cc_max 84, funcs_cc_gt_10 87, dup_exact_pct 2.22, dup_normalized_pct 7.41.

## Coupling (import graph inside `sindy`, lazy imports included)

| module | fan-in | fan-out | imports | external (import time) | external (try-guarded) | external (lazy) |
|---|---|---|---|---|---|---|
| `sindy` | 0 | 11 | baselines, differentiation, ensemble, forecasting, io, libraries, model, optimizers, pde, select, weak | - | - | - |
| `sindy._auto` | 1 | 7 | _tunable, differentiation, forecasting, libraries, model, optimizers, select | numpy | - | - |
| `sindy._tunable` | 4 | 0 | - | numpy | - | - |
| `sindy._validate` | 8 | 0 | - | numpy | - | scipy |
| `sindy.baselines` | 1 | 2 | forecasting, model | numpy | - | - |
| `sindy.compat` | 0 | 0 | - | - | - | - |
| `sindy.compat.pysindy` | 0 | 9 | _validate, differentiation, ensemble, libraries, model, optimizers, pde, simulate, weak | numpy | sklearn | scipy |
| `sindy.controls` | 1 | 0 | - | numpy | - | scipy |
| `sindy.differentiation` | 7 | 2 | _tunable, _validate | numpy | - | scipy |
| `sindy.ensemble` | 3 | 1 | optimizers | numpy | - | - |
| `sindy.forecasting` | 5 | 6 | _validate, libraries, model, optimizers, select, simulate | numpy | - | - |
| `sindy.io` | 1 | 8 | _validate, differentiation, forecasting, libraries, model, optimizers, pde, weak | numpy | - | - |
| `sindy.libraries` | 9 | 2 | _tunable, _validate | numpy | - | - |
| `sindy.model` | 8 | 9 | _auto, _validate, controls, differentiation, libraries, optimizers, pde, select, simulate | numpy | - | - |
| `sindy.optimizers` | 8 | 2 | _tunable, ensemble | numpy | - | scipy |
| `sindy.pde` | 5 | 5 | _validate, differentiation, libraries, model, simulate | numpy | - | - |
| `sindy.select` | 4 | 6 | _validate, differentiation, forecasting, libraries, model, optimizers | numpy | - | - |
| `sindy.simulate` | 4 | 0 | - | numpy, scipy | - | - |
| `sindy.weak` | 3 | 2 | libraries, pde | numpy, scipy | - | - |

Import cycles (strongly connected components): _auto <-> forecasting <-> model <-> pde <-> select; ensemble <-> optimizers.

**Direct dependencies.** Declared: numpy>=2.0, scipy>=1.11. Imported by core: {"module_level": ["numpy", "scipy"], "guarded": [], "lazy": []}; by compat: {"module_level": ["numpy"], "guarded": ["sklearn"], "lazy": ["scipy"]}.

## Other components (counted separately, never added to shipped source)

| component | files | physical | sloc | logical | ast_nodes | functions | cc_mean | cc_max | funcs_cc_gt_10 | dup_exact_pct | dup_normalized_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|
| tests | 87 | 13840 | 10754 | 9481 | 152031 | 1027 | 4.55 | 27 | 70 | 4.14 | 12.86 |
| bench (sindy-bench/) | 78 | 19016 | 15058 | 11820 | 188580 | 877 | 5.68 | 75 | 123 | 19.49 | 29.7 |
| harness (harness/) | 14 | 2190 | 1737 | 1490 | 18327 | 105 | 5.77 | 58 | 14 | 1.46 | 4.23 |
| docs (executable .py under docs/) | 11 | 821 | 511 | 505 | 8329 | 15 | 1.13 | 2 | 0 | 0.0 | 4.7 |
| examples (examples/) | 9 | 920 | 664 | 612 | 10324 | 18 | 1.44 | 3 | 0 | 7.53 | 16.67 |
| research scripts (research/) | 269 | 28969 | 20103 | 16110 | 234193 | 801 | 5.65 | 107 | 110 | 8.22 | 19.76 |
| prototypes (not production) | 14 | 1089 | 898 | 903 | 13572 | 66 | 3.06 | 28 | 2 | 13.42 | 22.53 |

Prose: {"docs/ (markdown)": {"files": 45, "physical": 12502, "nonblank": 10704}, "top-level markdown": {"files": 6, "physical": 1261}}.

## PySINDy v2.1.0, same rules (whole package; matched subsets in `m7_matched_comparison.md`)

| unit | physical | sloc | logical | ast_nodes | functions | classes | cc_sum | cc_mean | cc_p90 | cc_max | funcs_cc_gt_10 | dup_exact_pct | dup_normalized_pct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `__init__.py` | 76 | 70 | 55 | 158 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 85.46 |
| `_core.py` | 1181 | 464 | 363 | 3530 | 34 | 3 | 150 | 4.41 | 12 | 19 | 5 | 16.72 | 33.66 |
| `_typing.py` | 14 | 11 | 11 | 198 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| `deeptime.py` | 199 | 55 | 36 | 257 | 6 | 2 | 6 | 1.0 | 1 | 1 | 0 | 0.0 | 0.0 |
| `differentiation/__init__.py` | 14 | 12 | 6 | 21 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| `differentiation/base.py` | 53 | 10 | 12 | 47 | 3 | 1 | 3 | 1.0 | 1 | 1 | 0 | 0.0 | 0.0 |
| `differentiation/finite_difference.py` | 310 | 217 | 116 | 2055 | 7 | 1 | 25 | 3.57 | 5 | 11 | 1 | 4.86 | 14.95 |
| `differentiation/sindy_derivative.py` | 85 | 35 | 35 | 276 | 4 | 1 | 10 | 2.5 | 2 | 5 | 0 | 0.0 | 0.0 |
| `differentiation/smoothed_finite_difference.py` | 71 | 24 | 23 | 163 | 2 | 1 | 6 | 3.0 | 2 | 4 | 0 | 0.0 | 0.0 |
| `differentiation/spectral_derivative.py` | 70 | 27 | 24 | 332 | 2 | 1 | 4 | 2.0 | 1 | 3 | 0 | 0.0 | 0.0 |
| `feature_library/__init__.py` | 27 | 26 | 13 | 42 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 98.85 |
| `feature_library/base.py` | 506 | 214 | 183 | 1655 | 30 | 3 | 74 | 2.47 | 4 | 11 | 2 | 6.61 | 12.29 |
| `feature_library/custom_library.py` | 210 | 93 | 71 | 616 | 5 | 1 | 23 | 4.6 | 7 | 7 | 0 | 27.23 | 47.09 |
| `feature_library/fourier_library.py` | 155 | 66 | 62 | 516 | 4 | 1 | 22 | 5.5 | 7 | 7 | 0 | 9.03 | 35.91 |
| `feature_library/generalized_library.py` | 307 | 182 | 117 | 1081 | 8 | 1 | 57 | 7.12 | 11 | 18 | 2 | 10.45 | 10.93 |
| `feature_library/parameterized_library.py` | 79 | 33 | 19 | 242 | 2 | 1 | 6 | 3.0 | 3 | 3 | 0 | 0.0 | 0.0 |
| `feature_library/pde_library.py` | 393 | 234 | 159 | 1627 | 6 | 1 | 61 | 10.17 | 13 | 30 | 2 | 24.58 | 27.81 |
| `feature_library/polynomial_library.py` | 296 | 172 | 98 | 960 | 8 | 1 | 38 | 4.75 | 7 | 10 | 0 | 0.0 | 0.0 |
| `feature_library/sindy_pi_library.py` | 407 | 221 | 127 | 1402 | 5 | 1 | 64 | 12.8 | 21 | 22 | 3 | 24.75 | 62.22 |
| `feature_library/weak_pde_library.py` | 992 | 626 | 389 | 6217 | 17 | 1 | 121 | 7.12 | 18 | 31 | 4 | 26.4 | 39.79 |
| `optimizers/__init__.py` | 49 | 46 | 26 | 99 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 91.61 |
| `optimizers/_constrained_sr3.py` | 405 | 275 | 151 | 1714 | 6 | 1 | 53 | 8.83 | 19 | 20 | 2 | 28.38 | 43.55 |
| `optimizers/base.py` | 460 | 255 | 186 | 1918 | 13 | 3 | 51 | 3.92 | 10 | 13 | 2 | 0.0 | 5.67 |
| `optimizers/frols.py` | 265 | 151 | 99 | 1283 | 5 | 1 | 23 | 4.6 | 3 | 13 | 1 | 3.91 | 4.0 |
| `optimizers/miosr.py` | 279 | 150 | 99 | 1191 | 7 | 1 | 30 | 4.29 | 8 | 12 | 1 | 0.0 | 8.85 |
| `optimizers/sbr.py` | 212 | 93 | 68 | 650 | 5 | 1 | 16 | 3.2 | 1 | 12 | 1 | 0.0 | 0.0 |
| `optimizers/sindy_pi.py` | 169 | 101 | 55 | 648 | 3 | 1 | 18 | 6.0 | 7 | 10 | 0 | 0.0 | 29.39 |
| `optimizers/sr3.py` | 382 | 211 | 135 | 1320 | 10 | 1 | 38 | 3.8 | 9 | 13 | 1 | 8.39 | 24.27 |
| `optimizers/ssr.py` | 271 | 160 | 118 | 1443 | 6 | 1 | 28 | 4.67 | 5 | 11 | 1 | 3.51 | 8.61 |
| `optimizers/stable_linear_sr3.py` | 338 | 228 | 113 | 1509 | 5 | 1 | 30 | 6.0 | 7 | 15 | 1 | 29.79 | 44.94 |
| `optimizers/stlsq.py` | 318 | 193 | 133 | 1508 | 8 | 1 | 35 | 4.38 | 8 | 12 | 1 | 0.0 | 7.87 |
| `optimizers/trapping_sr3.py` | 994 | 509 | 380 | 4777 | 27 | 2 | 94 | 3.48 | 6 | 20 | 2 | 1.47 | 6.2 |
| `optimizers/wrapped_optimizer.py` | 53 | 26 | 23 | 219 | 4 | 1 | 5 | 1.25 | 1 | 2 | 0 | 0.0 | 0.0 |
| `utils/__init__.py` | 86 | 79 | 41 | 123 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 99.64 |
| `utils/_axes.py` | 895 | 613 | 503 | 5480 | 47 | 4 | 197 | 4.19 | 8 | 17 | 3 | 0.0 | 3.08 |
| `utils/_axis_conventions.py` | 2 | 2 | 2 | 13 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0 | 0.0 |
| `utils/base.py` | 306 | 183 | 136 | 1495 | 20 | 0 | 59 | 2.95 | 6 | 12 | 2 | 17.2 | 33.26 |
| `utils/odes.py` | 520 | 405 | 94 | 5582 | 27 | 0 | 32 | 1.19 | 1 | 6 | 0 | 32.92 | 54.97 |
| **package total** | 11449 | 6472 | 4281 | 52367 | 336 | 40 | 1379 | 4.1 | 11 | 31 | 37 | 13.16 | 25.71 |

Upstream tests: 4214 SLOC (5298 physical); examples (.py): 1595 SLOC + 12 notebooks; docs prose: {"files": 12, "physical": 1228, "nonblank": 952}. Direct dependencies imported by the package: {"module_level": ["cvxpy", "derivative", "jax", "numpy", "numpyro", "scipy", "sklearn", "typing_extensions"], "guarded": ["gurobipy"], "lazy": []}. Import cycles: 0 ().

Highest upstream fan-in: `pysindy.utils` 16, `pysindy.feature_library.base` 10, `pysindy.optimizers.base` 10, `pysindy.differentiation` 5, `pysindy.feature_library.polynomial_library` 5.

## Reading notes

- SLOC excludes docstrings and comments; physical lines include them. Neither is a quality score by itself: our modules carry long docstrings (physical >> SLOC).
- Duplication percentages depend on K and on the unit set (a component is compared with itself only). Normalized shingles also match structurally similar code such as parameter-validation blocks; they are an upper bound on copy-paste.
- No figure here counts removed coverage, deleted documentation or moved code as a gain: the measurement is a baseline at the M7 freeze, not a comparison over time.
