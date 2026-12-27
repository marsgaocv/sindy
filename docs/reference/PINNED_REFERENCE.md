# Pinned reference: PySINDy

| Item | Value |
|---|---|
| Release | **v2.1.0** (latest release at 2026-12-26) |
| Commit | `1edf31260fc000692776b1f4259877e8b85e56e5` (tag v2.1.0) |
| Upstream HEAD at audit | `c4421fcec275c8f4cc5c1e93bebb961b212067ae` (branch `main`, v2.1.0 + 111 commits, 2026-03-24) |
| Full clone (history, read-only) | `/home/mars/sindy_upstream/pysindy` (2,166 commits) |
| Tag export (read-only) | `/home/mars/sindy_upstream/pysindy-v2.1.0` |
| Installed package | PyPI `pysindy==2.1.0` in conda env `sindy-ref`; byte-identical to the tag export except the generated `version.py` (checked with `diff -rq`) |
| Licence | MIT |
| Reference env lock | `envs/sindy-ref.txt` (numpy 2.4.6, scipy 1.17.1, scikit-learn 1.9.1, derivative 0.6.3, **cvxpy 1.7.5 (pinned, D-0006)**, gurobipy 14.0.0 (corrected 2026-12-26; previously misrecorded as 13.0.0, see F-0009) restricted licence, jax 0.10.2, numpyro 0.23.0) |

Upstream source is never imported by `src/`; it runs only through `sindy-bench/adapters/pysindy_ref.py`
(provenance of the imported module is recorded in every case result).

## Upstream test suite (runner: `sindy-bench/reference/run_upstream_tests.sh`)
Tests are copied to a temp dir and run against the installed package. All logs/junit in `results/reference/`.

| Run | Tier | Env variant | Tests | Fail | Skip | Wall | Interpretation |
|---|---|---|---|---|---|---|---|
| 20261226-161248 | default | no examples dir copied | – | collection error | – | 4.6 s | runner bug F-0003 |
| 20261226-161421 (first full; log `upstream-tests-20261226-161421.log`) | default | cvxpy 1.10.0 + gurobipy | 659 | 36 | 13 | 50 s | all 36 = GurobiError 'max_iter' (H-0001) |
| 20261226-161557 | default | gurobipy blocked | – | collection error (MIOSR import) | – | – | rejected variant |
| 20261226-161627 / 161739 | default | plugin attempts to drop GUROBI | 659 | 36 | 13 | – | plugins ineffective (H-0001 notes) |
| 20261226-161918 | default | cvxpy 1.7.5 (cloned env) | 659 | 0 | 13 | 45 s | **H-0001 supported** |
| **20261226-162126** | **default** | **sindy-ref, cvxpy 1.7.5** | **659** | **0** | **13** | **44 s** | **baseline** (peak RSS 1.5 GB) |
| 20261226-162221 | slow+notebooks | kernel = base python | 12 | 8 | 1 | 24 s | invalid: ModuleNotFoundError pysindy (F-0006) |
| 20261226-163231 | slow+notebooks | kernel fixed, no sympy | 12 | 8 | 1 | 40 s | 1 failure was missing sympy (ours) |
| **20261226-163340** | **slow+notebooks** | **sindy-ref + sympy** | **12** | **8** | **1** | **42 s** | **all 8 = stale notebooks (upstream defects)** |

Notebook failures at v2.1.0 (CONFIRMED, upstream example defects):
`10_PDEFIND_examples`, `12_weakform_SINDy_examples` — `SR3(threshold=...)` (v1 arg; v2 is `reg_weight_lam`);
`15_pysindy_lectures` — `SINDy(feature_names=...)` (v1 constructor arg); `4_scikit_learn_compatibility` —
`SINDy(t_default=...)`; `6_deeptime_compatibility` — `SINDyEstimator(t_default=...)`; `9_sindypi_with_sympy` —
`PDELibrary(library_functions=...)` (v1 arg); `11_SSR_FROLS_examples`, `13_ensembling` —
`sklearn.metrics.mean_squared_error(squared=False)` (removed in scikit-learn ≥1.6; environment-dependent).
Skips: 4 unconditional (`test_optimizers_complexity.py`), 8 unconditional in `utils/test_axes.py`, 1 external notebook.

## Recorded deviations (M1 review m-7, m-8)
- **Clone HEAD (m-8).** The full clone `/home/mars/sindy_upstream/pysindy` has `main@c4421fc` checked out, not the primary commit detached (plan §4.1 A.5). Analysis of the primary release uses the read-only export `/home/mars/sindy_upstream/pysindy-v2.1.0`. The reviewer confirmed it is identical to `git archive v2.1.0`. The clone itself is used only for history and drift.
- **Installed package (m-7).** The reference env installs pysindy 2.1.0 from the PyPI wheel, not from the pinned checkout (plan §4.1 A.6). The reviewer confirmed the wheel is byte-identical to the tag tree except `version.py`. From 2026-12-26 on, `run_upstream_tests.sh` records the source tree hash and the installed package file hashes before and after each run, and fails if the tree changed.
