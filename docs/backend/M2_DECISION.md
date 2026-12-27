# M2 backend decision record (v2)

Date: 2026-12-26.
- **Rule outcome:** the preregistered decision rule gives **Torch-first single backend**.
- **Project-lead agent recommendation:** the alternative, a **NumPy/SciPy core with one optional Torch path for batched GPU workloads**, because Torch's only measured benefit is on GPU.
- **Final decision:** open decision **OD-1**. Choosing the recommendation means the project lead explicitly overrides the rule's outcome; the frozen criteria themselves are unchanged.
- **Resolution (2026-12-27, D-0009):** the project lead chose **option (B)** as a post-experiment engineering decision. The rule and its Torch-first outcome above are left exactly as recorded; nothing in the criteria or results was edited. Contracts C9 is frozen accordingly (CONTRACTS-v0.2).
- **GPU aspects:** provisional.

Preregistration: `docs/backend/M2_PREREGISTRATION.md`, commit c68f5f9 at 16:44:25, 10 s before the first M2 run, and never modified. Tables: `docs/backend/M2_TABLES.md`, regenerable with `prototypes/backend_pilot/analyze.py`. Independent review: `research/upstream/reviews/M2.md`. The v1 of this record is in git history (bfbca02); the corrections are listed at the end.

## Evidence (runs; all committed in b6dacd4)
| Label | Run | Notes |
|---|---|---|
| numpy-cpu-f64-t1 | R20261226-164735-…-7cd1 | |
| numpy-cpu-f64-t1 (rerun) | R20261226-171709-…-6383 | Drift check after Torch CPU. Large cells within ±2%; small cells up to **+27%** (lor_T128 0.262 → 0.334 ms). A1 holds against either run. |
| torch-cpu-f64-t1 | R20261226-170047-…-af36 | |
| numpy-cpu-f64-t8 | R20261226-173020-…-7ce8 | |
| torch-cpu-f64-t8 | R20261226-174314-…-51a6 | 2 cells timed out (H-0002). Launched from a dirty tree (dirty hash eafeffe3f0a0f16d; prototypes unchanged, harness files changed) |
| numpy/torch-cpu-f32-t1 | R20261226-184355-…-17c4 / R20261226-191011-…-b470 | |
| torch-cuda-f64 / -f32 | R20261226-192840-…-c66b / R20261226-192956-…-eef6 | GPUs **3–6**, up to 4 concurrent jobs (Quadro RTX 8000). Shared host: GPUs 0–2 were in use by other users. |
| PySINDy on the pilot cells | R20261226-195717-…-65b7 | context only |
| prototypes vs PySINDy | R20261226-164435, R20261226-164607 vs R20261226-163659 | coefficients 12/12 (max 2.03e-12); forecasts differ (RK4 vs LSODA, F-0010) |

The prototype code was unchanged across all runs. Harness files changed between runs: cli.py, runs.py, schemas.py, sindy_bench/differential.py and summarize.py. None of them runs inside the pilot workers.

## PySINDy 2.1.0 on the same cells (context, not a criterion)
| Cell | PySINDy ms | NumPy ms | Torch CPU ms | Torch CUDA ms |
|---|---:|---:|---:|---:|
| osc_T128 | 6.25 | 0.242 | 0.949 | 3.12 |
| osc_T2048 | 6.21 | 0.286 | 0.913 | 2.35 |
| lor_T128 | 10.8 | 0.262 | 1.17 | 3.81 |
| lor_T2048 | 11.1 | 0.406 | 1.22 | 3.00 |
| lor_B32 (loop of fits) | 309 | 1.88 | 2.31 | 4.02 |
| lor_B1024 (loop of fits) | 10,110 | 81.4 | 72.0 | 11.4 |
| l96_B1_D16 | 61.4 | 51.2 | 53.0 | 17.5 |
| burgers_256x101 | 19.5 | 2.09 | 4.38 | 2.38 |
| burgers_1024x1001 | 945 | 225 | 270 | 25.5 |
| roll_B1 (64 steps) | 169 (LSODA `simulate`) | 5.5 (RK4) | 30.1 | 60.8 |

Speedup over PySINDy on fit cells:

| Prototype | Range | Worst cell |
|---|---|---|
| NumPy | 1.2–164× | 1.2× on l96_B1_D16 |
| Torch CPU | 1.2–140× | |
| CUDA | 2.0–887× | 2.0× on osc_T128 |

The prototypes skip PySINDy's validation, AxesArray wrapping and sklearn machinery, so production code will give back part of this gap.

## Preregistered criteria (applied exactly as written; independently recomputed by the reviewer)
**A1: PASS.** Torch-CPU f64 t1 warm fit against the bound max(2×NumPy, NumPy+5 ms), and ≤ 20 ms. The results hold against either NumPy run.

| Cell | NumPy ms | Torch ms | Bound ms |
|---|---:|---:|---:|
| osc_T128 | 0.242 | 0.949 | 5.24 |
| osc_T2048 | 0.286 | 0.913 | 5.29 |
| lor_T128 | 0.262 | 1.17 | 5.26 |
| lor_T2048 | 0.406 | 1.22 | 5.41 |
| burgers_256x101 | 2.09 | 4.38 | 7.09 |

Cold start:
- `import torch` takes 1.08–1.28 s, against 0.04 s for numpy.
- CUDA init is 0.17–0.51 s, with **one 6.83 s outlier** (lor_B1024_deg3, cold start ≈ 8 s). That exceeds the 3 s "acceptable" note in A1; it is a reported cost, not part of the A1 test.

**A2: PASS, with stated coverage.**
- **Well-posed ODE cells, f64, CPU and CUDA:** max coefficient relative difference vs the scalar loop ≤ 5.7e-11, support agreement 1.0.
- **Coverage:**
  - The scalar-loop checks used subsets: 16/1024, 4/1024 and 1/32 trajectories.
  - PDE cells have no scalar-loop comparison; only exact support recovery is checked, and it is 1.0.
  - The underdetermined cell l96_B32_D16_deg3 returns an all-zero model, so its agreement is vacuous.
- **M1 baseline:** both prototypes match PySINDy on 12/12 cases (max 2.03e-12).
- **Underdetermined f64 cells (excluded from A2 as preregistered):** they agree to ≤ 6.5e-9 (l96_B32_D16).

**A3: PASS on the CUDA leg only** (2 of 4 cells ≥ 5×, transfer-inclusive, vs NumPy f64 t1):

| Cell | NumPy ms | CUDA ms | Speedup | Counted |
|---|---:|---:|---:|---|
| lor_B1024 | 83.9 | 13.5 | **6.2×** | yes. Disclosed deviation: transfers were timed once, cold, not 2+7 as preregistered. The reviewer's 9-repeat re-measurement on idle GPU 3 gives 13.1 ms, so 6.4×; the f32 run's cold transfer of 19.5 ms would give 2.7×. NumPy's baseline includes a 2.5 ms contiguity copy; without it the ratio is 6.0×. |
| l96_B1024_D16 | 8.46e4 | 2.36e3 | **36×** | yes. Underdetermined, throughput only, as A3 allows. |
| burgers_1024x1001 | 225 | 25.5 device + 18 transfer-in | 5.16× | no: transfer-out not measured, so not transfer-inclusive as preregistered |
| roll_B1024 | 29.4 | 62.6 | 0.47× | no (slower) |

**No Torch-CPU cell reaches 5×.** The best is 1.16× at 1 thread and 2.87× at 8 threads (lor_B1024 26.8 vs 76.7 ms), and the 8-thread path is affected by H-0002.

**Rule:** A1 ∧ A2 ∧ A3 → **Torch-first single backend.**

## What the rule does not weigh
1. **Torch's benefit is GPU-only, but the safe default is CPU with 1 thread (H-0002).** In that configuration Torch has no measured speed benefit (≤ 1.16×) and costs:
   - **Speed:** small fits 2.1–4.5× slower than NumPy. On CUDA, small fits are 7.4–14.5× slower, except burgers_256x101 at 1.1×.
   - **Memory:** RSS +340–440 MB on small cells, from the library itself (≈ 420 vs 80 MB baseline), and +3.5 GB on l96_B1024_D16 and +4.1 GB on l96_B32_D16_deg3.
   - **Install size:** NumPy+SciPy is 215 MB installed; torch+nvidia+triton is 5.06 GB installed (results/env/install_sizes.json). The CPU-only wheel size is **not measured**; an earlier untraced figure is withdrawn.
2. **H-0002, a Torch/MKL batched-LU livelock (supported in this env).** The trigger is torch 2.5.1+cu121 `linalg.solve_ex` batched, at P=153.
   - **Hangs:** with 2 or 8 intra-op threads, B ≥ 4, including well-conditioned ridge matrices, so it is not rank-related. The stderr shows `oneMKL ERROR: Parameter 6 … DLASWP`. The same error is in both t8-timeout logs.
   - **Does not hang:** P ≤ 100, or B=1.
   - **Scope:** other Torch versions and BLAS builds are untested.
   - **Reproducers:** `prototypes/backend_pilot/repro_h0002.py` and `review_m2/h2.py`.
3. **Rollout.** A fixed-step RK4 in a Python step loop is dispatch-bound in Torch: B=1 takes 5.5 ms in NumPy, 30 ms on Torch CPU and 61 ms on CUDA. Adaptive integrators (LSODA, `solve_ivp`) exist only in SciPy, and forecast parity with PySINDy needs them.
4. **float32: the problem is the normal-equation solver, not the precision.**
   - The f32 runs solve the normal equations, which square the condition number. That gives coefficient error vs f64 of 1.7e-4 on lor_T2048 and 1.8e-3 on lor_B1024.
   - The reviewer's probe (`review_m2/f32.py`) on lor_T2048 gives 6.5e-8 for an f32 QR/lstsq solve, and 2.1e-8 for f64 on f32-rounded data.
   - Conclusion: **f32 normal-equation STLSQ is unsafe; an f32 QR-based solve was not piloted end-to-end.**
   - The f32 failure on underdetermined l96 (error ~1e12, support 0.60–0.95, CUDA 147 s/fit) is the same solver issue, with supports growing past N. The 147 s cause was not instrumented.
5. **H-0003: LU does not flag rank deficiency.** 0/256 exactly rank-deficient Gram matrices were flagged (reproduced). In the **f64** pilot the ridge (α = 0.05) keeps the iteration matrices positive definite. Final supports were 0–19 terms, far below N = 128, so the f64 results are valid (≤ 6.5e-9 vs the loop). The risk appears when the final support exceeds N, as in f32. Production must use a rank-revealing solve (QR/SVD with an explicit rcond) and report rank in the status (CONTRACTS-v0 C5).
6. **Code size.** When matched, the two prototypes are ≈ equal, about 71 SLOC each. NumPy's 107 includes `stlsq_lstsq` (20) and `poly_terms` (16), which Torch imports.
7. **Peak device memory.** It is ≤ 156 MB on the small cells, 324 MB on l96_B32_D16, and 3.07–12.1 GB on the large batched and deg-3 cells (review N-3) (M2_TABLES "Peak device bytes").

## Options for OD-1
| | (A) Torch-first single backend (rule outcome) | (B) NumPy/SciPy core + optional Torch GPU batch path (**recommended**) |
|---|---|---|
| Default CPU user | 2–4.5× slower small fits, RSS +340–440 MB on small cells and +3.5–4.1 GB on large batched cells, larger install, H-0002 risk mitigated by threads=1 | fastest measured small fits, 215 MB install |
| Batched GPU workloads | 6–36× (measured) | **projected**, not measured: the same CUDA kernels through the optional path (`sindy[torch]`), CUDA only, explicit device (review N-2) |
| Adaptive integration and PySINDy parity | needs SciPy anyway (optional extra) | native (SciPy core) |
| Code paths | one | two for batched fit and rollout only. Plan §5: "Introduce a second backend only where measured gains justify maintaining it." The 6–36× CUDA gain is that measured justification |
| Differentiability | tensor ops available natively; STLSQ not differentiable either way | only in the optional path |
| Rule status | follows it | overrides the rule's outcome by explicit project-lead decision (the criteria are not edited) |

**Recommendation: (B).** This is a post hoc override. The preregistered A3 explicitly allowed CPU *or* GPU gains, and plan §5 states a preference for Torch-first when the criteria hold; both point to (A). (B) is recommended despite them, for the reasons below, and the choice belongs to the project lead (review N-1). The preregistered A3 credited GPU gains, but the configuration most users will run is CPU. There Torch offers no measured benefit, a known livelock, and more memory and install size. SciPy is needed for integration parity in either option. If the project lead prefers to follow the rule as written, (A) is workable with these mitigations: threads=1 for fits, a rank-revealing solve, and SciPy as an extra.

**Common to both options:**
- float64 by default.
- QR/SVD rank-revealing solves, with rank in the status.
- float32 fitting refused unless forced, until an f32 QR path is validated.
- No silent device or backend fallback.
- End-to-end differentiable fitting is not advertised (plan §5).

Under (B), the optional Torch path is introduced at M4 (multi-trajectory batching), not M3.

## Limitations
- **GPU evidence (provisional):** one card model (Turing, low FP64), on a shared host, with 4 concurrent GPU jobs.
- **Measurement:** transfers were timed cold, once; transfer-out was not timed for PDE cells; timing repeats are not replicates; one seed per cell.
- **Prototype scope:** polynomial features, FD, STLSQ and RK4 only. SR3, weak forms and adaptive integration were not piloted.
- **Implementation asymmetries** (review m-11): the pinv cutoffs differ (NumPy rcond = 1e-15, Torch default), and the f32 STLSQ iteration counts differ (20/14/13 vs 9).

## Corrections v1 → v2 (from research/upstream/reviews/M2.md)
- Drift ±10% → up to +27% on small cells.
- Underdetermined agreement 1.4e-10 → 6.5e-9.
- Cold-start ranges, plus the 6.83 s outlier.
- "GPU 3" → GPUs 3–6, concurrent.
- Full list of changed files, and the dirty t8 launch.
- SLOC: "Torch smaller" → ≈ equal when matched.
- Install figures re-measured; the CPU-wheel figure withdrawn.
- Memory figures corrected.
- float32 claim narrowed to normal equations.
- H-0003 consequence narrowed: f64 results valid.
- H-0002 scope widened.
- Transfer-timing deviation disclosed.
- A2 coverage qualified.
- Burgers bound 5.2 → 5.16×.
- Small-workload slowdown ranges corrected.
- The recommendation now states plainly that the A3 pass is CUDA-only.
