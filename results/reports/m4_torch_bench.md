# M4 S3: optional Torch path — measurement and decision

Question (C9, D-0009, user instruction 4): introduce a Torch path only where a measured gain
justifies the added complexity. Script `prototypes/m4_torch/bench.py` (experimental, not imported
by the package), run 1 at commit 05d2566 (`prototypes/m4_torch` untracked at run time, hence
"dirty"), env sindy-pilot (NumPy 2.1.3, Torch 2.5.1+cu121), 1 CPU thread everywhere, GPU 3
(Quadro RTX 8000, idle at start; GPUs 0–2 not used). float64. Medians of 5 (3 for large cells)
after 1 warm-up; Torch timings include host↔device transfers. Raw:
`results/reports/m4_torch_bench.json` (= `_run1.json`), log `m4_torch_bench_run1.log`.

Columns: **production** = the package API (`SINDy(...).fit(list, mode="independent")` with
FD(2) + Polynomial(2) + certified STLSQ; `forecast(X0, t, method="rk4")` → `rk4_batch`);
**NumPy batched kernel** and **Torch** = the M2 prototype kernels (same formulas: batched normal
equations without the rank certificate, polynomial recurrence, einsum RHS).

| workload | size | production NumPy | NumPy batched kernel | Torch CPU | Torch CUDA | kernel / prod | CUDA / kernel | support equal (kernel, CUDA) | max diff vs production (kernel / CUDA) |
|---|---|---|---|---|---|---|---|---|---|
| W1 fit | B=16, T=1000 | 35.3 ms | 2.3 ms | 2.5 ms | 5.1 ms | 15.5× | 0.4× | True, True | 3.2e-12 / 7.2e-12 |
| W1 fit | B=128, T=1000 | 312.5 ms | 19.1 ms | 17.8 ms | 9.7 ms | 16.4× | 2.0× | True, True | 1.6e-04 / 7.8e-04 |
| W1 fit | B=1024, T=1000 | 2508.9 ms | 315.5 ms | 213.4 ms | 57.0 ms | 8.0× | 5.5× | True, True | 2.4e-04 / 5.0e-04 |
| W1 fit | B=128, T=10000 | 955.9 ms | 354.4 ms | 232.3 ms | 72.4 ms | 2.7× | 4.9× | True, True | 3.2e-12 / 3.4e-11 |
| W2 rk4 | M=16, 1000 steps | 96.1 ms | 77.5 ms | 462.5 ms | 941.0 ms | 1.2× | 0.1× | – | 7.5e-12 / 7.6e-12 |
| W2 rk4 | M=128, 1000 steps | 375.6 ms | 119.0 ms | 546.2 ms | 957.9 ms | 3.2× | 0.1× | – | 1.2e-11 / 1.2e-11 |
| W2 rk4 | M=1024, 1000 steps | 2477.6 ms | 401.5 ms | 853.6 ms | 966.3 ms | 6.2× | 0.4× | – | 1.1e-10 / 1.1e-10 |
| W2 rk4 | M=8192, 1000 steps | 19587.5 ms | 3360.4 ms | 3964.9 ms | 1550.3 ms | 5.8× | 2.2× | – | 9.5e-10 / 9.5e-10 |
| W2 rk4 | M=65536, 200 steps | 38262.3 ms | 7373.7 ms | 5943.2 ms | 765.1 ms | 5.2× | 9.6× | – | 7.8e-14 / 7.8e-14 |

## Findings
1. **Most of the available speedup is NumPy implementation, not backend.** The vectorized
   NumPy kernel is 8–16× faster than production for batched independent fits at T=1000
   (2.7× at T=10000) and 1.2–6.2× faster for batched rk4. Torch CPU is within ~0.7–1.5× of the
   NumPy kernel everywhere, so Torch CPU brings nothing over vectorized NumPy.
   Cause (cProfile, B=128): production `independent` runs B separate STLSQ fits; 1335 tiny
   per-block eigvalsh/Cholesky/SVD calls dominate (≈0.2 ms each, overhead-bound). The rk4 gap
   is per-call RHS overhead (library evaluation and active-column bookkeeping per stage).
2. **CUDA helps only at large batches, on this hardware.** Over the NumPy kernel: 2.0× at
   B=128, 5.5× at B=1024 (fits); 2.2× at M=8192 and 9.6× at M=65536 (rollouts); slower below.
   RTX 8000 float64 throughput is weak, and the GPU was measured on a shared host.
3. **The naive batched kernels are not accurate enough to adopt as they are.** At B=128/1024,
   T=1000, the kernels' coefficients differ from production by up to 1.6e-4 (NumPy) and 7.8e-4
   (CUDA), with identical supports. On the worst trajectory (cond(Θ_S) = 1.5e7), production
   matches an SVD least-squares solve on the final support to 5.9e-11; the kernel is off by
   1.6e-4 (check script `prototypes/m4_torch/acc_check.py`). This is
   the normal-equation squaring the rank certificate exists to prevent (C5, D-0016). Any
   accelerated path must keep the certificate and the SVD fallback per block.

## Decision (lead, within C9): no Torch path in M4
- The gain Torch would bring is mostly available in NumPy, and the accurate version of a batched
  fit needs the per-block certificate, which a GPU batch does not give for free. Adding Torch
  now would add a dependency path, device handling and a second numerical code path for a
  2–10× gain that only appears at ≥1000 members on this GPU.
- Recorded opportunity (not done in M4, no simplification work per the user's instruction): a
  batched **certified** NumPy kernel for `independent`/`shared_support` (batched eigvalsh +
  margin gate + Cholesky + refinement over trajectories with equal support, SVD per uncertain
  block), and a lower-overhead batched RK4 RHS. Expected gain from the measurements: up to
  ~8–16× for fits, ~3–6× for rollouts at B ≥ 128. Revisit Torch CUDA only after that, against
  the improved NumPy baseline, for B ≳ 1000 workloads.
