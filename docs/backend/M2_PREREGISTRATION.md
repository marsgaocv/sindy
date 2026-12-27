# M2 backend pilot — preregistration (frozen before any pilot measurement)

Date: 2026-12-26. Protocols: `experiments/m2-pilot-{cpu,cpu-t8,cpu-f32,gpu,gpu-f32}-v1.yaml` and
`m1-reference-baseline-v1.yaml` run with adapters `proto_numpy` / `proto_torch`.
Prototypes: `prototypes/backend_pilot/` (identical formulas; see its README).

## Reference user workloads (from M1, run R20261226-163659-…-5465)
PySINDy 2.1.0 warm fit (median of 7): oscillator T=1000 ≈ 8.5 ms; Lorenz T=5000 ≈ 13–16 ms;
Burgers 256×101 ≈ 20 ms. `simulate` Lorenz 5000 steps ≈ 5.5–6.5 s.

## Acceptance criteria for a Torch-first (single Torch backend) design
* **A1 small-CPU latency** — on cells osc_T128, osc_T2048, lor_T128, lor_T2048, burgers_256x101
  (float64, 1 thread): Torch-CPU warm fit ≤ max(2 × NumPy-prototype, NumPy + 5 ms) AND ≤ 20 ms.
  Cold start (import + device init) is reported; ≤ 3 s is acceptable for research use but is a cost.
* **A2 accuracy** — float64, both backends: on well-posed cells (P ≤ N, not flagged
  underdetermined) coefficient max relative difference vs the scalar-loop reference ≤ 1e-8 and
  support agreement = 1.0. On the M1 baseline protocol both prototypes must agree with PySINDy's
  support on every case where PySINDy recovers the true support. Underdetermined cells are reported,
  not used for A2.
* **A3 benefit** — Torch (CPU or GPU, transfer-inclusive) ≥ 5× faster than the NumPy prototype on at
  least two of: lor_B1024, l96_B1024_D16, burgers_1024x1001, roll_B1024.

## Decision rule
* A1 ∧ A2 ∧ A3 → Torch-first single backend.
* Otherwise, if A2 holds and A3 holds → lightweight NumPy/SciPy core plus optional Torch paths only for
  the operations where A3 showed ≥ 5× gain; no silent device fallback.
* Otherwise → NumPy/SciPy core only; Torch deferred.
* GPU evidence missing or confounded (shared host) → decision marked provisional for GPU aspects.
Differentiability is evaluated separately and does not enter this rule (plan §5).

## Measurement rules
2 warmups + 7 timed repeats per operation, median and IQR; CUDA synchronised before/after; threads
pinned via taskset + BLAS env vars (+ `torch.set_num_threads`); jobs on disjoint cores; transfer-in /
transfer-out timed separately; peak RSS (process maxrss) and `torch.cuda.max_memory_allocated`.
The NumPy CPU run is executed twice (before and after Torch CPU) to expose order/drift effects.
Timing repeats are not scientific replicates.
