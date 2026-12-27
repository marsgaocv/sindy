# M2 backend pilot prototypes (NOT production code)

Minimal NumPy/SciPy (`np_proto.py`) and Torch (`torch_proto.py`) implementations of exactly the plan §5
operations, with identical formulas, term order, stopping rules and tolerances, plus a scalar-loop
NumPy reference (`loop_ref.py`) used as the correctness oracle. `worker.py` is the harness adapter
(`proto_numpy`, `proto_torch`). Excluded from production code counts. Will be frozen, not evolved, after M2.

Shared specification
* Polynomial library: monomials of total degree 0..k in the order of
  `itertools.combinations_with_replacement` per degree (matches PySINDy's PolynomialLibrary order).
  Built by the recurrence feature[i] = feature[parent(i)] * x[var(i)] (no power tables).
* Finite differences (uniform grid, 2nd order): first derivative central 3-point interior, one-sided
  3-point at the two ends; second derivative central 3-point interior, one-sided 4-point at the ends.
* STLSQ (as specified in docs/reference/audit/optimizers.md §3): support S = all; repeat up to
  max_iter: ridge solve on S, (ΘᵀΘ+αI)c = Θᵀy by batched LU on the cached Gram matrix (upstream: Cholesky via
  scipy `assume_a='pos'`; same system); singular → pseudo-inverse; S ← {|c| ≥ τ};
  stop when S unchanged; final unbiased least squares on S. Batched over trajectories and targets by
  masking the cached Gram matrix (inactive rows/cols → identity, rhs → 0).
* Rollout: fixed-step classical RK4 with the sparse RHS evaluated directly (Θ(x)·Ξ).
