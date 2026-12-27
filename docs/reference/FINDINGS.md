# Lead-verified findings about the reference (PySINDy 2.1.0)

Each finding: ID · status (CONFIRMED = reproduced by the lead or an auditor with a minimal script;
HYPOTHESIS = reasoning only) · classification (plan §6.4: reference bug / convention mismatch /
numerical ambiguity / unresolved) · evidence. Auditor findings are in `audit/*.md`; this file holds
the ones the lead re-verified or discovered while building baselines.

- REF-0001 · CONFIRMED · convention mismatch (silent wrong result) · `FiniteDifference()` defaults to
  `axis=0`; SINDy's implicit default differentiator uses `axis=-2`. Passing an explicit
  `FiniteDifference(order=2)` for PDE data (X, T, D) differentiates along space without warning and
  fits a wrong model (Burgers: `0.625 x0_1` instead of `0.100 x0_11 − 1.001 x0x0_1`). Reproducer: F-0007.
  Lesson: our package must make the time axis explicit in the data model, never a per-operator default.
- REF-0002 · CONFIRMED · environment-dependent behaviour · cvxpy-backed optimizers rely on cvxpy's implicit
  default solver and pass OSQP/SCS kwargs; with cvxpy 1.10.0 + gurobipy 14.0.0 (observed; only 1.7.5 and 1.10.0 were tested, so the version boundary is a hypothesis — M1 review m-9), 36/659 upstream tests fail with
  `GurobiError: Unknown parameter 'max_iter'` (H-0001, D-0006). Also found independently by the optimizer audit.
- REF-0003 · CONFIRMED · reference bug (docs/examples) · 6 of 12 upstream notebooks use v1-only constructor
  arguments and fail on 2.1.0; 2 more use a scikit-learn argument removed in ≥1.6 (PINNED_REFERENCE.md).
- REF-0004 · CONFIRMED (measured) · performance · `SINDy.simulate` on Lorenz (5,000 steps, LSODA,
  rtol=atol=1e-10) takes 5.0–6.0 s per trajectory vs fit 11–14 ms (run R20261226-163418…, ODE rows).
  Consistent with the core audit (≈490× per-sample predict overhead from AxesArray indexing).
