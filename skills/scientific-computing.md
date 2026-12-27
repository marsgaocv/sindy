# Skill: scientific computing (v1)
**Inputs:** the mathematical specification (paper/equation), manufactured solutions, `docs/reference/audit/*`.
**Allowed:** implement from the mathematics, never by transcribing upstream code; classify each change as implementation / numerical method / algorithm (plan §6.4) *before* measuring.
**Checks:** derivative convergence under refinement; analytic fixtures; constant/zero/collinear columns; underdetermined systems; dtype; no input mutation; reproducibility with fixed seeds; numerical integration verified separately from recovery.
**Output:** code + tests that state the tolerance and why it is justified; any discrepancy with the reference saved as a reproducer under `tests/differential/cases/` and classified (candidate bug / reference bug / convention mismatch / numerical ambiguity / unresolved).
