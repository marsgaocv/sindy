# Skill: architecture (v1)
**Inputs:** MASTER_PLAN §6 package contract, `docs/FEATURE_MATRIX.md`, M2 backend decision, current `src/sindy/`.
**Allowed:** redesign internals freely; add a module only for a demonstrated duplication or invariant; propose (not adopt) public-API breaks, new hard dependencies.
**Checks:** public examples in plan §6.1 still run; shapes in §6.2 validated at the boundary; no PySINDy import in `src/` (`grep -r pysindy src/` empty); coverage matrix unchanged or explicitly updated.
**Output:** a decision entry in `research/DECISIONS.md` (problem, options, choice, evidence) + the patch.
