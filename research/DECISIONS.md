# Decision log

Format: `D-NNNN · date · status · decision · rationale · evidence`.

- D-0001 · 2026-12-26 · adopted · Initialize local git repo (empty dir, only MASTER_PLAN.md). Branch `main` holds checkpoints; work happens on `work/*` branches. · Plan §2.1.1 · E0000
- D-0002 · 2026-12-26 · adopted · Three conda envs outside the tree: `sindy-dev` (Py3.11, NumPy 2.4.6, SciPy 1.17.1), `sindy-ref` (PySINDy 2.1.0 from PyPI), `sindy-pilot` (NumPy 2.1.3, Torch 2.5.1+cu121). Torch kept out of the candidate env so a NumPy-only install stays testable. NumPy differs between ref (2.4.6) and pilot (2.1.3) because Torch 2.5.1 wheels pin NumPy<2.2 compatibility; recorded, not hidden. · Plan §3 runner contract (separate envs) · envs/*.txt
- D-0003 · 2026-12-26 · adopted · Upstream PySINDy cloned with full history to `/home/mars/sindy_upstream/pysindy` (outside the tree, write-protected). · user instruction M1
- D-0004 · 2026-12-26 · adopted · Worker isolation via Linux user+mount namespaces (`unshare -r -m`) that mask `/home/mars/sindy_private` with an empty tmpfs. Limitation: same UID, so this protects against accidental reads by sandboxed workers, not against an unsandboxed process. Not a substitute for an independent custodian. · Plan §10.2 · tests/harness/test_isolation.py
- D-0005 · 2026-12-26 · adopted · No remote CI exists. `./h ci` is the CI entry point; `.github/workflows/ci.yml` mirrors it for a future remote but is unexercised. · Plan §3
- D-0006 · 2026-12-26 · adopted · Pin cvxpy==1.7.5 in `sindy-ref` (upstream pins only cvxpy>=1.5). With cvxpy 1.10 + gurobipy installed (as upstream CI's `[miosr,cvxpy]` extras do) 36/659 upstream tests fail (H-0001). Reference baseline = PySINDy 2.1.0 + cvxpy 1.7.5 + gurobipy 14.0.0 (corrected from "13", F-0009) restricted licence (size-limited: ~35 features x 3 targets per the optimizer audit). Lesson for our package: never rely on an implicit third-party solver default; name the solver and its options. · H-0001
