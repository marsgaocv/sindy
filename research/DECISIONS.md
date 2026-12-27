# Decision log

Format: `D-NNNN · date · status · decision · rationale · evidence`.

- D-0001 · 2026-12-26 · adopted · Initialize local git repo (empty dir, only MASTER_PLAN.md). Branch `main` holds checkpoints; work happens on `work/*` branches. · Plan §2.1.1 · E0000
- D-0002 · 2026-12-26 · adopted · Three conda envs outside the tree: `sindy-dev` (Py3.11, NumPy 2.4.6, SciPy 1.17.1), `sindy-ref` (PySINDy 2.1.0 from PyPI), `sindy-pilot` (NumPy 2.1.3, Torch 2.5.1+cu121). Torch kept out of the candidate env so a NumPy-only install stays testable. NumPy differs between ref (2.4.6) and pilot (2.1.3) because Torch 2.5.1 wheels pin NumPy<2.2 compatibility; recorded, not hidden. · Plan §3 runner contract (separate envs) · envs/*.txt
- D-0003 · 2026-12-26 · adopted · Upstream PySINDy cloned with full history to `/home/mars/sindy_upstream/pysindy` (outside the tree, write-protected). · user instruction M1
- D-0004 · 2026-12-26 · adopted · Worker isolation via Linux user+mount namespaces (`unshare -r -m`) that mask `/home/mars/sindy_private` with an empty tmpfs. Limitation: same UID, so this protects against accidental reads by sandboxed workers, not against an unsandboxed process. Not a substitute for an independent custodian. · Plan §10.2 · tests/harness/test_isolation.py
- D-0005 · 2026-12-26 · adopted · No remote CI exists. `./h ci` is the CI entry point; `.github/workflows/ci.yml` mirrors it for a future remote but is unexercised. · Plan §3
