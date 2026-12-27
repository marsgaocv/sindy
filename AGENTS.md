# Agent instructions

Governing specification: **MASTER_PLAN.md** (execution contract v1.0, sha256 recorded in
`research/EXPERIMENT_LOG.jsonl` event E0000). Read it before acting. This file only adds
repository-specific operating rules; it does not restate policy.

## Resume protocol (every session)
1. Read `research/NEXT.md`, `research/PROGRESS.md` (milestone ledger), the tail of
   `research/DECISIONS.md` and `research/EXPERIMENT_LOG.jsonl`.
2. Run `./h doctor` and `./h status`. Reconcile any run reported `stale` with `./h resume --run ID`
   before launching replacements.
3. Resume the highest-priority unblocked item in NEXT.md.

## Hard rules
- Package code (`src/sindy/`) must never import PySINDy. PySINDy runs only in the `sindy-ref`
  environment through `sindy-bench/adapters/`.
- Upstream clone lives at `/home/mars/sindy_upstream/pysindy` and is read-only. Never edit it.
- Prototypes live in `prototypes/` and do not count as production code.
- Every experiment goes through `./h` so it gets a run directory, events and a manifest.
  Failed and interrupted runs are kept, never deleted.
- Never modify a frozen protocol (`experiments/*.yaml` with `frozen: true`); create a new ID.
- Private/hidden fixtures live outside the working tree (`/home/mars/sindy_private`); never copy
  them in. Workers run sandboxed (`harness/sandbox.py`).
- No pushes, publication, or paid compute without explicit user authorization.
- GPUs are shared with other users: use only GPUs with no foreign processes; record which.

## Environments (conda, outside the tree; lock files in `envs/`)
| name | purpose |
|---|---|
| `sindy-dev` | harness, tests, candidate package (NumPy/SciPy only) |
| `sindy-ref` | pinned PySINDy reference (see `docs/reference/PINNED_REFERENCE.md`) |
| `sindy-pilot` | backend pilot: NumPy/SciPy + Torch (CUDA 12.1 build) |

## Task guides
`skills/*.md` — architecture, scientific-computing, performance, testing, benchmarking,
literature-review, experiment-tracking, scientific-review.
