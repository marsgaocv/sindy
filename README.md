# sindy (research repository)

Status: **pre-package** (milestones M0–M2). No production `sindy` package exists yet.
Governing plan: `MASTER_PLAN.md`. Agent rules: `AGENTS.md`. Milestone ledger: `research/PROGRESS.md`.

## Runner (plan §3 runner contract → actual commands)
`./h` runs `python -m harness` inside the `sindy-dev` conda env.

| Plan command | Actual |
|---|---|
| `python -m harness doctor` | `./h doctor [--write-locks]` — env probes with module provenance, lock drift, GPUs, sandbox, journal validation |
| `python -m harness status` | `./h status` — ledger, runs (flags `stale`/`interrupted`), NEXT.md |
| `python -m harness test --suite quick` | `./h test --suite quick\|standard\|full` |
| `python -m harness bench --protocol P --adapter A` | `./h bench --protocol experiments/X.yaml --adapter A` (adapters: `harness/adapters.yaml`) |
| `python -m harness compare --base B --candidate C` | `./h compare --base B --candidate C` |
| `python -m harness resume --run R` | `./h resume --run R`; unresumable runs: `./h abandon --run R --reason ...` |
| `python -m harness report --run R` | `./h report --run R` |
| (CI) | `./h ci` = `./h validate` + quick tests |

Exit codes for `bench`/`resume`: 0 all cases completed, 1 some failed, 2 rejected config, 3 interrupted.
See `docs/reproducibility.md` for environments and recovery.
