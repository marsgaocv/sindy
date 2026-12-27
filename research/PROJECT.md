# Project

Working title: *SINDy Revisited: A Modern Framework and Comprehensive Benchmark for Equation
Discovery and Forecasting*. Governing plan: `../MASTER_PLAN.md`.

## Current execution block (authorized 2026-12-26)
M0, M1, M2 only. Stop at the end of M2 with a progress report. No M3 production code.

## Data boundaries (defined at M0)
| Tier | Where | Who may read | Feedback to agents |
|---|---|---|---|
| development | generated in-tree from registered generators, seeds listed in protocols with `purpose: development` | everyone | full |
| validation | split *inside* development data by complete trajectory (or chronological block for single trajectories) | fitters, selectors | selection only |
| final test | seeds/cases registered in a protocol with `purpose: test`; generated only at M9 | evaluator only | none during development |
| hidden | `/home/mars/sindy_private/` (outside tree, mode 700) — currently only a harmless dummy fixture | independent custodian only | none |

No independent custodian exists yet; hidden evaluation is **pending** and must never be called sealed.
Seed hierarchy: development seeds < 10_000; test seeds are drawn at M9 by the custodian.
