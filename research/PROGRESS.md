# Milestone ledger

| ID | Status | Key commits | Evidence | Review |
|---|---|---|---|---|
| M0 | **verified** 2026-12-26 | 69eee3a | success R20261226-160918-…-13e0 · visible failure R…160919-…-418f · rejection (run_rejected events) · private isolation R…160920-…-0f4e · hard-kill+resume R…160956-…-5d6f (8/8, 4 reused, 2 abandoned→rerun) · F-0002 abandoned run R…160921-…-19d2 | research/upstream/reviews/M0.md: 1 critical + 6 major, all fixed with regression tests |
| M1 | **verified** 2026-12-26 (reviewer sign-off) | 67e7180, 2022c78, 765162f, 772af89, ce1d389, 67f2bce | inventories research/upstream/*.jsonl (files 261, api 1039, capabilities 171, tests 671, examples 40, regressions 491) with ACCOUNTING.md · FEATURE_MATRIX FM-v1.2 generated from capability_rows.jsonl · upstream suite 659/0 fail/13 skip (default), notebooks 12/8 fail (stale upstream notebooks) · ODE+PDE baseline R20261226-163659-…-5465 · independent replay R20261226-194218-…-04bf (12/12 agree) · comparator self-test (tests/differential/test_selftest_run.py) · negative controls v2 R20261226-194356-…-9a0b (verdict 5/5) · split isolation tests/bench/test_isolation_splits.py | research/upstream/reviews/M1.md: B-1, M-1..M-5 resolved; re-review findings R-1..R-5 fixed, R-6 and R-7 acknowledged; matrix omission review M1-omissions.md |
| M2 | **verified** 2026-12-27 (OD-1 → option B, D-0009; C9 frozen, D-0010) | b6dacd4, 21898b7 | pilot runs in docs/backend/M2_DECISION.md (v2) · tables docs/backend/M2_TABLES.md · PySINDy timings R20261226-195717-…-65b7 · contracts docs/contracts/CONTRACTS-v0.md (C1–C8 frozen, C9 pending OD-1) · install sizes results/env/install_sizes.json | research/upstream/reviews/M2.md: 1 blocking + 5 major, resolved (M-5 accepted as blocked on OD-1); re-review signed off the evidence and decision record; closed after OD-1 |
| M3 | **active** 2026-12-27 (authorized by user; plan docs/plans/M3.md) | – | – | – |
| M4–M10 | not authorized | – | – | – |

Corrections recorded: F-0008 (M1 overclaim), F-0009 (gurobipy version record), F-0010 (comparator ignored array mismatches, so the earlier claim "12/12 agree" was restated: coefficients agree, forecasts differ by integrator).
