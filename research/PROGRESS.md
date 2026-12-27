# Milestone ledger

| ID | Status | Commit | Evidence (run IDs / manifests) | Review note |
|---|---|---|---|---|
| M0 | verified (2026-12-26) | 69eee3a (harness hardening) | success R20261226-160918-m0-selftest-ok-v1-synthetic-13e0 · visible failure R20261226-160919-m0-selftest-fail-v1-synthetic-418f · rejection (run_rejected events) · private isolation R20261226-160920-m0-selftest-private-v1-synthetic-0f4e · hard-kill+resume R20261226-160956-m0-selftest-interrupt-v1-synthetic-5d6f (8/8, 4 reused, 2 abandoned→rerun) · abandoned F-0002 run R20261226-160921-…-19d2 · tests/harness (21 tests) | independent review research/upstream/reviews/M0.md: 1 critical + 6 major found, all fixed with regression tests; F-0001, F-0002, F-0005 recorded |
| M1 | active: reopened (F-0008); §4.1 B/C inventories, lock file, ref-vs-ref comparator replay and accounting review still open | – | – | – |
| M2 | active | – | – | – |
| M3–M10 | pending (not authorized in this block) | – | – | – |

## M1 gate checklist (plan §4)
- [x] Pinned reference + full clone isolated read-only (docs/reference/PINNED_REFERENCE.md)
- [x] Upstream test suite run: 659/0 fail/13 skip (default tier, after D-0006); notebooks 12/8 fail (upstream stale notebooks)
- [x] Known ODE reproduced with outputs+timings: oscillator, Lorenz (R20261226-163659-…-5465)
- [x] Small PDE reproduced: Burgers 256×101 clean, exact support (same run; F-0007 quarantine of earlier run)
- [x] FEATURE_MATRIX.md FM-v1.1 (169 upstream + 31 plan rows), with omission-audit corrections
- [ ] §4.1 B: six jsonl inventories plus a regeneration command (in progress)
- [ ] §4.1 A.5: research/upstream/reference.lock.json and secondary release deltas (in progress)
- [ ] §4.1 C: accounting at 100% per inventory, plus a replay strategy for every test (in progress)
- [ ] §4.1 D: comparator proven by reference-vs-reference replay and a perturbed copy (unit tests exist; a real replay run is pending)
- [ ] §4.1 E: independent reviewer confirms the accounting boundary (after the inventories)
- [x] Split isolation demonstrated: tests/bench/test_isolation_splits.py (8 tests)
- [x] Failing numerical control: R20261226-163545-m1-negative-controls-v1-reference-d712 (6/6 flagged)
- [x] Differential framework: sindy_bench/differential.py, `./h diff`, tests/differential (7 tests); exercised (prototypes vs reference: 12/12 agree)
- [x] Independent omission audit of the matrix: research/upstream/reviews/M1-omissions.md
