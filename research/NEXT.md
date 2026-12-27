# Next

State: M0, M1, M2 verified. M3 implementation and evidence complete; independent review in progress
(research/upstream/reviews/M3.md). M4 NOT authorized.
Backend: NumPy/SciPy only (D-0009, CONTRACTS-v0.3 C9; C5 clarified by D-0011).
On resume: run `./h ci` (green baseline at tag checkpoint/m3-pre-review), read docs/plans/M3.md
(status table: item 10 open), then research/upstream/reviews/M3.md. Fix the review's blocker and
major findings, record them as `./h log review` / `attempt` events, re-run tests and the
differential if numerics changed, mark M3 verified in PROGRESS.md, then STOP and report to the user
(report items listed in the user's M3 authorization; Q-02..Q-14 recommendations are required).
Key evidence: results/reports/m3_per_system.md, m3_numerics_class2.json, m3_a003_gram_gate.json,
m3_complexity_matched.json, results/replay/20261227-023404/REPLAY.md, research/upstream/bugs/.
